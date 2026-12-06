"""전체 실험 자동 실행기 (장시간 실행용).

  python -m scripts.run_all --off-slots 4         # 학습 12회 + 평가, 시각 제한 없음
  python -m scripts.run_all --deadline HH:MM      # (선택) 학습 마감 시각 지정
  python -m scripts.run_all --dry-run             # 실행 계획만 출력
  python -m scripts.run_all --steps 1500000       # 학습량 축소

동작
  - 학습 슬롯: PPO 1개(병렬 환경 8개 사용) + DQN 계열 3개를 동시에 실행
  - 우선순위: PPO clean/DR → QR-DQN clean/DR → DQN clean, PPO 슬롯이 비면 PPO 시드 2 추가
  - 학습이 끝난 모델은 바로 평가 대기열로 → 평가 2개 동시 실행
  - (선택) --deadline 시각이 되면 학습 중인 실행은 그때까지의 모델로 저장, --no-start-after 이후 새 학습 시작 안 함,
    --shrink-eval-at 이후 평가는 10게임, --extra-before 이후엔 시드 추가 안 함
  - 로그: results/logs/run_all/*.log, 진행 상황: results/logs/run_all/status.txt
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, "results", "logs", "run_all")

PPO_QUEUE = [("ppo", "clean", 0), ("ppo", "dr", 0), ("ppo", "clean", 1), ("ppo", "dr", 1)]
OFF_QUEUE = [("qrdqn", "clean", 0), ("qrdqn", "dr", 0), ("qrdqn", "clean", 1),
             ("qrdqn", "dr", 1), ("dqn", "clean", 0), ("dqn", "clean", 1)]
EXTRA_QUEUE = [("ppo", "clean", 2), ("ppo", "dr", 2)]   # 시간이 남을 때만


def at(hhmm: str | None) -> dt.datetime | None:
    if not hhmm:
        return None
    hh, mm = map(int, hhmm.split(":"))
    now = dt.datetime.now()
    d = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return d if d > now - dt.timedelta(hours=6) else d + dt.timedelta(days=1)


class Job:
    def __init__(self, kind: str, name: str, cmd: list[str]):
        self.kind, self.name, self.cmd = kind, name, cmd
        self.proc: subprocess.Popen | None = None
        self.started = self.ended = None
        self.log = None

    def start(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.log = open(os.path.join(LOG_DIR, f"{self.kind}_{self.name}.log"), "w", encoding="utf-8")
        env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen(self.cmd, cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        self.started = dt.datetime.now()
        print(f"[{self.started:%H:%M}] >> {self.kind:<5} {self.name}")

    def poll(self) -> bool:
        if self.proc and self.proc.poll() is not None and self.ended is None:
            self.ended = dt.datetime.now()
            self.log.close()
            mins = (self.ended - self.started).seconds / 60
            ok = "완료" if self.proc.returncode == 0 else f"오류(code {self.proc.returncode}) → 로그 확인"
            print(f"[{self.ended:%H:%M}] [end] {self.kind:<5} {self.name} {ok} ({mins:.0f}분)")
            return True
        return False


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--deadline", default=None, help="(선택) 학습 마감 시각 HH:MM")
    ap.add_argument("--no-start-after", default=None, help="(선택) 이 시각 이후엔 새 학습을 시작하지 않음")
    ap.add_argument("--shrink-eval-at", default=None, help="(선택) 이 시각 이후 시작하는 평가는 10게임")
    ap.add_argument("--off-slots", type=int, default=3)
    ap.add_argument("--eval-slots", type=int, default=2)
    ap.add_argument("--extra-before", default=None, help="(선택) 이 시각 이후엔 PPO 시드 2를 추가하지 않음")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    deadline, no_start, shrink, extra_before = (at(args.deadline), at(args.no_start_after),
                                               at(args.shrink_eval_at), at(args.extra_before))

    def train_job(a, o, s):
        name = f"{a}_{o}_s{s}"
        cmd = [py, "-m", "agents.train", "--algo", a, "--obs", o, "--seed", str(s), "--steps", str(args.steps)]
        if args.deadline:
            cmd += ["--deadline", args.deadline]
        return Job("train", name, cmd)

    def eval_job(name):
        algo = name.split("_")[0]
        eps = 10 if (algo == "dqn" or (shrink and dt.datetime.now() >= shrink)) else 20
        return Job("eval", name, [py, "-m", "scripts.evaluate", "--model",
                                  os.path.join("results", "models", name + ".zip"),
                                  "--episodes", str(eps), "--n-envs", "6"])

    ppo_q = [train_job(*x) for x in PPO_QUEUE]
    off_q = [train_job(*x) for x in OFF_QUEUE]
    eval_q = [Job("eval", "random", [py, "-m", "scripts.random_baseline", "--episodes", "20"])]

    fmt = lambda d: d.strftime("%H:%M") if d else "없음"
    print(f"학습 {len(ppo_q) + len(off_q) + len(EXTRA_QUEUE)}회(PPO 시드 2 포함) | {args.steps:,} 스텝 | "
          f"마감 시각 {fmt(deadline)} | 새 학습 시작 마감 {fmt(no_start)} | 평가 축소 {fmt(shrink)}")
    if args.dry_run:
        for j in ppo_q + off_q + eval_q:
            print("  ", " ".join(j.cmd[1:]))
        return

    running: list[Job] = []
    finished: list[Job] = []
    extra_added = False
    last_status = 0.0

    while True:
        # 1) 끝난 작업 정리 → 학습이 끝나면 평가 대기열에 추가
        for j in list(running):
            if j.poll():
                running.remove(j)
                finished.append(j)
                if j.kind == "train" and os.path.exists(os.path.join(ROOT, "results", "models", j.name + ".zip")):
                    eval_q.append(eval_job(j.name))

        now = dt.datetime.now()
        n_ppo = sum(1 for j in running if j.kind == "train" and j.name.startswith("ppo"))
        n_off = sum(1 for j in running if j.kind == "train" and not j.name.startswith("ppo"))
        n_eval = sum(1 for j in running if j.kind == "eval")

        # 2) 핵심 학습이 일찍 끝나면 시드 2 추가
        if (not extra_added and not ppo_q and n_ppo == 0 and (extra_before is None or now < extra_before)):
            ppo_q.extend(train_job(*x) for x in EXTRA_QUEUE)
            extra_added = True
            print(f"[{now:%H:%M}] PPO 시드 2 추가")

        # 3) 빈 슬롯에 새 작업 시작
        if no_start is None or now < no_start:
            if n_ppo < 1 and ppo_q:
                j = ppo_q.pop(0); j.start(); running.append(j)
            while n_off < args.off_slots and off_q:
                j = off_q.pop(0); j.start(); running.append(j); n_off += 1
        elif ppo_q or off_q:
            for j in ppo_q + off_q:
                print(f"[{now:%H:%M}] skip {j.name}: 시작 마감({no_start:%H:%M}) 지나 건너뜀")
            ppo_q, off_q = [], []
        while n_eval < args.eval_slots and eval_q:
            j = eval_q.pop(0)
            if j.name != "random":          # 시작 시점 기준으로 게임 수 재결정
                j = eval_job(j.name)
            j.start(); running.append(j); n_eval += 1

        # 4) 진행 상황 기록
        if time.time() - last_status > 60:
            last_status = time.time()
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(os.path.join(LOG_DIR, "status.txt"), "w", encoding="utf-8") as f:
                f.write(f"{now:%H:%M:%S}\n실행 중: {[j.kind + ':' + j.name for j in running]}\n"
                        f"대기(학습): {[j.name for j in ppo_q + off_q]}\n대기(평가): {[j.name for j in eval_q]}\n"
                        f"완료: {[j.kind + ':' + j.name for j in finished]}\n")

        if not running and not ppo_q and not off_q and not eval_q:
            break
        time.sleep(10)

    print(f"[{dt.datetime.now():%H:%M}] 전체 완료 → python -m scripts.plot 실행")


if __name__ == "__main__":
    main()
