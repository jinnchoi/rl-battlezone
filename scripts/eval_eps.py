"""가치기반 모델(DQN, QR-DQN) 추가 평가: epsilon=0.05 (Nature DQN 표준 평가 프로토콜)

탐욕 평가(epsilon=0)에서 QR-DQN이 무작위 정책보다 낮은 점수를 보여, 한 행동을 반복하는 상태에 갇히는
현상을 배제하기 위해 원 논문(Mnih et al., 2015)의 평가 방식으로 다시 평가한다. 탐욕 평가 결과도 함께 보고한다.
결과: results/eval_eps005/{모델}.csv  (기존 results/eval/ 은 건드리지 않음)

  python -m scripts.eval_eps                # 학습이 끝난 가치기반 모델부터 차례로 평가, 남은 학습은 끝날 때까지 기다림
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join("results", "eval_eps005")
TARGETS = ["qrdqn_clean_s0", "qrdqn_clean_s1", "qrdqn_dr_s0", "qrdqn_dr_s1", "dqn_clean_s0", "dqn_clean_s1"]


def ready(name: str) -> bool:
    info = os.path.join(ROOT, "results", "logs", name, "run_info.json")
    model = os.path.join(ROOT, "results", "models", name + ".zip")
    return os.path.exists(model) and os.path.exists(info) and time.time() - os.path.getmtime(model) > 30


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--give-up-at", default="21:30", help="이 시각까지 학습이 안 끝난 모델은 건너뜀")
    args = ap.parse_args()
    hh, mm = map(int, args.give_up_at.split(":"))
    give_up = dt.datetime.now().replace(hour=hh, minute=mm, second=0)

    os.makedirs(os.path.join(ROOT, OUT, "logs"), exist_ok=True)
    todo, running, done = list(TARGETS), {}, []
    print(f"추가 평가(epsilon=0.05) 대상 {len(todo)}개, 조건당 {args.episodes}게임")
    while todo or running:
        for name, (p, log) in list(running.items()):
            if p.poll() is not None:
                log.close()
                print(f"[{dt.datetime.now():%H:%M}] [end] {name} ({'완료' if p.returncode == 0 else '오류 → 로그 확인'})")
                running.pop(name)
                done.append(name)
        for name in list(todo):
            if len(running) >= args.parallel:
                break
            if ready(name):
                todo.remove(name)
                log = open(os.path.join(ROOT, OUT, "logs", name + ".log"), "w", encoding="utf-8")
                cmd = [sys.executable, "-m", "scripts.evaluate", "--model", os.path.join("results", "models", name + ".zip"),
                       "--eps", "0.05", "--episodes", str(args.episodes), "--n-envs", "5", "--out-dir", OUT]
                env = dict(os.environ, OMP_NUM_THREADS="2", PYTHONIOENCODING="utf-8")
                running[name] = (subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env), log)
                print(f"[{dt.datetime.now():%H:%M}] >> {name}")
        if todo and not running and dt.datetime.now() > give_up:
            print(f"마감({args.give_up_at}) 경과 → 건너뜀: {todo}")
            break
        time.sleep(15)
    print(f"[{dt.datetime.now():%H:%M}] 추가 평가 종료 → python -m scripts.plot")


if __name__ == "__main__":
    main()
