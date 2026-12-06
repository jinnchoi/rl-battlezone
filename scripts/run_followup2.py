"""후속 실험 2: 알고리즘 간 비교를 위한 DQN·QR-DQN clean 시드 확대 (2개 → 5개)

PPO 후속 실험(run_followup)이 끝나기를 기다렸다가 자동으로 시작한다. 두 실험을 동시에 돌리면 CPU를 나눠 써서
둘 다 느려지기 때문이다.
  - 학습: dqn_clean_s2~s4, qrdqn_clean_s2~s4 (6회 동시)
  - 평가: 결정론적(탐욕) 평가 → results/eval/      (알고리즘 비교의 주 결과: 모든 모델을 같은 방식으로 평가)
          epsilon=0.05 평가   → results/eval_eps005/ (보조 결과, Nature DQN 표준 평가)

  python -m scripts.run_followup2            # PPO 후속 실험이 끝날 때까지 기다렸다가 시작
  python -m scripts.run_followup2 --no-wait  # 바로 시작
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time

from scripts.run_all import Job
from scripts.run_followup import TRAIN_PLAN as PPO_PLAN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = [("dqn", "clean", s) for s in (2, 3, 4)] + [("qrdqn", "clean", s) for s in (2, 3, 4)]
GREEDY_EPISODES = {"dqn": 10, "qrdqn": 20}   # 기존 시드와 같은 게임 수
EPS_EPISODES = 10


def exists(*parts):
    return os.path.exists(os.path.join(ROOT, *parts))


def ppo_followup_done() -> bool:
    return all(exists("results", "logs", f"{a}_{o}_s{s}", "run_info.json") for a, o, s in PPO_PLAN)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--train-slots", type=int, default=6)
    ap.add_argument("--eval-slots", type=int, default=2)
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    py = sys.executable

    train_q, eval_q = [], []
    for a, o, s in PLAN:
        name = f"{a}_{o}_s{s}"
        if exists("results", "models", name + ".zip"):
            eval_q.append(name)
        else:
            train_q.append(Job("train", name, [py, "-m", "agents.train", "--algo", a, "--obs", o,
                                               "--seed", str(s), "--steps", str(args.steps)]))

    def eval_jobs(name):
        algo = name.split("_")[0]
        model = os.path.join("results", "models", name + ".zip")
        jobs = []
        if not exists("results", "eval", name + ".csv"):
            jobs.append(Job("eval", name, [py, "-m", "scripts.evaluate", "--model", model,
                                           "--episodes", str(GREEDY_EPISODES[algo]), "--n-envs", "5"]))
        if not exists("results", "eval_eps005", name + ".csv"):
            jobs.append(Job("eval", name + "_eps", [py, "-m", "scripts.evaluate", "--model", model, "--eps", "0.05",
                                                    "--episodes", str(EPS_EPISODES), "--n-envs", "5",
                                                    "--out-dir", os.path.join("results", "eval_eps005")]))
        return jobs

    print(f"후속 실험 2: 학습 {len(train_q)}회 대기 | 동시 학습 {args.train_slots} | 평가: 탐욕 + epsilon 0.05")
    if args.dry_run:
        for j in train_q:
            print("  ", " ".join(j.cmd[1:]))
        return

    if not args.no_wait:
        while not ppo_followup_done():
            print(f"[{dt.datetime.now():%H:%M}] PPO 후속 실험이 끝나기를 기다리는 중...", flush=True)
            time.sleep(300)

    pending = [j for n in eval_q for j in eval_jobs(n)]
    running, t0 = [], time.time()
    while train_q or pending or running:
        for j in list(running):
            if j.poll():
                running.remove(j)
                if j.kind == "train" and exists("results", "models", j.name + ".zip"):
                    pending.extend(eval_jobs(j.name))
        n_train = sum(j.kind == "train" for j in running)
        n_eval = sum(j.kind == "eval" for j in running)
        while n_train < args.train_slots and train_q:
            j = train_q.pop(0); j.start(); running.append(j); n_train += 1
        while n_eval < args.eval_slots and pending:
            j = pending.pop(0); j.start(); running.append(j); n_eval += 1
        time.sleep(10)
    print(f"[{dt.datetime.now():%H:%M}] 후속 실험 2 완료 ({(time.time()-t0)/60:.0f}분) → python -m scripts.plot")


if __name__ == "__main__":
    main()
