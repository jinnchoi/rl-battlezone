"""후속 실험 자동 실행기: PPO 시드 확대(3→5) + DR50(에피소드 50%는 깨끗한 화면) 5개 시드

본 실험 결과에서 PPO-DR이 깨끗한 화면 성능을 크게 잃었고(성공률 77% → 22%), 그 원인이
'DR 분포에서 깨끗한 화면 비율이 약 3%'라는 설계에 있는지 확인하기 위한 실험.
결론이 특정 시드에 좌우되지 않도록 PPO 세 방법(clean, DR, DR50)을 모두 시드 5개로 맞춘다.

  python -m scripts.run_followup                 # 학습 9회 + 평가 9회 (이미 끝난 것은 건너뜀)
  python -m scripts.run_followup --dry-run
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time

from scripts.run_all import Job

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 세 방법이 고르게 진행되도록 섞은 순서
TRAIN_PLAN = [("ppo", "dr50", 0), ("ppo", "dr50", 1), ("ppo", "dr50", 2),
              ("ppo", "clean", 3), ("ppo", "dr", 3), ("ppo", "dr50", 3),
              ("ppo", "clean", 4), ("ppo", "dr", 4), ("ppo", "dr50", 4)]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--train-slots", type=int, default=3)
    ap.add_argument("--eval-slots", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    py = sys.executable

    def model_path(name):
        return os.path.join(ROOT, "results", "models", name + ".zip")

    def eval_done(name):
        return os.path.exists(os.path.join(ROOT, "results", "eval", name + ".csv"))

    train_q, eval_q = [], []
    for a, o, s in TRAIN_PLAN:
        name = f"{a}_{o}_s{s}"
        if os.path.exists(model_path(name)):
            if not eval_done(name):
                eval_q.append(name)
            continue
        train_q.append(Job("train", name, [py, "-m", "agents.train", "--algo", a, "--obs", o,
                                           "--seed", str(s), "--steps", str(args.steps)]))

    def eval_job(name):
        return Job("eval", name, [py, "-m", "scripts.evaluate", "--model", os.path.join("results", "models", name + ".zip"),
                                  "--episodes", str(args.episodes), "--n-envs", "6"])

    print(f"후속 실험: 학습 {len(train_q)}회 대기, 평가 {len(eval_q)}개 대기 | {args.steps:,} 스텝 | "
          f"동시 학습 {args.train_slots}, 동시 평가 {args.eval_slots}")
    if args.dry_run:
        for j in train_q:
            print("  ", " ".join(j.cmd[1:]))
        return

    eval_jobs = [eval_job(n) for n in eval_q]
    running, t0 = [], time.time()
    while train_q or eval_jobs or running:
        for j in list(running):
            if j.poll():
                running.remove(j)
                if j.kind == "train" and os.path.exists(model_path(j.name)):
                    eval_jobs.append(eval_job(j.name))
        n_train = sum(j.kind == "train" for j in running)
        n_eval = sum(j.kind == "eval" for j in running)
        while n_train < args.train_slots and train_q:
            j = train_q.pop(0); j.start(); running.append(j); n_train += 1
        while n_eval < args.eval_slots and eval_jobs:
            j = eval_jobs.pop(0); j.start(); running.append(j); n_eval += 1
        time.sleep(10)
    print(f"[{dt.datetime.now():%H:%M}] 후속 실험 완료 ({(time.time()-t0)/60:.0f}분) → python -m scripts.plot")


if __name__ == "__main__":
    main()
