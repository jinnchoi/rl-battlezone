"""실험 0: 화면을 보지 않는 기준선 2종 → results/eval/random.csv, results/eval/fixed.csv

  random : 매 스텝 무작위 행동
  fixed  : 한 가지 행동만 반복하는 '꼼수' 정책 중 최고 (사전 측정: DOWNFIRE = 후진하며 사격, 4,000점)
두 정책 모두 관측을 보지 않으므로 깨끗한 화면 하나만 평가한다.

  python -m scripts.random_baseline --episodes 20
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from envs.factory import SUCCESS_SCORE, make_vec_env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXED_ACTION = 13  # DOWNFIRE


def run(policy: str, episodes: int, n_envs: int) -> pd.DataFrame:
    n_envs = min(n_envs, episodes)
    env = make_vec_env(n_envs=n_envs, seed=777, degrade=None, train=False)
    targets = np.array([(episodes + i) // n_envs for i in range(n_envs)])
    counts = np.zeros(n_envs, dtype=int)
    rows, rng = [], np.random.default_rng(0)
    env.reset()
    while (counts < targets).any():
        if policy == "random":
            actions = rng.integers(0, env.action_space.n, size=n_envs)
        else:
            actions = np.full(n_envs, FIXED_ACTION)
        _, _, dones, infos = env.step(actions)
        for i, (d, info) in enumerate(zip(dones, infos)):
            if d and "episode" in info and counts[i] < targets[i]:
                r = float(info["episode"]["r"])
                rows.append(dict(model=policy, algo=policy, obs="-", seed=0, cond="clean",
                                 episode=len(rows), score=r, frames=int(info["episode"]["l"]),
                                 success=int(r >= SUCCESS_SCORE)))
                counts[i] += 1
    env.close()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--n-envs", type=int, default=8)
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, "results", "eval")
    os.makedirs(out_dir, exist_ok=True)
    for policy in ("random", "fixed"):
        df = run(policy, args.episodes, args.n_envs)
        df.to_csv(os.path.join(out_dir, f"{policy}.csv"), index=False)
        print(f"[{policy}] {len(df)}게임 평균 {df.score.mean():.0f} ± {df.score.std():.0f}, 최고 {df.score.max():.0f}")


if __name__ == "__main__":
    main()
