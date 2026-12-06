"""학습된 모델을 열화 조건별로 평가 → results/eval/{모델이름}.csv

예)
  python -m scripts.evaluate --model results/models/ppo_dr_s0.zip
  python -m scripts.evaluate --model results/models/dqn_clean_s0.zip --episodes 10
  python -m scripts.evaluate --model results/models/ppo_dr_s0.zip --conds clean combo

- 평가는 '실제 게임 끝까지'(목숨 손실로 끊지 않음), 결정론적 행동(argmax)
- --eps 0.05: 가치기반(DQN 계열) 표준 평가 프로토콜(Mnih et al., 2015) — 5% 확률로 무작위 행동
- 이미 평가된 조건은 건너뜀 (중단 후 다시 실행해도 이어서 진행)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO
from sb3_contrib import QRDQN

from envs.degradation import all_conditions
from envs.factory import SUCCESS_SCORE, make_vec_env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGO_CLS = {"dqn": DQN, "qrdqn": QRDQN, "ppo": PPO}
# 저장된 학습률 스케줄(람다)을 불러오지 않도록 대체값 지정 (평가에는 불필요)
CUSTOM_OBJECTS = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0,
                  "exploration_schedule": lambda _: 0.0}


def parse_name(path: str) -> dict:
    """'ppo_dr_s0.zip' → algo=ppo, obs=dr, seed=0"""
    name = os.path.splitext(os.path.basename(path))[0]
    parts = name.split("_")
    return dict(model=name, algo=parts[0], obs=parts[1], seed=int(parts[2].lstrip("s")))


def load_model(path: str, device: str = "auto"):
    meta = parse_name(path)
    return ALGO_CLS[meta["algo"]].load(path, device=device, custom_objects=CUSTOM_OBJECTS), meta


def run_episodes(model, cond_cfg: dict, n_episodes: int, n_envs: int, seed: int,
                 eps: float = 0.0) -> list[tuple[float, int]]:
    """n_episodes 게임의 (점수, 길이[프레임]) 목록. 환경별 목표 수를 나눠 짧은 게임 편향을 막음."""
    n_envs = min(n_envs, n_episodes)
    env = make_vec_env(n_envs=n_envs, seed=seed, degrade=cond_cfg or None, train=False)
    targets = np.array([(n_episodes + i) // n_envs for i in range(n_envs)])
    counts = np.zeros(n_envs, dtype=int)
    results = []
    obs = env.reset()                                   # (n_envs, 84, 84, 4)
    rng = np.random.default_rng(seed)
    while (counts < targets).any():
        action, _ = model.predict(obs, deterministic=True)   # (n_envs,)
        if eps > 0:                                          # epsilon-탐욕: 확률 eps로 무작위 행동
            rand = rng.random(n_envs) < eps
            action = np.where(rand, rng.integers(0, env.action_space.n, n_envs), action)
        obs, _, dones, infos = env.step(action)
        for i, (done, info) in enumerate(zip(dones, infos)):
            if done and "episode" in info and counts[i] < targets[i]:
                results.append((float(info["episode"]["r"]), int(info["episode"]["l"])))
                counts[i] += 1
    env.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conds", nargs="*", default=None, help="평가할 조건 이름 (기본: 17개 전부)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eps", type=float, default=0.0, help="평가 시 무작위 행동 확률 (기본 0 = 탐욕)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "eval"))
    args = ap.parse_args()

    model, meta = load_model(args.model, args.device)
    conds = all_conditions()
    names = args.conds or list(conds.keys())
    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, f"{meta['model']}.csv")

    done_conds = set()
    if os.path.exists(out_csv):
        done_conds = set(pd.read_csv(out_csv)["cond"].unique())

    order = list(conds.keys())
    for cname in names:
        k = order.index(cname)   # 조건별 평가 시드는 전체 조건 순서 기준 (--conds로 나눠 돌려도 같은 시드)
        if cname in done_conds:
            print(f"[skip] {meta['model']} / {cname} (이미 평가됨)")
            continue
        t0 = time.time()
        res = run_episodes(model, conds[cname], args.episodes, args.n_envs, seed=10_000 + 97 * k, eps=args.eps)
        rows = [dict(**meta, cond=cname, episode=j, score=r, frames=l, success=int(r >= SUCCESS_SCORE))
                for j, (r, l) in enumerate(res)]
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        scores = np.array([r for r, _ in res])
        print(f"[eval] {meta['model']:<16} {cname:<12} 평균 {scores.mean():7.0f} ± {scores.std():6.0f} | "
              f"성공률(≥{SUCCESS_SCORE}) {np.mean(scores >= SUCCESS_SCORE)*100:5.1f}% | "
              f"{len(res)}게임 {time.time()-t0:5.0f}s")


if __name__ == "__main__":
    main()
