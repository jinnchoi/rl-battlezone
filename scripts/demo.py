"""학습된 모델 시연: 지정한 열화 조건에서 플레이하고 점수·성공 여부를 출력한다. (GPU 없어도 동작)

  python -m scripts.demo --model results/models/ppo_dr_s0.zip --cond combo --episodes 3
  python -m scripts.demo --model results/models/ppo_clean_s0.zip --cond clean
  # 발표용 GIF: 같은 조건에서 두 모델을 나란히 (에이전트가 실제로 보는 화면)
  python -m scripts.demo --model results/models/ppo_clean_s0.zip --compare results/models/ppo_dr_s0.zip \
                         --cond combo --gif media/clean_vs_dr_combo.gif

조건 이름: clean, noise1~3, blur1~3, occlusion1~3, drop1~3, brightness1~3, combo
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from envs.degradation import all_conditions
from envs.factory import SUCCESS_SCORE, SUCCESS_SCORE_LOW, make_vec_env
from scripts.evaluate import load_model


def view(obs: np.ndarray, title: str, score: float, scale: int = 3) -> np.ndarray:
    """에이전트 관측(가장 최근 프레임)을 확대하고 이름·점수를 적은 RGB 이미지 (h, w, 3)"""
    img = cv2.resize(obs[0, :, :, -1], (84 * scale, 84 * scale), interpolation=cv2.INTER_NEAREST)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    bar = np.full((28, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f"{title}  score {score:,.0f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (25, 25, 25), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--compare", default=None, help="나란히 비교할 두 번째 모델 (GIF용)")
    ap.add_argument("--cond", default="combo", choices=list(all_conditions().keys()))
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--gif", default=None, help="GIF 저장 경로 (첫 게임 앞부분 --gif-seconds초, 약 10MB 이하)")
    ap.add_argument("--gif-seconds", type=int, default=20)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = all_conditions()[args.cond]
    paths = [args.model] + ([args.compare] if args.compare else [])
    models = [load_model(p, args.device) for p in paths]
    frames, max_frames = [], args.gif_seconds * 10        # 3스텝마다 1장, 10fps (파일 크기 제한)

    for ep in range(args.episodes):
        envs = [make_vec_env(n_envs=1, seed=args.seed + ep, degrade=cfg or None, train=False, subproc=False)
                for _ in models]
        obs = [e.reset() for e in envs]
        live, scores, t = [True] * len(models), [0.0] * len(models), 0
        while any(live):
            for k, ((model, meta), env) in enumerate(zip(models, envs)):
                if not live[k]:
                    continue
                a, _ = model.predict(obs[k], deterministic=True)
                obs[k], r, done, info = env.step(a)
                scores[k] += float(r[0])                       # 평가 모드는 원점수(자르지 않음)
                if done[0] and "episode" in info[0]:
                    scores[k] = float(info[0]["episode"]["r"])
                    live[k] = False
            if args.gif and ep == 0 and len(frames) < max_frames and t % 3 == 0:
                panels = [view(o, m[1]["model"], s) for o, m, s in zip(obs, models, scores)]
                frames.append(np.hstack(panels) if len(panels) > 1 else panels[0])
            t += 1
        for (model, meta), s in zip(models, scores):
            tag = "성공" if s >= SUCCESS_SCORE else ("부분 성공" if s >= SUCCESS_SCORE_LOW else "실패")
            print(f"[demo] 게임 {ep+1} | {meta['model']:<16} | 조건 {args.cond:<11} | 점수 {s:>7,.0f} | {tag}")
        for e in envs:
            e.close()

    if args.gif and frames:
        import imageio.v2 as imageio
        imageio.mimsave(args.gif, frames, duration=0.1, loop=0)
        print(f"[demo] GIF 저장: {args.gif} ({len(frames)}장)")


if __name__ == "__main__":
    main()
