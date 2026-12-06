"""학습 스크립트.

예)
  python -m agents.train --algo ppo   --obs clean --seed 0
  python -m agents.train --algo ppo   --obs dr    --seed 0
  python -m agents.train --algo qrdqn --obs clean --seed 0 --deadline HH:MM   # 지정 시각에 중단·저장
  python -m agents.train --algo qrdqn --obs clean --bench          # 속도 측정 (5만 스텝)

결과
  results/models/{algo}_{obs}_s{seed}.zip          최종 모델
  results/logs/{algo}_{obs}_s{seed}/               Monitor csv(게임 점수), TensorBoard, run_info.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from sb3_contrib import QRDQN

from envs.factory import make_vec_env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def linear(start: float):
    """진행률(1→0)에 비례해 선형 감소: 학습 초반 큰 보폭 → 후반 작은 보폭"""
    return lambda progress_remaining: progress_remaining * start


# --- 하이퍼파라미터 (RL Baselines3 Zoo Atari 설정 기준) ----------------------
# DQN과 QR-DQN은 버퍼·탐색·타깃 갱신을 같게 두어 '알고리즘 차이'만 비교한다.
OFF_POLICY_COMMON = dict(
    buffer_size=100_000,            # 리플레이 버퍼 D 크기
    learning_starts=100_000,        # 이만큼 모은 뒤 학습 시작
    batch_size=32,
    train_freq=4,                   # 4스텝마다 1번 그래디언트 업데이트
    gradient_steps=1,
    target_update_interval=1000,    # 타깃 네트워크 Q_bar 복사 주기
    exploration_fraction=0.1,       # 전체의 10% 동안 epsilon 1.0 → 0.01
    exploration_final_eps=0.01,
    optimize_memory_usage=True,     # 다음 관측을 따로 저장하지 않아 RAM 절반 (실행당 약 3GB)
    replay_buffer_kwargs=dict(handle_timeout_termination=False),
)

ALGOS = {
    # 이름: (클래스, 병렬 환경 수, 설정)
    "dqn": (DQN, 1, dict(learning_rate=1e-4, **OFF_POLICY_COMMON)),
    "qrdqn": (QRDQN, 1, dict(learning_rate=5e-5, policy_kwargs=dict(n_quantiles=200),
                             **OFF_POLICY_COMMON)),
    "ppo": (PPO, 8, dict(n_steps=128, n_epochs=4, batch_size=256,
                         learning_rate=linear(2.5e-4), clip_range=linear(0.1),
                         vf_coef=0.5, ent_coef=0.01)),
}


class StopAtDeadline(BaseCallback):
    """벽시계 시각이 마감선을 넘으면 학습을 멈추고 그때까지의 모델을 저장한다 (선택 기능)."""

    def __init__(self, deadline: dt.datetime | None):
        super().__init__()
        self.deadline = deadline
        self.stopped_early = False

    def _on_step(self) -> bool:
        if self.deadline and self.n_calls % 1000 == 0 and dt.datetime.now() >= self.deadline:
            self.stopped_early = True
            print(f"[deadline] {self.deadline:%H:%M} 도달 → {self.num_timesteps} 스텝에서 학습 종료")
            return False
        return True


def parse_deadline(s: str | None) -> dt.datetime | None:
    """'HH:MM' → 가장 가까운 미래의 해당 시각"""
    if not s:
        return None
    hh, mm = map(int, s.split(":"))
    now = dt.datetime.now()
    d = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return d if d > now else d + dt.timedelta(days=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGOS.keys(), required=True)
    ap.add_argument("--obs", choices=["clean", "dr", "dr50"], default="clean",
                    help="clean=깨끗한 화면 학습 / dr=시각 도메인 랜덤화(깨끗한 화면 약 3%) / "
                         "dr50=에피소드 50%는 깨끗한 화면인 DR (후속 실험)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2_000_000, help="에이전트 스텝 (1스텝 = 4프레임)")
    ap.add_argument("--deadline", default=None, help="이 시각(HH:MM)이 되면 학습 중단 후 저장")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bench", action="store_true", help="속도 측정: 5만 스텝, 학습 5천 스텝부터, 모델 저장 안 함")
    ap.add_argument("--quick", action="store_true", help="동작 확인용 초소형 설정")
    args = ap.parse_args()

    Algo, n_envs, kwargs = ALGOS[args.algo]
    kwargs = dict(kwargs)
    steps = args.steps
    if args.bench:
        steps = 50_000
        if args.algo != "ppo":
            kwargs.update(learning_starts=5_000)
    if args.quick:
        steps = min(steps, 3_000)
        n_envs = min(n_envs, 2)
        if args.algo != "ppo":
            kwargs.update(buffer_size=5_000, learning_starts=500, target_update_interval=200)
        else:
            kwargs.update(n_steps=64, batch_size=64)

    name = f"{args.algo}_{args.obs}_s{args.seed}" + ("_bench" if args.bench else "") + ("_quick" if args.quick else "")
    log_dir = os.path.join(ROOT, "results", "logs", name)
    model_dir = os.path.join(ROOT, "results", "models")
    os.makedirs(model_dir, exist_ok=True)

    env = make_vec_env(n_envs=n_envs, seed=args.seed,
                       degrade=(None if args.obs == "clean" else args.obs),
                       train=True, monitor_dir=log_dir)

    model = Algo("CnnPolicy", env, seed=args.seed, verbose=0, device=args.device,
                 tensorboard_log=None if (args.bench or args.quick) else log_dir, **kwargs)
    print(f"[start] {name} | n_envs={n_envs} | steps={steps:,} | device={model.device}")

    stopper = StopAtDeadline(parse_deadline(args.deadline))
    callbacks = [stopper]
    if not (args.bench or args.quick):
        callbacks.append(CheckpointCallback(save_freq=max(500_000 // n_envs, 1),
                                            save_path=os.path.join(log_dir, "checkpoints"),
                                            name_prefix=name))

    t0 = time.time()
    model.learn(total_timesteps=steps, callback=CallbackList(callbacks), tb_log_name="tb")
    elapsed = time.time() - t0
    sps = model.num_timesteps / elapsed

    info = dict(algo=args.algo, obs=args.obs, seed=args.seed, target_steps=steps,
                trained_steps=int(model.num_timesteps), stopped_by_deadline=stopper.stopped_early,
                n_envs=n_envs, minutes=round(elapsed / 60, 1), steps_per_sec=round(sps, 1),
                finished_at=dt.datetime.now().isoformat(timespec="seconds"))
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    if args.bench:
        est = 2_000_000 / sps / 60
        print(f"[bench] {args.algo}: {sps:.0f} steps/s → 200만 스텝 예상 {est:.0f}분 (단독 실행 기준)")
    elif not args.quick:
        model.save(os.path.join(model_dir, name))
    else:
        model.save(os.path.join(log_dir, name))
    print(f"[done] {name}: {model.num_timesteps:,} steps, {elapsed/60:.1f} min, {sps:.0f} steps/s")
    env.close()


if __name__ == "__main__":
    main()
