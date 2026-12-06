"""BattleZone 환경 생성.

래퍼 순서 (안쪽 → 바깥쪽):
  ALE/BattleZone-v5 (frameskip=1, sticky action 0.25)
  → Monitor              : 실제 게임 1판 점수·길이(프레임) 기록
  → AtariWrapper         : 무작위 NOOP 시작, 4프레임 건너뛰기, 84x84 흑백 변환
  → DegradeWrapper       : 관측 열화 (clean이면 아무것도 안 함)
  → [VecEnv] VecFrameStack(4) : 최근 4프레임을 쌓아 움직임 정보 제공
최종 관측 텐서: (n_envs, 84, 84, 4) → SB3가 (n_envs, 4, 84, 84)로 전치해 CNN에 입력
"""
from __future__ import annotations

import os

import ale_py
import gymnasium as gym
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack

from envs.degradation import DR50_CLEAN_PROB, DegradeWrapper

gym.register_envs(ale_py)

ENV_ID = "ALE/BattleZone-v5"
# 성공 기준 (결과를 보기 전에 고정, 계획서 4.4절)
SUCCESS_SCORE = 10_000      # 주 기준: 한 게임 10,000점 이상
SUCCESS_SCORE_LOW = 5_000   # 보조 기준: 고정 행동 꼼수 정책의 최고점(4,000) 초과
MAX_FRAMES = 36_000         # 게임 1판 상한 = 10분(60fps). 학습·평가 동일 적용 (평가 시간 단축)


def _make_one(rank: int, seed: int, degrade: dict | str | None, train: bool,
              monitor_dir: str | None):
    def _init():
        env = gym.make(ENV_ID, frameskip=1, repeat_action_probability=0.25,
                       full_action_space=False, max_num_frames_per_episode=MAX_FRAMES)
        mon_path = os.path.join(monitor_dir, str(rank)) if monitor_dir else None
        env = Monitor(env, filename=mon_path)
        # 학습: 목숨 하나 잃으면 에피소드 종료로 취급(학습 신호 강화). 평가: 실제 게임 끝까지.
        env = AtariWrapper(env, noop_max=30, frame_skip=4, screen_size=84,
                           terminal_on_life_loss=train, clip_reward=train)
        if degrade == "dr":
            env = DegradeWrapper(env, mode="dr", seed=seed * 1000 + rank)
        elif degrade == "dr50":
            env = DegradeWrapper(env, mode="dr", seed=seed * 1000 + rank, clean_prob=DR50_CLEAN_PROB)
        elif degrade:
            env = DegradeWrapper(env, cfg=degrade, mode="fixed", seed=seed * 1000 + rank)
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init


def make_vec_env(n_envs: int = 1, seed: int = 0, degrade: dict | str | None = None,
                 train: bool = True, monitor_dir: str | None = None, subproc: bool = True):
    """degrade: None/{}=깨끗한 관측, "dr"=도메인 랜덤화, "dr50"=에피소드 50%는 깨끗한 화면인 DR,
    dict=고정 열화 (예: {"noise": 20})"""
    if monitor_dir:
        os.makedirs(monitor_dir, exist_ok=True)
    fns = [_make_one(i, seed, degrade, train, monitor_dir) for i in range(n_envs)]
    venv = SubprocVecEnv(fns) if (subproc and n_envs > 1) else DummyVecEnv(fns)
    return VecFrameStack(venv, n_stack=4)
