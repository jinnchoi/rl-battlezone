"""관측 열화(Observation Degradation) 래퍼.

AtariWrapper가 만든 84x84x1 흑백 프레임 s_t에 '센서·영상 열화' D_xi를 입혀
에이전트가 보는 관측 o_t = D_xi(s_t) 를 만든다. (실제 상태 ≠ 관측 → POMDP)

  noise      : o = clip(s + eps), eps ~ N(0, sigma^2)      센서 잡음
  blur       : o = G_sigma * s (가우시안 필터)              초점 불량·저해상도
  occlusion  : 화면 면적 비율 rho를 회색 사각형으로 가림     연막·먼지
  drop       : 확률 p로 새 프레임 대신 직전 프레임 전달      통신 지연·프레임 손실
  brightness : o = g * s (밝기 배율 g<1)                    야간·저조도

적용 순서: drop 판정 → blur → occlusion → brightness → noise
"""
from __future__ import annotations

import cv2
import gymnasium as gym
import numpy as np

# ---------------------------------------------------------------------------
# 평가 조건: 종류별 3단계. 3단계(가장 강함)는 DR 학습 범위 밖(OOD).
# ---------------------------------------------------------------------------
LEVELS = {
    "noise": [10.0, 20.0, 40.0],       # 픽셀값(0~255) 단위 표준편차
    "blur": [0.8, 1.5, 2.5],           # 가우시안 표준편차(픽셀)
    "occlusion": [0.10, 0.20, 0.35],   # 가려지는 면적 비율
    "drop": [0.10, 0.20, 0.40],        # 프레임 손실 확률
    "brightness": [0.70, 0.50, 0.30],  # 밝기 배율 (작을수록 어두움)
}
KINDS = list(LEVELS.keys())

# 복합 조건 T: "실전 조건" 대표값 (모든 요소가 DR 범위 안)
COMBO = {"noise": 20.0, "occlusion": 0.20, "drop": 0.20}

# DR 학습 분포 p(xi): 종류별로 확률 0.5로 켜지고, 켜지면 아래 범위에서 균등 추출
DR_RANGE = {
    "noise": (0.0, 25.0),
    "blur": (0.0, 1.8),
    "occlusion": (0.0, 0.22),
    "drop": (0.0, 0.25),
    "brightness": (0.45, 1.0),
}
DR_ACTIVE_PROB = 0.5
# 위 분포에서 열화가 하나도 안 켜질 확률 = 0.5^5 ≈ 3%. 후속 실험(dr50)은 에피소드의 50%를 깨끗한 화면으로 고정한다.
DR50_CLEAN_PROB = 0.5


def all_conditions() -> dict[str, dict[str, float]]:
    """평가 조건 17개: clean + 5종 x 3단계 + combo"""
    conds: dict[str, dict[str, float]] = {"clean": {}}
    for kind, levels in LEVELS.items():
        for i, lv in enumerate(levels, start=1):
            conds[f"{kind}{i}"] = {kind: lv}
    conds["combo"] = dict(COMBO)
    return conds


def condition_meta(name: str) -> tuple[str, int]:
    """조건 이름 → (종류, 단계). clean=('clean',0), combo=('combo',-1)"""
    if name in ("clean", "combo"):
        return name, (0 if name == "clean" else -1)
    return name[:-1], int(name[-1])


class DegradeWrapper(gym.ObservationWrapper):
    """84x84x1 uint8 관측에 열화를 적용한다.

    mode="fixed": cfg의 열화를 항상 적용 (평가)
    mode="dr"   : reset마다 열화 종류·강도를 새로 추출 (도메인 랜덤화 학습)
                  clean_prob > 0 이면 그 확률로 열화 없는 깨끗한 화면 에피소드 (후속 실험 dr50)
    """

    def __init__(self, env: gym.Env, cfg: dict[str, float] | None = None,
                 mode: str = "fixed", seed: int = 0, occlusion_move_every: int = 100,
                 clean_prob: float = 0.0):
        super().__init__(env)
        assert mode in ("fixed", "dr")
        self.mode = mode
        self.cfg = dict(cfg or {})
        self.rng = np.random.default_rng(seed)
        self.occ_every = occlusion_move_every
        self.clean_prob = clean_prob
        self._prev = None
        self._t = 0
        self._box = None

    def _sample_dr_cfg(self) -> dict[str, float]:
        cfg = {}
        for kind, (lo, hi) in DR_RANGE.items():
            if self.rng.random() < DR_ACTIVE_PROB:
                cfg[kind] = float(self.rng.uniform(lo, hi))
        return cfg

    def _new_box(self, h: int, w: int):
        frac = self.cfg.get("occlusion", 0.0)
        bh = max(1, int(round(h * np.sqrt(frac))))
        bw = max(1, int(round(w * np.sqrt(frac))))
        y = int(self.rng.integers(0, h - bh + 1))
        x = int(self.rng.integers(0, w - bw + 1))
        return y, x, bh, bw

    def reset(self, **kwargs):
        if self.mode == "dr":
            # clean_prob=0(기존 dr)일 때는 난수를 추가로 쓰지 않아 기존 실험과 동일한 난수 흐름 유지
            if self.clean_prob > 0 and self.rng.random() < self.clean_prob:
                self.cfg = {}
            else:
                self.cfg = self._sample_dr_cfg()
        obs, info = self.env.reset(**kwargs)
        self._prev, self._t, self._box = None, 0, None
        info = dict(info)
        info["degrade_cfg"] = dict(self.cfg)
        return self.observation(obs), info

    def observation(self, obs: np.ndarray) -> np.ndarray:
        # obs: (84, 84, 1) uint8  →  반환: (84, 84, 1) uint8
        cfg = self.cfg
        if not cfg:
            return obs

        # (drop) 확률 p로 직전 관측 재전달
        p = cfg.get("drop", 0.0)
        if self._prev is not None and p > 0 and self.rng.random() < p:
            self._t += 1
            return self._prev

        img = obs[..., 0].astype(np.float32)          # (84, 84)
        h, w = img.shape

        sb = cfg.get("blur", 0.0)                      # (blur) o = G * s
        if sb > 0.05:
            img = cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=sb)

        if cfg.get("occlusion", 0.0) > 0.005:          # (occlusion) 회색 사각형
            if self._box is None or self._t % self.occ_every == 0:
                self._box = self._new_box(h, w)
            y, x, bh, bw = self._box
            img[y:y + bh, x:x + bw] = 128.0

        g = cfg.get("brightness", 1.0)                 # (brightness) o = g * s
        if g < 0.999:
            img = img * g

        sigma = cfg.get("noise", 0.0)                  # (noise) o = s + eps
        if sigma > 0:
            img = img + self.rng.normal(0.0, sigma, size=img.shape).astype(np.float32)

        out = np.clip(img, 0, 255).astype(np.uint8)[..., None]
        self._prev = out
        self._t += 1
        return out
