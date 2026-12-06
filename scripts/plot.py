"""결과 그래프 + README용 결과 표 자동 생성.

  python -m scripts.plot              # fig1~fig4 + results/results_table.md
  python -m scripts.plot --examples   # fig5 (열화 예시 화면, 학습 결과 불필요)

그림 라벨은 글꼴 문제를 피하려고 영어로 표기한다.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from envs.degradation import COMBO, KINDS, LEVELS, all_conditions
from envs.factory import SUCCESS_SCORE as HI, SUCCESS_SCORE_LOW as LO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(ROOT, "results", "eval")
EVAL_EPS_DIR = os.path.join(ROOT, "results", "eval_eps005")   # 가치기반 모델 epsilon=0.05 평가
VALUE_BASED = ("dqn", "qrdqn")
LOG_DIR = os.path.join(ROOT, "results", "logs")
FIG_DIR = os.path.join(ROOT, "results", "figures")

# 알고리즘 = 색(고정 순서), clean/DR = 선 모양·채움으로 구분 (색만으로 구분하지 않음)
ALGO_COLOR = {"ppo": "#257de0", "qrdqn": "#f47230", "dqn": "#00b894"}
ALGO_NAME = {"ppo": "PPO", "qrdqn": "QR-DQN", "dqn": "DQN"}
GRAY, TEXT, TEXT2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
KIND_NAME = {"noise": "Noise (σ)", "blur": "Blur (σ px)", "occlusion": "Occlusion (area)",
             "drop": "Frame drop (p)", "brightness": "Brightness (gain)"}
METHOD_ORDER = [("ppo", "clean"), ("ppo", "dr"), ("ppo", "dr50"), ("qrdqn", "clean"), ("qrdqn", "dr"),
                ("dqn", "clean"), ("dqn", "dr")]
OBS_NAME = {"clean": "clean", "dr": "DR", "dr50": "DR50"}
OBS_STYLE = {"clean": ("--", "s"), "dr": ("-", "o"), "dr50": ("-.", "^")}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def label(algo: str, obs: str) -> str:
    return f"{ALGO_NAME.get(algo, algo)}-{OBS_NAME.get(obs, obs)}"


def style(algo: str, obs: str) -> dict:
    ls, mk = OBS_STYLE.get(obs, ("-", "o"))
    return dict(color=ALGO_COLOR[algo], linestyle=ls, marker=mk, linewidth=2, markersize=6)


# ---------------------------------------------------------------------------
def _read(dirpath: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(dirpath, "*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["hi"] = (df.score >= HI).astype(int)
    df["lo"] = (df.score >= LO).astype(int)
    return df


def load_eval() -> tuple[pd.DataFrame, pd.DataFrame]:
    """주 분석용 df와 참고용(가치기반 탐욕 평가) df.
    가치기반 모델은 epsilon=0.05 평가가 있으면 그것을 주 분석에 쓰고, 탐욕 평가는 참고 표로 보고한다."""
    greedy = _read(EVAL_DIR)
    if greedy.empty:
        raise SystemExit("results/eval/*.csv 가 없습니다. 평가가 끝난 뒤 실행하세요.")
    eps = _read(EVAL_EPS_DIR)
    vb = greedy.algo.isin(VALUE_BASED)
    if eps.empty:
        return greedy, pd.DataFrame()
    replaced = set(eps.model.unique())
    main_df = pd.concat([greedy[~(vb & greedy.model.isin(replaced))], eps], ignore_index=True)
    return main_df, greedy[vb]


def run_info(name: str) -> dict:
    p = os.path.join(LOG_DIR, name, "run_info.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def methods_present(df: pd.DataFrame):
    have = set(zip(df.algo, df.obs))
    return [m for m in METHOD_ORDER if m in have]


def choose_threshold(df: pd.DataFrame) -> tuple[str, int, str]:
    """계획서 4.4절 사전 규칙: clean 화면 최고 방법의 10,000점 성공률이 30% 미만이면 5,000점 기준"""
    clean = df[(df.cond == "clean") & ~df.algo.isin(["random", "fixed"])]
    best = clean.groupby(["algo", "obs"]).hi.mean().max()
    if best >= 0.30:
        return "hi", HI, f"주 기준 {HI:,}점 사용 (clean 최고 성공률 {best*100:.0f}% ≥ 30%)"
    return "lo", LO, f"보조 기준 {LO:,}점 사용 (clean 최고 성공률 {best*100:.0f}% < 30%, 사전 규칙 적용)"


# ---------------------------------------------------------------------------
def fig1_learning(df_eval: pd.DataFrame):
    """학습 곡선: Monitor 기록(실제 게임 점수) 이동평균, 시드 평균 ± 범위"""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grid = np.linspace(0, 2_000_000, 81)
    drawn = 0
    for algo, obs in METHOD_ORDER:
        curves = []
        for d in sorted(glob.glob(os.path.join(LOG_DIR, f"{algo}_{obs}_s[0-9]"))):
            mons = glob.glob(os.path.join(d, "*.monitor.csv"))
            if not mons:
                continue
            m = pd.concat([pd.read_csv(f, skiprows=1) for f in mons]).sort_values("t")
            if len(m) < 5:
                continue
            steps = m.l.cumsum().values / 4.0                 # Monitor 길이(프레임) → 에이전트 스텝
            score = m.r.rolling(20, min_periods=5).mean().values
            ok = ~np.isnan(score)
            curves.append(np.interp(grid, steps[ok], score[ok], left=np.nan, right=np.nan))
        if not curves:
            continue
        c = np.vstack(curves)
        mean = np.nanmean(c, axis=0)
        st = style(algo, obs)
        ax.plot(grid, mean, color=st["color"], linestyle=st["linestyle"], linewidth=2,
                label=f"{label(algo, obs)} (n={len(curves)})")
        if len(curves) > 1:
            ax.fill_between(grid, np.nanmin(c, 0), np.nanmax(c, 0), color=st["color"], alpha=0.12, linewidth=0)
        drawn += 1
    if drawn == 0:                                 # 학습 기록(Monitor)이 없으면 건너뜀
        plt.close(fig)
        print("[plot] 학습 기록이 없어 fig1을 건너뜀")
        return
    fixed = df_eval[df_eval.algo == "fixed"].score.mean()
    if not np.isnan(fixed):
        ax.axhline(fixed, color=GRAY, linestyle=":", linewidth=1.5)
        ax.text(grid[-1], fixed, " fixed-action exploit", color=TEXT2, va="center", fontsize=9)
    ax.set_xlabel("Agent steps (1 step = 4 frames)")
    ax.set_ylabel("Game score (training, moving avg of 20 games)")
    ax.set_title("Fig 1. Learning curves on clean vs. randomized observations")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e6:g}M"))
    if drawn:
        ax.legend(loc="upper left", ncol=2, fontsize=9)
    fig.savefig(os.path.join(FIG_DIR, "fig1_learning_curves.png"))
    plt.close(fig)


def fig2_bars(df: pd.DataFrame, key: str, thr: int):
    """clean vs 복합(combo) 성공률 막대 (시드 평균 ± 시드 간 표준편차)"""
    rows = []
    for name in ("random", "fixed"):
        sub = df[(df.algo == name) & (df.cond == "clean")]
        if len(sub):
            rows.append((name.capitalize() + ("" if name == "random" else " exploit"), None, sub[key].mean(), 0, np.nan, 0))
    for algo, obs in methods_present(df):
        sub = df[(df.algo == algo) & (df.obs == obs)]
        per_seed = sub.groupby(["seed", "cond"])[key].mean().unstack()
        c = per_seed.get("clean", pd.Series(dtype=float))
        t = per_seed.get("combo", pd.Series(dtype=float))
        rows.append((label(algo, obs), (algo, obs), c.mean(), c.std(ddof=0) if len(c) > 1 else 0,
                     t.mean(), t.std(ddof=0) if len(t) > 1 else 0))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(rows))
    w = 0.38
    for i, (name, m, cm, cs, tm, ts) in enumerate(rows):
        col = GRAY if m is None else ALGO_COLOR[m[0]]
        hatch = "//" if (m is not None and m[1] == "clean") else (".." if (m is not None and m[1] == "dr50") else None)
        ax.bar(i - w / 2, cm * 100, w - 0.03, yerr=cs * 100, color=col, alpha=0.45, hatch=hatch,
               edgecolor="white", linewidth=0, capsize=3, error_kw=dict(ecolor=TEXT2, lw=1))
        if not np.isnan(tm):
            ax.bar(i + w / 2, tm * 100, w - 0.03, yerr=ts * 100, color=col, hatch=hatch,
                   edgecolor="white", linewidth=0, capsize=3, error_kw=dict(ecolor=TEXT2, lw=1))
            ax.text(i + w / 2, tm * 100 + ts * 100 + 2, f"{tm*100:.0f}", ha="center", fontsize=8, color=TEXT)
        ax.text(i - w / 2, cm * 100 + cs * 100 + 2, f"{cm*100:.0f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [r[0] for r in rows], rotation=20, ha="right")
    ax.set_ylabel(f"Success rate (%)  [score ≥ {thr:,}]")
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
    ax.set_title("Fig 2. Clean screen (light) vs. combined degradation (dark)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#999999", alpha=0.45, label="evaluated on clean screen"),
                       Patch(color="#555555", label="evaluated on combined degradation (noise 20 + occlusion 20% + drop 0.2)"),
                       Patch(facecolor="white", edgecolor="#777777", hatch="//", label="trained on clean screen"),
                       Patch(facecolor="white", edgecolor="#777777", label="trained with DR (clean ~3%)"),
                       Patch(facecolor="white", edgecolor="#777777", hatch="..", label="trained with DR50 (clean ~52%)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "fig2_clean_vs_combo.png"))
    plt.close(fig)


def fig3_levels(df: pd.DataFrame, key: str, thr: int):
    """열화 종류별 × 강도별 성공률 (0단계 = clean, 3단계 = 학습 범위 밖)"""
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), sharey=True)
    for ax, kind in zip(axes, KINDS):
        conds = ["clean"] + [f"{kind}{i}" for i in (1, 2, 3)]
        xt = ["clean"] + [f"{v:g}" for v in LEVELS[kind]]
        for algo, obs in methods_present(df):
            sub = df[(df.algo == algo) & (df.obs == obs)]
            y = [sub[sub.cond == c][key].mean() * 100 for c in conds]
            ax.plot(range(4), y, label=label(algo, obs), **style(algo, obs))
        ax.axvspan(2.5, 3.5, color="#f2f2f2", zorder=0)
        ax.text(3, 101, "OOD", ha="center", fontsize=8, color=TEXT2)
        ax.set_xticks(range(4), xt)
        ax.set_xlim(-0.3, 3.4)
        ax.set_title(KIND_NAME[kind], fontsize=10)
        ax.set_ylim(-3, 108)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"Success rate (%)  [score ≥ {thr:,}]")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=len(l), fontsize=9)
    fig.suptitle("Fig 3. Success rate by degradation type and level (shaded = outside DR training range)",
                 fontweight="bold", color=TEXT, y=1.03)
    fig.savefig(os.path.join(FIG_DIR, "fig3_by_degradation.png"))
    plt.close(fig)


def fig4_heatmap(df: pd.DataFrame):
    """성능 유지율 = 조건별 평균 점수 / clean 평균 점수.
    clean 점수가 꼼수 정책(고정 행동)보다 낮은 모델은 '미학습'으로 회색 처리 (분모가 작아 유지율이 무의미)"""
    conds = list(all_conditions().keys())
    ms = methods_present(df)
    fixed = df[df.algo == "fixed"].score.mean()
    fixed = 4000.0 if np.isnan(fixed) else fixed
    mat = np.full((len(ms), len(conds)), np.nan)
    unlearned = []
    for i, (algo, obs) in enumerate(ms):
        sub = df[(df.algo == algo) & (df.obs == obs)]
        base = sub[sub.cond == "clean"].score.mean()
        if base < fixed:
            unlearned.append(i)
        for j, c in enumerate(conds):
            v = sub[sub.cond == c].score.mean()
            mat[i, j] = v / base if base > 0 else np.nan
    fig, ax = plt.subplots(figsize=(14, 0.6 * len(ms) + 1.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#f7f7f7", "#9cc3ee", "#257de0", "#0c3f7a"])
    shown = np.clip(mat, 0, 1.2)
    shown[unlearned, :] = np.nan
    cmap.set_bad("#e9e9e9")
    im = ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, vmin=0, vmax=1.2, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                gray = i in unlearned
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=8,
                        color=GRAY if gray else ("white" if mat[i, j] > 0.8 else TEXT))
    ax.set_xticks(range(len(conds)), conds, rotation=45, ha="right")
    ax.set_yticks(range(len(ms)), [label(*m) + ("\n(not learned)" if i in unlearned else "")
                                   for i, m in enumerate(ms)])
    ax.grid(False)
    ax.set_title("Fig 4. Performance retention (mean score / clean mean score); "
                 f"gray = clean score below fixed-action exploit ({fixed:,.0f})")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.savefig(os.path.join(FIG_DIR, "fig4_retention_heatmap.png"))
    plt.close(fig)


def fig5_examples():
    """열화 예시: 실제 BattleZone 화면(84x84)에 2단계 열화 적용"""
    from envs.degradation import DegradeWrapper
    from envs.factory import make_vec_env
    env = make_vec_env(n_envs=1, seed=3, degrade=None, train=False, subproc=False)
    env.reset()
    for _ in range(150):                          # 적이 보이는 장면까지 진행
        obs, *_ = env.step(np.array([13]))
    frame = obs[0, :, :, -1:]                      # (84, 84, 1) 가장 최근 프레임
    env.close()
    panels = [("Clean", {})] + [(f"{KIND_NAME[k]} = {LEVELS[k][1]:g}", {k: LEVELS[k][1]}) for k in KINDS] + \
             [("Combined (target)", dict(COMBO))]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.7))
    for ax, (title, cfg) in zip(axes, panels):
        w = DegradeWrapper.__new__(DegradeWrapper)   # 환경 없이 열화 함수만 사용
        w.cfg, w.rng, w.occ_every, w._prev, w._t, w._box = cfg, np.random.default_rng(1), 100, None, 0, None
        img = w.observation(frame.copy())
        if "drop" in cfg:                             # 프레임 손실은 정지 화면으로 보이지 않으므로 표기만
            title += "\n(previous frame repeated)"
        ax.imshow(img[..., 0], cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=8.5)
        ax.axis("off")
    fig.suptitle("Fig 5. What the agent sees (84×84 grayscale, level-2 degradations)", fontweight="bold", y=1.04)
    fig.savefig(os.path.join(FIG_DIR, "fig5_degradation_examples.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 시드 수준 분석: 게임을 모두 섞으면(풀링) 같은 시드의 게임끼리 닮은 점이 무시되어 신뢰구간이 과하게 좁아진다.
# 그래서 '시드 하나 = 관측 하나'로 보고 평균·표준편차·부트스트랩 CI를 따로 계산한다.
LV12 = [f"{k}{i}" for k in KINDS for i in (1, 2)]
LV3 = [f"{k}3" for k in KINDS]
SEED_METRICS = [("clean", "clean 화면 성공률", ["clean"]), ("combo", "복합(T) 성공률", ["combo"]),
                ("robust", "강건성(1·2단계)", LV12), ("ood", "OOD(3단계)", LV3)]


def seed_values(df: pd.DataFrame, algo: str, obs: str, key: str, conds: list[str]) -> np.ndarray:
    sub = df[(df.algo == algo) & (df.obs == obs) & (df.cond.isin(conds))]
    return sub.groupby("seed")[key].mean().sort_index().values * 100


def boot_mean_ci(x: np.ndarray, n: int = 5000, seed: int = 0):
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def boot_diff_ci(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 0):
    """평균 차이(a - b)의 부트스트랩 95% CI (두 그룹의 시드를 각각 다시 뽑음)"""
    if len(a) < 2 or len(b) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return tuple(np.percentile(d, [2.5, 97.5]))


def ppo_methods(df: pd.DataFrame):
    return [m for m in methods_present(df) if m[0] == "ppo"]


def fig6_seed_spread(df: pd.DataFrame, key: str, thr: int):
    """PPO 방법별 시드 하나하나의 성공률(점) + 시드 평균(가로선) + 95% CI"""
    ms = ppo_methods(df)
    if not ms:
        return
    fig, axes = plt.subplots(1, len(SEED_METRICS), figsize=(4.2 * len(SEED_METRICS), 4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (_, title, conds) in zip(axes, SEED_METRICS):
        for i, (algo, obs) in enumerate(ms):
            v = seed_values(df, algo, obs, key, conds)
            st = style(algo, obs)
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=46, color=st["color"], marker=st["marker"],
                       edgecolor="white", linewidth=1, zorder=3)
            lo, hi = boot_mean_ci(v)
            ax.plot([i - 0.25, i + 0.25], [v.mean(), v.mean()], color=TEXT, linewidth=2, zorder=4)
            if not np.isnan(lo):
                ax.plot([i, i], [lo, hi], color=TEXT2, linewidth=1.2, zorder=2)
            ax.text(i + 0.28, v.mean(), f"{v.mean():.0f}", va="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(range(len(ms)), [f"{label(*m)}\n(n={len(seed_values(df, *m, key, ['clean']))})" for m in ms])
        ax.set_title(title.replace("clean 화면 성공률", "Clean screen").replace("복합(T) 성공률", "Combined degradation")
                     .replace("강건성(1·2단계)", "Levels 1-2 (in DR range)").replace("OOD(3단계)", "Level 3 (OOD)"), fontsize=10)
        ax.set_xlim(-0.5, len(ms) - 0.3)
        ax.set_ylim(-3, 103)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"Success rate per seed (%)  [score ≥ {thr:,}]")
    fig.suptitle("Fig 6. PPO: one dot per seed, bar = seed mean, line = 95% bootstrap CI over seeds",
                 fontweight="bold", color=TEXT, y=1.03)
    fig.savefig(os.path.join(FIG_DIR, "fig6_seed_spread.png"))
    plt.close(fig)


def seed_table(df: pd.DataFrame, key: str, thr: int) -> list[str]:
    ms = ppo_methods(df)
    if not ms:
        return []
    out = [f"\n### 시드 수준 비교 — PPO (시드 하나 = 관측 하나, 기준 {thr:,}점)\n",
           "평균 ± 표준편차 [시드 단위 부트스트랩 95% CI] (최소–최대)\n",
           "| 방법 | 시드 수 | " + " | ".join(t for _, t, _ in SEED_METRICS) + " |\n|:---|:---:|" + ":---:|" * len(SEED_METRICS)]
    for algo, obs in ms:
        cells = []
        for _, _, conds in SEED_METRICS:
            v = seed_values(df, algo, obs, key, conds)
            lo, hi = boot_mean_ci(v)
            sd = v.std(ddof=1) if len(v) > 1 else 0
            cells.append(f"{v.mean():.0f} ± {sd:.0f} [{lo:.0f}–{hi:.0f}] ({v.min():.0f}–{v.max():.0f})")
        n = len(seed_values(df, algo, obs, key, ["clean"]))
        out.append(f"| **{label(algo, obs)}** | {n} | " + " | ".join(cells) + " |")
    base = ("ppo", "clean")
    if base in ms:
        out.append(f"\n**PPO-clean 대비 차이** (평균 차이 %p [부트스트랩 95% CI], 그리고 'PPO-clean 평균보다 높은 시드 수')\n")
        out.append("| 방법 | " + " | ".join(t for _, t, _ in SEED_METRICS) + " |\n|:---|" + ":---:|" * len(SEED_METRICS))
        for algo, obs in ms:
            if (algo, obs) == base:
                continue
            cells = []
            for _, _, conds in SEED_METRICS:
                a = seed_values(df, algo, obs, key, conds)
                b = seed_values(df, *base, key, conds)
                lo, hi = boot_diff_ci(a, b)
                above = int((a > b.mean()).sum())
                cells.append(f"{a.mean()-b.mean():+.0f} [{lo:+.0f}, {hi:+.0f}] · {above}/{len(a)}")
            out.append(f"| {label(algo, obs)} | " + " | ".join(cells) + " |")
        out.append("\n(CI가 0을 포함하지 않으면 시드를 바꿔도 같은 방향의 차이가 나올 가능성이 높다는 뜻. 시드 5개 수준의 작은 표본이므로 참고용)")
    return out


# ---------------------------------------------------------------------------
def tables(df: pd.DataFrame, key: str, thr: int, rule: str, greedy_vb: pd.DataFrame | None = None) -> str:
    out = [f"> 성공 판정: **{rule}**  (주 기준 {HI:,}점 / 보조 기준 {LO:,}점, 계획서 4.4절)\n"]
    if greedy_vb is not None and len(greedy_vb):
        out.append("> 평가 방식: PPO는 결정론적 행동, DQN·QR-DQN은 epsilon=0.05(Nature DQN 표준 평가). "
                   "가치기반 모델의 탐욕(epsilon=0) 평가 결과는 맨 아래 참고 표에 함께 싣는다.\n")

    # 1) 기준선
    out.append("### 기준선 (화면을 보지 않는 정책, clean 화면)\n")
    out.append("| 정책 | 게임 수 | 평균 점수 | 성공률(≥10,000) | 성공률(≥5,000) |\n|:---|:---:|:---:|:---:|:---:|")
    for name in ("random", "fixed"):
        s = df[(df.algo == name)]
        if len(s):
            out.append(f"| {'무작위' if name == 'random' else '고정 행동(후진+사격)'} | {len(s)} | "
                       f"{s.score.mean():,.0f} ± {s.score.std():,.0f} | {s.hi.mean()*100:.0f}% | {s.lo.mean()*100:.0f}% |")

    # 2) 핵심 비교표
    lv12 = [f"{k}{i}" for k in KINDS for i in (1, 2)]
    lv3 = [f"{k}3" for k in KINDS]
    out.append(f"\n### 방법별 핵심 지표 (성공 기준 {thr:,}점, 시드 풀링, 괄호 = 부트스트랩 95% CI)\n")
    out.append("| 방법 | 시드 | 실제 학습량 | clean 평균 점수 | clean 성공률 | 복합(T) 성공률 | 전이 격차 | "
               "강건성(1·2단계) | OOD(3단계) | 성능 유지율 |\n|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for algo, obs in methods_present(df):
        sub = df[(df.algo == algo) & (df.obs == obs)]
        seeds = sorted(sub.seed.unique())
        steps = [run_info(f"{algo}_{obs}_s{s}").get("trained_steps") for s in seeds]
        steps_txt = "/".join(f"{x/1e6:.1f}M" if x else "?" for x in steps)
        c = sub[sub.cond == "clean"]
        t = sub[sub.cond == "combo"]
        clo, chi = bootstrap_ci(c[key].values)
        tlo, thi = bootstrap_ci(t[key].values)
        rob = sub[sub.cond.isin(lv12)][key].mean()
        ood = sub[sub.cond.isin(lv3)][key].mean()
        deg = sub[sub.cond != "clean"].score.mean()
        ret = deg / c.score.mean() if c.score.mean() > 0 else np.nan
        out.append(f"| **{label(algo, obs)}** | {len(seeds)} | {steps_txt} | {c.score.mean():,.0f} | "
                   f"{c[key].mean()*100:.0f}% ({clo*100:.0f}–{chi*100:.0f}) | {t[key].mean()*100:.0f}% "
                   f"({tlo*100:.0f}–{thi*100:.0f}) | {(c[key].mean()-t[key].mean())*100:+.0f}%p | "
                   f"{rob*100:.0f}% | {ood*100:.0f}% | {ret:.2f} |")

    # 3) 시드별
    out.append(f"\n### 시드별 성공률 (clean / 복합 T, 기준 {thr:,}점)\n")
    max_seed = int(df[~df.algo.isin(["random", "fixed"])].seed.max()) + 1
    out.append("| 방법 | " + " | ".join(f"시드 {s}" for s in range(max_seed)) + " |\n|:---|" + ":---:|" * max_seed)
    for algo, obs in methods_present(df):
        sub = df[(df.algo == algo) & (df.obs == obs)]
        cells = []
        for s in range(max_seed):
            ss = sub[sub.seed == s]
            if len(ss) == 0:
                cells.append("—")
            else:
                cells.append(f"{ss[ss.cond=='clean'][key].mean()*100:.0f}% / {ss[ss.cond=='combo'][key].mean()*100:.0f}%")
        out.append(f"| {label(algo, obs)} | " + " | ".join(cells) + " |")

    out.extend(seed_table(df, key, thr))

    # 4) 조건별 전체
    conds = list(all_conditions().keys())
    out.append(f"\n### 조건별 성공률 전체 (기준 {thr:,}점)\n")
    out.append("| 방법 | " + " | ".join(conds) + " |\n|:---|" + ":---:|" * len(conds))
    for algo, obs in methods_present(df):
        sub = df[(df.algo == algo) & (df.obs == obs)]
        out.append(f"| {label(algo, obs)} | " + " | ".join(
            f"{sub[sub.cond == c][key].mean()*100:.0f}" if (sub.cond == c).any() else "—" for c in conds) + " |")

    # 5) 참고: 가치기반 탐욕 평가
    if greedy_vb is not None and len(greedy_vb):
        out.append("\n### 참고: 가치기반 모델의 탐욕(epsilon=0) 평가 — 평균 점수\n")
        out.append("| 방법 | clean | combo | 17개 조건 평균 |\n|:---|:---:|:---:|:---:|")
        for algo, obs in methods_present(greedy_vb):
            sub = greedy_vb[(greedy_vb.algo == algo) & (greedy_vb.obs == obs)]
            out.append(f"| {label(algo, obs)} | {sub[sub.cond=='clean'].score.mean():,.0f} | "
                       f"{sub[sub.cond=='combo'].score.mean():,.0f} | {sub.score.mean():,.0f} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", action="store_true", help="fig5(열화 예시)만 생성")
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    if args.examples:
        fig5_examples()
        print("[plot] fig5 저장")
        return
    df, greedy_vb = load_eval()
    key, thr, rule = choose_threshold(df)
    print(f"[plot] {rule}")
    fig1_learning(df)
    fig2_bars(df, key, thr)
    fig3_levels(df, key, thr)
    fig4_heatmap(df)
    fig6_seed_spread(df, key, thr)
    md = tables(df, key, thr, rule, greedy_vb)
    with open(os.path.join(ROOT, "results", "results_table.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"[plot] 그림 저장: {FIG_DIR}")


if __name__ == "__main__":
    main()
