# 깨끗한 화면으로 배운 AI는 흐린 화면에서도 싸울 수 있는가?
### 시각 도메인 랜덤화를 이용한 관측 열화 강건성 연구 — Gymnasium Atari `ALE/BattleZone-v5`

> 강화학습 Term Project · 연구 계획 및 과정 기록(환경 선정 경위, 설계 판단, 실패와 수정): [`docs/term_project_plan.md`](docs/term_project_plan.md)

1인칭 전차 전투 게임 BattleZone에서 **깨끗한 화면으로만 학습한 정책**이 **노이즈·흐림·가림(연막)·프레임 손실·조명 저하**가 섞인 화면에서 얼마나 무너지는지 측정하고, 학습 때 화면 열화를 무작위로 섞는 **시각 도메인 랜덤화(DR)** 로 성능이 얼마나 유지되는지 DQN·QR-DQN·PPO에서 비교했습니다.

<!-- RESULT_HEADLINE -->
> **핵심 결과**
> 1. 깨끗한 화면으로 학습한 PPO는 깨끗한 화면 성공률 **77%** 가 복합 열화 화면에서 **23%** 로 떨어졌다 (전이 격차 **53%p**, 시드 3개). 흐림·가림에 특히 취약했다.
> 2. 시각 도메인 랜덤화(DR) PPO는 열화 화면에서 성능을 잘 유지했지만(유지율 1.03) 깨끗한 화면 성공률이 22%에 그쳐, **200만 스텝 학습 예산에서는 복합 열화 성공률을 높이지 못했다 (23% vs 23%)**. 가설 H3는 이 예산에서 기각.
> 3. 원인 분석: 설계한 DR 분포에서 **완전히 깨끗한 화면의 비율이 3%(0.5⁵)** 에 불과했고, 다양한 화면을 동시에 배우느라 학습이 느려졌다(학습 곡선 Fig 1).
> 4. 사전 점검에서 Robotank는 "회전하며 계속 사격"만으로 인간 기준점을 넘는 허점이 있어 환경을 BattleZone으로 바꿨다 (2.1절).

<!-- RESULT_GIF -->
![복합 열화 화면에서 clean 정책(왼쪽) vs DR 정책(오른쪽)](media/clean_vs_dr_combo.gif)

*복합 열화(노이즈 20 + 가림 20% + 프레임 손실 0.2) 화면에서 PPO-clean 시드 0(왼쪽)과 PPO-DR 시드 0(오른쪽), 게임 앞부분 20초. 에이전트가 실제로 보는 84×84 화면. 시연 모델은 결과를 보고 고르지 않고 같은 시드 번호(0)로 짝지었다. 이 한 게임의 최종 점수는 clean 1,000점, DR 7,000점이지만, **평가 전체(시드 3개 × 20게임)로 보면 복합 열화 성공률은 두 방법 모두 23%로 같다** (5.2절).*

---

## 0. 5분 재현 (학습 없이 결과 확인)

**모델 체크포인트**: [`results/models/`](results/models/) — 학습을 마친 모델 12개 (Stable-Baselines3 `.zip`, 신경망 가중치 포함)

| 파일 | 내용 |
| :--- | :--- |
| `ppo_clean_s{0,1,2}.zip` / `ppo_dr_s{0,1,2}.zip` | PPO, 깨끗한 화면 학습 / 도메인 랜덤화 학습 |
| `qrdqn_clean_s{0,1}.zip` / `qrdqn_dr_s{0,1}.zip` | QR-DQN, 깨끗한 화면 / 도메인 랜덤화 |
| `dqn_clean_s{0,1}.zip` | DQN, 깨끗한 화면 |

(학습 중 50만 스텝마다 저장한 중간 체크포인트는 용량(약 1.5GB) 때문에 저장소에서 제외)

```bash
pip install -r requirements.txt          # PyTorch는 1절 참고 (GPU가 없어도 시연은 CPU로 동작)
python -m scripts.demo --model results/models/ppo_dr_s0.zip    --cond combo --episodes 3
python -m scripts.demo --model results/models/ppo_clean_s0.zip --cond combo --episodes 3
```
- `combo` = 노이즈 20 + 화면 20% 가림 + 프레임 손실 0.2 (복합 열화 조건)
- 출력 예: `[demo] 게임 1 | ppo_dr_s0 | 조건 combo | 점수 12,000 | 성공`
- 저장된 평가 결과로 그래프·표 다시 만들기: `python -m scripts.plot`

---

## 1. 연구 배경

| 본 실험의 요소 | 현장(국방 AI) 맥락 |
| :--- | :--- |
| 깨끗한 화면(학습 환경) | 외부망의 **합성 데이터**, 훈련 시뮬레이터의 **학습용 렌더링 화면** |
| 열화된 화면(목표 환경) | 실제 **감시·센서 영상**: 잡음, 초점 불량, 연막·먼지, 통신 프레임 손실, 야간·저조도 |
| 시각 도메인 랜덤화 | 합성 데이터를 **다양한 품질로** 만들어 실제 데이터 분포를 덮는 전략 |
| 전이 격차 | 외부에서 만든 모델을 실제 영상 환경에 가져갔을 때의 성능 하락 |

강의에서 Sim-to-Real의 대표 해법으로 소개된 도메인 랜덤화, 특히 영상 분야의 "리셋할 때마다 조명·배경을 바꿔 학습"하는 방법을 직접 검증하는 구성입니다.

> ⚠️ Atari 화면에 인위적 열화를 입힌 **축소 모델**이며, 실제 영상의 열화 분포를 재현했다고 주장하지 않습니다.

---

## 2. 환경 분석

### 2.1 환경 선정 — "화면을 보지 않는 꼼수"부터 점검

환경을 받은 직후 **한 가지 행동만 반복하는 정책 18종**을 모두 돌려 봤습니다.

| 환경 | 고정 행동 정책 최고점 | 인간 기준점 | 판정 |
| :--- | :---: | :---: | :--- |
| Robotank | **13~20점** ("회전하며 계속 사격") | 11.9 | ❌ 화면을 안 보는 꼼수가 인간보다 높음 → 열화 실험 불성립 |
| **BattleZone** | **4,000점** ("후진하며 계속 사격") | 37,187 | ✅ 높은 점수에는 조준이 필요 |

화면을 보지 않는 정책은 화면 열화에 완벽히 "강건"하므로, 이런 꼼수가 통하는 환경에서는 강건성 비교가 의미가 없습니다. 그래서 **무작위 정책과 꼼수 정책을 기준선으로 항상 함께 측정**합니다.

### 2.2 관측·행동·보상

| 항목 | 내용 |
| :--- | :--- |
| 관측 | 원본 210×160 컬러 → 84×84 흑백 × 최근 4프레임 = `(4, 84, 84)` |
| 행동 | `Discrete(18)` — 정지·사격 + 이동 8방향 × 사격 여부 |
| 보상 | 적 격파 점수(전차 1대 1,000점 등). 학습 시에는 부호로 잘라 격파 1회 = +1 |
| 확률성 | sticky action 0.25 (행동 순서 암기 방지) |
| 게임 길이 | 1판 최대 **10분(36,000프레임)** — 학습·평가 동일 |
| 학습 시 에피소드 | 목숨 하나를 잃으면 종료로 처리(Atari 표준) / 평가는 실제 게임 끝까지 |

### 2.3 성공 판정 (결과를 보기 전에 고정)

| 판정 | 기준 | 근거 |
| :--- | :--- | :--- |
| 성공 (주 기준) | 10분 게임 **10,000점 이상** | 꼼수(4,000점)의 2.5배 → 조준해야 도달 |
| 부분 성공 (보조 기준) | **5,000점 이상** | 모든 고정 행동 정책(최고 4,000점)보다 높음 |

사전 규칙: clean 화면 최고 방법의 10,000점 성공률이 30% 미만이면 핵심 비교는 5,000점 기준을 씁니다. (`scripts/plot.py`의 `choose_threshold`가 자동 적용)

---

## 3. 문제 정식화

### 3.1 관측 열화가 있는 POMDP

$$
o_t = D_\xi(s_t),\qquad \xi = (\sigma_{\text{noise}},\ \sigma_{\text{blur}},\ \rho_{\text{occ}},\ p_{\text{drop}},\ g_{\text{bright}})
$$

게임 규칙과 보상은 그대로이고 **에이전트가 보는 화면 $o_t$만 실제 화면 $s_t$와 달라집니다.**

| 열화 | 수식 | 1단계 | 2단계 | 3단계(OOD) | 현장 비유 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 노이즈 | $o=\mathrm{clip}(s+\epsilon),\ \epsilon\sim\mathcal N(0,\sigma^2)$ | 10 | 20 | 40 | 센서 잡음 |
| 흐림 | $o=G_{\sigma_b}*s$ | 0.8 | 1.5 | 2.5 | 초점 불량 |
| 가림 | 면적 $\rho$를 회색 사각형으로 가림(100스텝마다 이동) | 10% | 20% | 35% | 연막·먼지 |
| 프레임 손실 | 확률 $p$로 직전 화면 반복 | 0.1 | 0.2 | 0.4 | 통신 지연 |
| 조명 저하 | $o=g\cdot s$ | 0.7 | 0.5 | 0.3 | 야간·저조도 |
| 복합(T) | 노이즈 20 + 가림 20% + 프레임 손실 0.2 | | | | 실전 조건 대표 |

![열화 예시](results/figures/fig5_degradation_examples.png)

### 3.2 학습 목표

$$
\pi^*_{\text{clean}}=\arg\max_\pi J_{\xi_0}(\pi),\qquad
\pi^*_{\text{DR}}=\arg\max_\pi \mathbb E_{\xi\sim p(\xi)}\big[J_\xi(\pi)\big],\qquad
J_\xi(\pi)=\mathbb E_{\pi,D_\xi}\Big[\textstyle\sum_t\gamma^t r_t\Big]
$$

$p(\xi)$: 리셋마다 열화 종류별로 확률 0.5로 켜고, 켜지면 강도를 균등분포에서 뽑습니다(노이즈 0~25, 흐림 0~1.8, 가림 0~22%, 프레임 손실 0~0.25, 밝기 0.45~1.0). **평가 1·2단계는 학습 범위 안, 3단계는 밖(OOD)** 입니다.

### 3.3 알고리즘

| 알고리즘 | 계열 | 손실/목적 | 비고 |
| :--- | :--- | :--- | :--- |
| DQN | 가치기반, 오프폴리시 | $\big(r+\gamma\max_{a'}Q_{\bar\theta}(o',a')-Q_\theta(o,a)\big)^2$ | 리플레이 버퍼 10만, 타깃 네트워크 |
| QR-DQN | 분포형 가치기반 | Q를 분위수 200개 분포로 학습, 분위수 Huber 손실 | DQN과 버퍼·탐색·타깃 갱신 동일 |
| PPO | 정책기반, 온폴리시 | $\mathbb E\big[\min(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1\pm\epsilon)\hat A_t)\big]$ | 환경 8개 병렬 |

세 알고리즘 모두 같은 CNN(합성곱 3층 + 완전연결 512)과 같은 입력 `(4, 84, 84)`를 씁니다. 하이퍼파라미터는 RL Baselines3 Zoo의 Atari 설정입니다.

### 3.4 수식 ↔ 코드 대응

| 수식·개념 | 코드 위치 |
| :--- | :--- |
| $o_t = D_\xi(s_t)$ | `envs/degradation.py` → `DegradeWrapper.observation()` |
| $\xi \sim p(\xi)$ (리셋마다) | `envs/degradation.py` → `DegradeWrapper._sample_dr_cfg()`, `reset()` |
| 평가 조건 17개 | `envs/degradation.py` → `all_conditions()` |
| 4프레임 쌓기 `(4,84,84)` | `envs/factory.py` → `VecFrameStack(n_stack=4)` |
| 버퍼 $\mathcal D$, $\epsilon$-탐욕, 타깃 $Q_{\bar\theta}$ | `agents/train.py` → `OFF_POLICY_COMMON` |
| PPO clip $\epsilon$, 학습률 선형 감소 | `agents/train.py` → `ALGOS["ppo"]`, `linear()` |
| 성공 판정 | `envs/factory.py` → `SUCCESS_SCORE`, `SUCCESS_SCORE_LOW` |

---

## 4. 실험 설계

| 실험 | 내용 | 시드 |
| :--- | :--- | :---: |
| 0 | 무작위 정책, 고정 행동(꼼수) 정책 | — |
| 1 | PPO clean vs PPO DR | 0, 1, 2 |
| 2 | QR-DQN clean vs QR-DQN DR | 0, 1 |
| 3 | DQN clean | 0, 1 |

- 학습량: 실행당 **200만 에이전트 스텝 = 800만 프레임** (논문 표준 2억 프레임의 4%, 제한된 계산 자원에 맞춘 축소). 학습 마감 시각에 걸린 실행은 그 시점 모델을 쓰고 실제 학습량을 표에 적었습니다.
- 평가: 17개 조건 × 조건당 10~20게임 (PPO·QR-DQN 20게임, DQN 10게임). PPO는 결정론적 행동, DQN·QR-DQN은 ε=0.05.
- 장비: Ryzen 9 5900X, RAM 32GB, RTX 3080 Ti.

---

## 5. 결과

<!-- RESULTS -->
- 성공 기준: clean 화면 최고 성공률이 77%(≥ 30%)라 사전 규칙대로 **주 기준 10,000점**을 사용했습니다.
- 평가 방식: PPO는 결정론적 행동, DQN·QR-DQN은 **ε=0.05** (Nature DQN 표준 평가). 처음에는 모든 모델을 탐욕(ε=0)으로 평가했으나 QR-DQN이 무작위 정책보다 낮게 나와, 한 행동을 반복하며 갇히는 현상을 배제하려고 원 논문 방식으로 **추가 평가**했습니다(결과를 본 뒤 추가한 절차임을 밝힙니다). 결론은 같았고, 탐욕 평가 결과도 아래 표에 함께 실었습니다.
- 전체 표: [`results/results_table.md`](results/results_table.md) (조건 17개별 성공률, 시드별 값, 가치기반 탐욕 평가 포함)

### 5.1 기준선

| 정책 | 평균 점수 | 성공률(≥10,000) |
| :--- | :---: | :---: |
| 무작위 | 2,600 ± 3,102 | 10% (20게임 중 2게임) |
| 고정 행동(후진하며 사격) | 4,000 ± 0 | 0% |

### 5.2 방법별 핵심 지표 (성공 기준 10,000점, 괄호 = 부트스트랩 95% CI)

| 방법 | 시드 | clean 평균 점수 | clean 성공률 | 복합(T) 성공률 | 전이 격차 | 강건성(1·2단계) | OOD(3단계) | 성능 유지율 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PPO-clean** | 3 | 15,183 | **77%** (65–87) | 23% (13–35) | **+53%p** | **60%** | **34%** | 0.72 |
| **PPO-DR** | 3 | 5,417 | 22% (12–32) | 23% (13–33) | −2%p | 19% | 20% | 1.03 |
| QR-DQN-clean | 2 | 2,000 | 0% | 5% | — | 4% | 3% | (미학습) |
| QR-DQN-DR | 2 | 5,600 | 20% (5–40) | 15% (0–30) | +5%p | 7% | 5% | 0.65 |
| DQN-clean | 2 | 10,600 | 60% (40–80) | 15% (0–30) | +45%p | 56% | 22% | 0.87 |

- 강건성 = 1·2단계 열화 10개 조건의 평균 성공률, OOD = 3단계 5개 조건의 평균 성공률, 성능 유지율 = 열화 조건 평균 점수 ÷ clean 평균 점수
- 시드별 clean / 복합 성공률: PPO-clean 100/30, 45/20, 85/20 · PPO-DR 50/10, 0/30, 15/30 → **같은 설정에서도 시드 간 차이가 매우 큼**

### 5.3 그림

![학습 곡선](results/figures/fig1_learning_curves.png)
**Fig 1.** 학습 중 게임 점수. PPO-clean은 약 40만 스텝에서 꼼수(4,000점)를 넘어섰고, PPO-DR은 같은 예산에서 약 6,000점까지만 올랐다. QR-DQN은 200만 스텝 동안 꼼수 수준에 머물렀다.

![clean vs 복합 열화](results/figures/fig2_clean_vs_combo.png)
**Fig 2.** clean 화면(옅은 색) vs 복합 열화(진한 색) 성공률. 빗금 = 깨끗한 화면으로 학습.

![열화 종류별](results/figures/fig3_by_degradation.png)
**Fig 3.** 열화 종류·강도별 성공률. 회색 영역 = DR 학습 범위 밖(OOD).

![성능 유지율](results/figures/fig4_retention_heatmap.png)
**Fig 4.** 성능 유지율. 회색 행 = clean 점수가 꼼수보다 낮아 유지율이 의미 없는 모델.

---

## 6. 논의와 한계

<!-- DISCUSSION -->
**가설 검증 요약**

| 가설 | 결과 | 근거 |
| :--- | :---: | :--- |
| H1. 열화가 커지면 성공률이 크게 떨어진다 | **지지** | PPO-clean 77% → 복합 23%, 흐림 3단계 2%, 가림 3단계 12% |
| H2. 알고리즘마다 취약한 열화가 다르다 | **부분 지지** | PPO는 흐림에 취약(흐림 3단계 평균 1,650점), DQN은 상대적으로 강함(7,100점) 대신 노이즈·조명 3단계에 약함. 단, 평가 방식(결정론 vs ε=0.05)이 달라 직접 비교에 주의 |
| H3. DR이 열화 화면 성공률을 높인다 | **이 예산에서 기각** | PPO-DR 복합 23% = PPO-clean 23%, clean 성공률은 77% → 22%로 손실 |
| H4. 학습 범위 밖에서는 DR 이점이 줄어든다 | **지지** | 흐림 3단계(σ 2.5, 학습 상한 1.8)에서 PPO-DR 0% |

**1) 깨끗한 화면 정책은 "보이는 것"이 바뀌면 무너진다.** 게임 규칙은 그대로인데 화면만 흐려지거나 가려져도 PPO-clean의 성공률이 77%에서 23%로 떨어졌습니다. 흐림·가림처럼 **표적의 모양을 지우는 열화**에 가장 약했고, 프레임 손실(3단계에서도 62%)과 조명 저하(3단계 52%)에는 비교적 강했습니다. 4프레임을 쌓아 입력하는 구조가 일부 프레임 손실을 흡수하고, 밝기 배율은 상대적인 명암 구조를 유지하기 때문으로 보입니다.

**2) DR은 "강건성"과 "성능"을 맞바꿨다.** PPO-DR은 열화 화면에서 성능을 거의 잃지 않았지만(유지율 1.03, 노이즈 3단계에서는 clean 정책보다 높은 50%), 출발점인 clean 성능 자체가 낮아 절대 성공률은 나아지지 않았습니다. 원인은 두 가지로 해석합니다.
- **DR 분포 설계**: 열화 5종이 각각 확률 0.5로 켜지므로 학습 중 완전히 깨끗한 화면은 0.5⁵ ≈ **3%** 뿐이었습니다. PPO-DR의 성공률이 노이즈가 강할수록 오히려 올라간(22% → 50%) 것도, 이 정책이 "열화된 화면"을 기본 상태로 배웠다는 신호입니다.
- **학습 예산**: 같은 200만 스텝에서 DR 정책의 학습 곡선이 clean의 약 60% 수준에 머물렀습니다(Fig 1). 다양한 화면을 동시에 배우려면 더 많은 상호작용이 필요합니다.

**3) 시드 민감성.** 같은 설정의 PPO-clean이 시드에 따라 clean 성공률 100% / 45% / 85%, PPO-DR이 50% / 0% / 15%로 크게 달랐습니다. 시드 1~2개로는 결론이 뒤집힐 수 있으므로 모든 시드 값을 공개했습니다.

**4) 알고리즘.** 같은 200만 스텝에서 PPO(환경 8개 병렬)와 DQN은 학습됐지만 QR-DQN은 꼼수 수준을 넘지 못했습니다. 분포형 Q 학습이 이 짧은 예산에서는 불리했던 것으로 보이며, 평가 방식을 바꿔도(ε=0.05) 결론은 같았습니다.

**5) 평가 기준의 허점 점검이 먼저다.** Robotank는 화면을 보지 않는 "회전 사격"만으로 인간 기준점을 넘었고, BattleZone에서도 무작위 정책이 20게임 중 2게임(10%)에서 10,000점을 넘었습니다. 성공률만 보지 말고 **화면을 보지 않는 기준선과 평균 점수를 함께 봐야** 결론이 과장되지 않습니다.

**한계**
- 학습량이 표준의 4%이므로 "수렴한 성능"이 아니라 **같은 학습 예산에서의 비교**입니다.
- 시드 2~3개로 통계적 검정력이 낮습니다. 시드별 값과 부트스트랩 신뢰구간을 함께 표기했습니다.
- 열화는 인위적으로 합성한 것이며 실제 센서 열화와 분포가 다릅니다.
- 게임 길이를 10분으로 제한했으므로 공개된 인간 기준점(30분 게임)과 직접 비교할 수 없습니다.

**현장 적용 방향 (이번 결과에서 얻은 교훈 포함)**
- **DR 분포에 깨끗한 화면 비중을 확보**하기 (예: 에피소드의 50%는 무열화) — 이번 실험의 가장 직접적인 개선점
- **커리큘럼 DR**: 깨끗한 화면으로 먼저 학습한 뒤 열화 강도를 점진적으로 늘리기, 또는 clean 사전학습 모델을 DR로 짧게 재학습(도메인 적응)
- 픽셀 기반 강화학습용 **데이터 증강**(RAD, DrQ)과의 비교
- 실제 영상의 열화 수준을 측정해 랜덤화 범위를 정하기 (Real-to-Sim)
- 학습 범위 밖 열화에 대한 적응형 DR, 실제 데이터로 짧은 재학습(도메인 적응)
- 프레임 손실에는 프레임 쌓기 확대·순환신경망 정책
- 평가 기준의 허점 점검: 화면을 보지 않는 기준선을 항상 함께 측정

---

## 7. 전체 재실행

```bash
# 설치 (Windows + NVIDIA GPU 기준)
python -m venv rl-env
rl-env\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # https://pytorch.org/get-started/locally/
pip install -r requirements.txt

python -m agents.train --algo ppo --obs dr --quick     # 동작 확인 (1분)
python -m agents.train --algo ppo --bench              # 속도 측정
python -m scripts.run_all --off-slots 4                # 학습 12회 + 평가 자동 실행 (약 5시간)
python -m scripts.eval_eps                             # 가치기반 모델 ε=0.05 추가 평가
python -m scripts.plot                                 # 그림·표 생성
python -m scripts.progress                             # (실행 중) 진행 상황 확인
```
개별 실행: `python -m agents.train --algo {dqn,qrdqn,ppo} --obs {clean,dr} --seed N`, `python -m scripts.evaluate --model results/models/<이름>.zip`

## 8. 저장소 구조

```
envs/      [환경]     degradation.py(열화 5종·DR·평가 조건), factory.py(BattleZone 생성·성공 기준)
agents/    [에이전트] train.py (DQN, QR-DQN, PPO)
scripts/   run_all.py(자동 실행), evaluate.py, eval_eps.py, random_baseline.py, plot.py, demo.py, progress.py
results/   models/(최종 모델 12개), eval/(게임별 평가 csv), eval_eps005/(가치기반 ε=0.05 평가),
           logs/(학습 기록: Monitor csv, run_info.json), figures/, results_table.md
media/     시연 GIF
docs/      연구 계획 및 과정 기록
```

## 참고문헌
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*.
- Dabney, W., et al. (2018). Distributional Reinforcement Learning with Quantile Regression. *AAAI*.
- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. *arXiv:1707.06347*.
- Machado, M. C., et al. (2018). Revisiting the Arcade Learning Environment. *JAIR*.
- Wang, Z., et al. (2016). Dueling Network Architectures for Deep Reinforcement Learning. *ICML*.
- Tobin, J., et al. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IROS*.
- Cobbe, K., et al. (2019). Quantifying Generalization in Reinforcement Learning. *ICML*.
- Laskin, M., et al. (2020). Reinforcement Learning with Augmented Data (RAD). *NeurIPS*.
- Kostrikov, I., Yarats, D., & Fergus, R. (2021). Image Augmentation Is All You Need: Regularizing Deep RL from Pixels (DrQ). *ICLR*.
- Raffin, A., et al. (2021). Stable-Baselines3. *JMLR*.
