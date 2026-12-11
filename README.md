# PRiMeFlow

[PerturBench](https://github.com/altoslabs/perturbench) 프레임워크 위에 **PRiMeFlow**(Conditional Flow Matching 기반 단일세포 섭동 반응 예측 모델)를 구현하고, PerturBench가 제공하는 baseline 모델들과 성능을 비교한 프로젝트입니다.

## 모델 개요

- **입력/조건**: 대조군(control) 세포의 유전자 발현, 섭동(perturbation) one-hot, 그리고 covariate(선택)
- **Velocity field**: 1D U-Net (`unet1d.py`, FiLM 방식으로 조건 주입, `channel_mult=(1,2,4,8)`, `num_res_blocks=2`) + sinusoidal time embedding
- **Gene embedding**: 유전자마다 학습 가능한 16차원 ID 벡터를 추가 입력 채널로 붙임 (논문 Eq. 3의 `Emb(G)`). 자세한 이유는 [Gene embedding](#gene-embedding이-필요한-이유) 참고
- **Source distribution**: 표준 가우시안 노이즈에서 출발 (`x0 ~ N(0,1)`) — control이 아닌 noise-source를 쓰는 것이 원 PRiMeFlow 논문 방식
- **학습**: Conditional Flow Matching loss (`L_cfm`, straight-line interpolant `x_t = (1-t)x0 + t*x1`), Classifier-Free Guidance를 위해 학습 중 `p_uncond=0.1` 확률로 조건을 0-vector로 드롭
- **추론**: Euler method로 100-step ODE 적분, `cfg_weight`로 guidance 강도 조절(`w = 1`이면 guidance 없음, `w > 1`이면 조건 방향으로 더 강하게 밀어줌), VRAM overflow 방지를 위해 512개 단위 chunked inference 적용

## 평가 방식

### 기존 overall 점수를 쓰지 않는 이유

이전에는 10개 지표를 정규화해 하나의 overall 점수로 합쳤는데, 세 가지 문제가 있었습니다.

1. **정규화가 지표마다 달랐음** — 일부 지표는 모델 간 차이가 거의 없는 상수처럼 작동해, 의도하지 않은 가중치가 생겼습니다.
2. **비교 대상 모델 집합에 따라 점수가 바뀜** — 모델 하나를 넣거나 빼면 다른 모델의 점수와 순위까지 바뀌었습니다.
3. **trade-off가 가려짐** — 성격이 다른 지표를 숫자 하나로 합치면 어떤 모델이 어디에 강하고 약한지가 상쇄됩니다.

### 새 평가 방식

1. PerturBench의 **10개 지표 각각에서 순위**를 매깁니다(1 = 최고, 동점은 평균 순위). 순위는 스케일·이상치에 영향을 받지 않아 모든 지표가 같은 무게를 갖습니다 → ① 해결
2. 지표를 성격별로 **4개 축**으로 묶고, 축 점수는 그 안 지표들의 **평균 순위**로 계산합니다.
3. **overall 점수는 만들지 않고** 4개 축을 나란히 보여줍니다 → ③ 해결
4. 순위는 비교 집합 안에서만 의미가 있으므로 **비교 집합을 둘로 분리**합니다 → ② 해결
   - **메인 비교 (7개 모델)**: baseline 6개(Linear_additive, Latent_additive, Decoder_only, CPA, SAMS_VAE, Biolord) + 대표 PRiMeFlow 1개(U-Net + gene emb, CFG = 1.0)
   - **Ablation (4개 모델)**: PRiMeFlow 변형끼리만 비교 — gene emb 없음(CFG = 1.0), gene emb 있음(CFG = 1.0 / 3.0 / 5.0)

순위는 차이의 크기를 버리므로, 원값도 함께 확인합니다([부록](#부록-10개-지표-원값)).

| 축 | 질문 | 지표 |
|---|---|---|
| **Accuracy** | perturbation별 예측 평균 발현이 실제와 가까운가? | RMSE ↓ · cos PCA ↑ · cos logFC ↑ · R² ↑ |
| **Specificity** | 예측이 다른 perturbation이 아니라 *자기* perturbation의 실제 값에 가장 가까운가? | RMSE rank ↓ · cos rank PCA ↓ · cos rank logFC ↓ · MMD rank PCA ↓ (0 = 완벽) |
| **DEG recall** | 실제 상위 k개 차등발현 유전자(DEG)를 복원하는가? | top-k recall ↑ |
| **Distribution** | 평균이 아니라 단일세포 분포 자체가 맞는가? | MMD PCA ↓ (PCA 공간에서 세포 분포 간 거리) |

MMD의 rank 버전은 "분포가 맞는가"가 아니라 "자기 perturbation과 가장 가까운가"를 묻기 때문에 Specificity로 분류했습니다.

## 결과

### 메인 비교: PRiMeFlow vs. baseline 6개

<img width="2546" height="716" alt="main_comparison" src="https://github.com/user-attachments/assets/ee46fbe7-d4a0-41cd-8b7d-ba902843fdb8" />

- PRiMeFlow는 **DEG recall과 Distribution에서 1위**, Accuracy는 중간(평균 순위 3.25), **Specificity는 최하위**입니다.
- 모든 축에서 이기는 모델은 없습니다. Latent_additive·Decoder_only는 Accuracy·Specificity에서 상위권이지만 Distribution에서는 6위·7위이고, Biolord는 반대로 Accuracy는 하위권인데 Distribution은 2위입니다. overall 점수 하나로 요약하면 이런 차이가 보이지 않습니다.

| | 지표 | PRiMeFlow | 비교 |
|---|---|---|---|
| 강점 | top-k recall ↑ | **0.188** | 2위 Decoder_only 0.168 (근소한 차이) |
| 강점 | MMD PCA ↓ | **0.867** | baseline 1.67 – 3.22 |
| 강점 | R² ↑ | **0.220** | 2위 Decoder_only 0.165, baseline 4개는 음수 |
| 약점 | RMSE rank ↓ | 0.0855 | 최고 Latent_additive 0.0135 |

- **Accuracy (중간)**: RMSE 0.0659 vs. Latent_additive 0.0417(최고), cos PCA 0.618 vs. 상위 3개 0.83–0.88. R²는 1위지만 RMSE·cos PCA·cos logFC가 4위라 평균 순위가 3.25입니다.
- **Specificity (최하위)**: 평균적으로는 맞지만, perturbation마다 예측이 충분히 구별되지 않습니다. 노이즈에서 출발해 one-hot 조건만으로 방향을 잡기 때문에, 조건 신호가 약하면 예측들이 비슷한 "평균적인 perturbed 상태"로 모일 수 있다는 가설을 세웠습니다(미검증). **다음 개선 목표는 Specificity**입니다.

### Ablation: gene embedding & CFG weight

<img width="2546" height="485" alt="ablation" src="https://github.com/user-attachments/assets/7a32372c-dc9c-4613-b908-415542a5c764" />

- **Gene embedding이 없으면 4개 축 모두 4위(최하위)** 로, 변형들 중 가장 큰 차이입니다.
- **CFG weight를 1 → 3 → 5로 올리면** DEG recall 순위는 3 → 2 → 1로 좋아지지만, Distribution은 1 → 2 → 3, Specificity는 1.5 → 1.8 → 2.8로 나빠집니다.
- 분포 재현과 구별력을 지키는 **CFG = 1.0을 메인 모델로 선택**했습니다.

#### Gene embedding이 필요한 이유

- **문제**: Conv1d는 모든 유전자 위치에 같은 필터를 쓰므로(weight sharing), 순수 노이즈에서 출발하면 U-Net이 지금 보고 있는 위치가 어떤 유전자인지 알 단서가 없습니다. (MLP velocity field는 Linear 층이 위치마다 다른 가중치를 가지므로 이 문제가 없습니다.)
- **증상**: 유전자별 예측 평균 발현이 서로 너무 비슷했습니다 (유전자별 평균의 표준편차: 예측 0.13 vs. 실제 0.57).
- **해결**: 유전자마다 16차원 학습 가능 벡터(일종의 이름표)를 추가 입력 채널로 붙였습니다.

| 지표 | gene emb 없음 | gene emb 있음 |
|---|---|---|
| RMSE ↓ | 0.548 | **0.066** |
| MMD PCA ↓ | 14.76 | **0.867** |
| cos PCA ↑ | 0.135 | **0.618** |

> ⚠️ 엄밀한 ablation은 아닙니다. gene embedding run은 GPU 4장 DDP(유효 batch 512), 없는 run은 GPU 1장(batch 128)으로 학습했기 때문에, 개선 전부를 gene embedding의 효과로 단정할 수 없습니다.

#### CFG weight에 따른 원값

같은 checkpoint(epoch 40)에서 guidance weight만 바꿔 평가했습니다(재학습 없음).

| 지표 | CFG = 1.0 | CFG = 3.0 | CFG = 5.0 |
|---|---|---|---|
| top-k recall ↑ | 0.188 | 0.349 | **0.358** |
| MMD PCA ↓ | **0.867** | 3.03 | 6.08 |
| RMSE rank ↓ | **0.086** | 0.315 | 0.388 |
| RMSE ↓ | **0.066** | 0.128 | 0.197 |

guidance가 perturbation 효과를 과장해 "변하는 유전자"는 뚜렷해지지만, 예측 세포 집단은 실제 분포에서 멀어집니다. diffusion 모델에서 알려진 fidelity ↑ / diversity ↓ trade-off와 같은 방향입니다. 조건이 강해지는데도 Specificity가 나빠지는 것은, guidance가 각 perturbation 고유 방향보다 모든 perturbation에 공통인 변화 방향을 더 키우기 때문일 수 있다고 보고 있습니다(미검증).

### 부록: 10개 지표 원값

<img width="2068" height="880" alt="all_metrics" src="https://github.com/user-attachments/assets/ba0f7e59-7db3-43c3-acd1-d7ab4c69df07" />

숫자는 원값, 색은 7개 모델 중 해당 지표의 순위(진할수록 좋음)입니다. rank 지표(Specificity)는 0에 가까울수록 좋고, top-k recall에서 Latent_additive와 Biolord는 같은 값(0.000435)이라 둘 다 5.5위입니다.

## 한계 및 다음 단계

- **Specificity 개선**: perturbation별 예측 평균 간 거리를 직접 확인해 예측이 서로 뭉치는지 검증
- **Gene embedding 재검증**: 동일한 GPU/batch 설정으로 gene embedding 유무를 다시 학습해 깨끗한 ablation 수행, 임베딩 차원 sweep
- **CFG 선택 방식**: 이번에는 test split 결과로 비교했으므로, validation split 기준으로 다시 선택

## 저장소 구조

```
PRiMeFlow/
├── perturbench/              # PerturBench 프레임워크 + PRiMeFlow 모델 구현
│   └── src/perturbench/
│       ├── modelcore/models/primeflow.py  # PrimeFlow (velocity field, CFM loss, ODE 추론)
│       └── configs/model/primeflow.yaml   # 하이퍼파라미터
├── load_data.py, load_data_2.py   # Hugging Face 데이터셋 로드/전처리 실험
├── inspect_batch.py               # 배치 단위 데이터 확인용 스크립트
├── utils.py                       # 데이터로더 확인 등 유틸 함수
├── metric_each_model_graph.py     # 모델별 평가 지표 시각화
├── figures/                       # main_comparison.png, ablation.png, all_metrics.png
└── logs/                          # 학습 로그 및 체크포인트
```

## 설치

```bash
conda create -n primeflow python=3.11
conda activate primeflow
cd perturbench
pip install -e .
```

데이터셋 다운로드 및 기본 사용법은 `perturbench/README.md`를 참고하세요.

## 참고

베이스 프레임워크인 PerturBench를 사용한다면 아래 논문을 인용해주세요.

```bibtex
@inproceedings{wu2025perturbench,
  title={PerturBench: Benchmarking Machine Learning Models for Cellular Perturbation Analysis},
  author={Yan Wu and Esther Wershof and Sebastian M Schmon and Marcel Nassar and Błażej Osiński and Ridvan Eksi and Zichao Yan and Rory Stark and Kun Zhang and Thore Graepel},
  booktitle={NeurIPS Datasets and Benchmarks Track},
  year={2025},
  url={https://openreview.net/forum?id=PPPDuyiZaG},
}
```
