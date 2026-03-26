# DCASE 2026 Challenge 전체 Task 분석 보고서

작성일: 2026-03-26
작성 목적: DCASE 2026 Challenge 참여 준비를 위한 7개 Task 종합 분석

---

## 목차

1. DCASE 2026 개요 및 일정
2. Task 1 — Heterogeneous Audio Classification
3. Task 2 — Noise-aware Unsupervised Anomalous Sound Detection
4. Task 3 — Semantic Acoustic Imaging for SELD
5. Task 4 — Spatial Semantic Segmentation of Sound Scenes
6. Task 5 — Audio-Dependent Question Answering
7. Task 6 — Audio Moment Retrieval from Long Audio
8. Task 7 — Domain-Agnostic Incremental Learning for Audio Classification
9. 공통 Pretrained Audio Model 카탈로그
10. Task별 적합도 분석 및 최종 권고

---

## 1. DCASE 2026 개요 및 일정

### 1.1 챌린지 일정

| 날짜 | 이벤트 |
|---|---|
| 2026.02.01 | Task description 공개 (완료) |
| 2026.04.01 | 챌린지 런칭 — 데이터셋, 베이스라인 시스템 공개 |
| 2026.06.01 | 평가 데이터셋 공개 |
| 2026.06.15 | 제출 마감 (23:59 AoE) |
| 2026.06.30 | 결과 발표 |

### 1.2 워크숍 일정

| 날짜 | 이벤트 |
|---|---|
| 2026.07.04 | 워크숍 초록 제출 마감 |
| 2026.07.11 | 워크숍 최종 논문 제출 마감 |
| 2026.09.05 | 수락 통보 |
| 2026.09.21 | Camera-ready 제출 / 조기 등록 마감 |
| 2026.10.10 | 등록 마감 |
| 2026.10.28-29 | DCASE 2026 Workshop (미국 보스턴, Kendall/MIT 지역) |

워크숍은 Bose Corporation, MIT, Tufts University가 공동 주최하며, BioDCASE Workshop(바이오어쿠스틱스)과 SANE Workshop(10월 30일, MIT)이 병행 개최된다.

---

## 2. Task 1 — Heterogeneous Audio Classification

### 2.1 과제 정의

Broad Sound Taxonomy(BST) 기반의 이종 오디오 분류. 다양한 녹음 조건, 길이, 콘텐츠를 가진 실세계 오디오를 5개 상위 카테고리와 23개 하위 카테고리로 분류한다. 주최: Universitat Pompeu Fabra(바르셀로나).

### 2.2 Taxonomy 구조

BST는 2-level 계층 구조를 가진다.

| 상위 카테고리 (5개) | 하위 카테고리 (23개) |
|---|---|
| Music | Electronic music, Acoustic music, Sampled music, Musical ensemble, Singing/vocals |
| Instrument samples | Percussion, Pitched/melodic, Synthesized |
| Speech | Narration/monologue, Conversation/dialogue, Non-speech vocalizations |
| Sound Effects | Foley, Human actions, Mechanisms/tools, Alarms/alerts, Animal sounds, Natural sounds/explosions, Transportation, Electronic/digital, Impacts/collisions |
| Soundscapes | Indoor, Outdoor-urban, Outdoor-nature |

### 2.3 데이터셋

**BSD10k-v1.1 (curated set)**
- 규모: 10,309 clips, 총 32.5시간
- 어노테이션: 전문가 수동 레이블링, 단일 레이블
- 포맷: 44.1 kHz, 16-bit, mono WAV, 최대 30초
- 클래스 분포: 불균형 (일부 클래스 1,000+건, 일부 ~100건)
- GitHub: https://github.com/allholy/BSD10k

**BSDNoisy50k (noisy set)**
- 규모: 약 50,000 clips
- 어노테이션: Freesound 유저 태그 기반, 레이블 노이즈 존재
- 활용: 준지도 학습, 노이즈 레이블 학습 등에 적합

두 데이터셋 모두 Freesound에서 수집되었으며, Creative Commons 라이선스를 따른다.

### 2.4 평가 방식

계층적 평가 메트릭(Hierarchical measures)을 사용한다. 같은 상위 카테고리 내에서의 혼동(예: Electronic music ↔ Acoustic music)은 다른 상위 카테고리 간 혼동(예: Music ↔ Speech)보다 페널티가 작다. 구체적 메트릭은 4월 1일 베이스라인과 함께 공개 예정이며, Hierarchical F-measure 또는 Label Ranking Average Precision 계열이 유력하다.

### 2.5 주요 기술적 도전

첫째, intra-class variability가 매우 높다. 같은 "Natural sounds/explosions" 클래스 안에 물소리, 바위 소리, 번개, 폭죽이 모두 포함된다. 둘째, 원논문에 따르면 misclassification의 40.6%가 클래스 간 모호성에서 발생한다. 2nd-level 클래스 간 모호(14.6%)와 다른 top-level에 걸친 모호(26%)가 주요 원인이다. 셋째, 오디오 길이가 U-shape 분포를 따라 매우 짧거나 매우 긴 클립이 많다. 넷째, BSDNoisy50k의 레이블 노이즈를 어떻게 활용할지가 성능 차이를 만든다. 다섯째, 텍스트 메타데이터(Freesound tag, title) 활용이 공식적으로 장려된다.

### 2.6 Baseline 선행 연구

Anastasopoulou et al. (DCASE 2024 Workshop) "Heterogeneous Sound Classification with the Broad Sound Taxonomy and Dataset"에서 다음이 확인되었다. KNN 기반 분류에서 pretrained embedding이 강력한 성능을 보였고, acoustic+semantic 정보를 모두 포함하는 embedding(예: CLAP)이 acoustic-only feature보다 우수했으며, 계층 정보를 학습에 반영하면 성능이 향상되었다.

### 2.7 추천 모델

(세부 사양은 9장 "공통 Pretrained Audio Model 카탈로그" 참조)

**성능 최우선 조합**: BEATs(iter3+_AS2M) + EAT(Base) embedding concatenation → MLP classifier fine-tune. 두 모델 모두 AudioSet-2M에서 mAP 49.5~50.6%를 달성하며, embedding의 성격이 다르므로(BEATs: iterative tokenizer 기반 SSL, EAT: data2vec 스타일 bootstrap) 상호 보완적이다.

**실용적 빠른 구현**: CED-Base(mispeech/ced-base)를 HuggingFace에서 로드하여 penultimate layer embedding 추출 후 linear probe 또는 2-layer MLP fine-tune. 3줄 코드로 즉시 시작 가능하다.

**멀티모달 차별화**: LAION-CLAP(larger_clap_general)으로 BST 23개 클래스명을 text prompt로 zero-shot classification baseline을 구축하고, Freesound tag/title을 text encoder에 넣어 audio-text joint embedding을 분류 보조 feature로 활용한다.

### 2.8 전략 요약

```
단계 1: BSD10k 다운로드 및 전처리 (지금 즉시)
단계 2: BEATs + EAT embedding 추출 (4월 1일 직후)
단계 3: MLP classifier fine-tune + SpecAugment/MixUp
단계 4: CLAP text embedding을 보조 feature로 concat
단계 5: BSDNoisy50k 활용 — label smoothing, co-teaching
단계 6: Hierarchical loss 적용
단계 7: Ensemble (BEATs + EAT + PaSST)
단계 8: 평가셋에서 최종 결과 확인 및 제출 (6월 15일)
```

---

## 3. Task 2 — Noise-aware Unsupervised Anomalous Sound Detection for Machine Condition Monitoring

### 3.1 과제 정의

정상 기계 소리만으로 학습하여 기계 이상음을 탐지하되, 2026년에는 "Noise-aware" 요소가 추가된다. 환경 노이즈가 섞인 정상 데이터와 원거리 녹음 데이터가 함께 제공되며, 이를 활용하여 환경 노이즈 및 도메인 시프트에 강건한 이상음 탐지 시스템을 개발한다. 주최: Hitachi, NTT, Kyoto University, Tokyo Metropolitan University.

### 3.2 Task 계보 (DCASE 2020-2026)

이 Task는 DCASE에서 가장 긴 역사를 가진 연속 과제이다.

- 2020: Unsupervised ASD 최초 도입. 정상 소리만으로 학습.
- 2021: Domain shift 문제 추가. Source/target domain 구분 제공.
- 2022: Domain generalization. Source/target 구분 미제공.
- 2023-2024: First-shot problem. 새로운 기계 타입에 hyperparameter tuning 없이 적용.
- 2025: First-shot + supplementary data(clean recording, noise sample) 제공.
- 2026: Noise-aware. 노이즈가 섞인 데이터 + 원거리 녹음을 적극 활용.

### 3.3 데이터셋 특성 (이전 년도 기반 추정)

- 형식: Single-channel, 10~12초, 16 kHz WAV
- Development set: 7+ 기계 타입, 각 타입별 정상 소리 + 속성 정보
- Evaluation set: 완전히 다른 기계 타입 (first-shot)
- 학습 데이터: 정상 소리만 제공. 2026년에는 노이즈 섞인 정상 데이터와 원거리 녹음 추가 제공.
- 테스트 데이터: 정상/이상음 혼합, domain 정보 미제공
- 핵심 데이터셋: MIMII DG, ToyADMOS2

### 3.4 평가 메트릭

hmean(AUC_source, AUC_target): source domain과 target domain 각각의 AUC를 계산한 후 조화평균을 구한다. partial AUC(pAUC)도 보조 메트릭으로 사용되며, 낮은 false positive rate 구간에서의 성능을 측정한다.

### 3.5 주요 기술적 도전

첫째, unsupervised 설정으로 이상음 샘플이 전혀 없다. 둘째, domain generalization이 필요한데, 테스트 시 source/target domain 정보가 제공되지 않는다. 셋째, first-shot 설정으로 evaluation set의 기계 타입이 development set과 완전히 다르므로, 기계 타입별 hyperparameter tuning이 불가능하다. 넷째, 2026년 신규 요소인 noise-aware 처리가 필요하다. 환경 노이즈가 섞인 데이터에서 기계 고유의 소리를 분리하여 정상/이상을 판별해야 한다.

### 3.6 추천 모델 및 접근법

**Feature Extractor**

BEATs 또는 EAT를 frozen encoder로 사용하여 embedding을 추출한 후, anomaly score를 계산하는 방식이 DCASE 2025에서 최상위권을 차지했다. OpenBEATs(BEATs를 다양한 도메인으로 확장 학습한 버전, https://shikhar-s.github.io/OpenBEATs/)도 범용성 측면에서 고려할 만하다. PANNs(CNN14)는 DCASE ASD 베이스라인에서 가장 오래 사용된 안정적인 선택지이다.

**Anomaly Detection 방법론**

Sub-cluster AdaCos(Wilkinghoff, DCASE 2022-2023 연속 1위)가 가장 검증된 시스템이다. 정상 소리의 sub-cluster를 angular margin loss로 학습하고, outlier에 노출시켜 탐지 성능을 높인다. GitHub: https://github.com/wilkinghoff/dcase2022 (2022), https://github.com/wilkinghoff/DCASE2023_task2 (2023).

kNN 기반 anomaly scoring(pretrained embedding 공간에서 k-nearest neighbor 거리 계산), Mahalanobis distance, GMM(Gaussian Mixture Model) fitting 등도 효과적이다.

DCASE 2024 baseline: https://github.com/nttcslab/dcase2024_task2_baseline

**2026 Noise-aware 전략**

원거리 녹음 데이터를 noise profile 추정에 활용하고, denoising autoencoder 또는 noise-conditioned embedding으로 환경 노이즈를 분리한 후 anomaly scoring을 수행하는 접근을 고려한다. 수중 음향 신호 개선(Wenz-DDPM) 경험이 있다면 noise-aware feature extraction에 해당 기법을 변형 적용할 수 있다.

### 3.7 전략 요약

```
단계 1: BEATs/EAT embedding 추출 (frozen encoder)
단계 2: 원거리 녹음 데이터로 noise profile 추정
단계 3: Noise-aware embedding 생성 (denoising 후 feature 추출 또는 noise-conditioned feature)
단계 4: Sub-cluster AdaCos 또는 kNN anomaly scoring
단계 5: Machine type agnostic hyperparameters 설정 (first-shot 대응)
단계 6: Source/target domain agnostic scoring (domain generalization 대응)
```

---

## 4. Task 3 — Semantic Acoustic Imaging for Sound Event Localization and Detection from Spatial Audio and Audiovisual Scenes

### 4.1 과제 정의

기존 SELD(Sound Event Localization and Detection)의 패러다임을 전환하는 과제이다. 전통적인 sparse Direction-of-Arrival(DOA) vector 추정에서 벗어나, 고해상도 dense energy map을 생성하는 Acoustic Imaging SELD를 목표로 한다. 32채널 STARSS 데이터셋으로 학습하고, 4채널 First-Order Ambisonics(FOA) 입력에서 acoustic super-resolution을 수행한다. 주최: Queen Mary University of London, Tampere University, Sony.

### 4.2 기존 SELD와의 차별점

| 항목 | 기존 SELD | 2026 Acoustic Imaging SELD |
|---|---|---|
| 출력 형식 | Sparse DOA vector | Dense energy map |
| 소스 모델링 | Point-source 가정 | 물리적 extent, 에너지, diffuseness 포함 |
| 평가 방식 | 좌표 기반 (DOAE, SELDE 등) | Dynamic polygon mask 기반 |
| 학문적 연결 | 오디오 신호처리 중심 | Audio + Computer Vision 융합 |

### 4.3 데이터셋

STARSS dataset을 사용하며, 학습 시에는 32채널 full-resolution 데이터를, 추론 시에는 4채널 FOA 데이터를 입력으로 받는다. 4채널에서 32채널 해상도에 해당하는 semantic energy map을 복원하는 acoustic super-resolution이 핵심 과제이다.

### 4.4 주요 기술적 도전

첫째, 4채널 → 고해상도 energy map으로의 super-resolution. 둘째, pixel/voxel 단위의 dense prediction으로 computer vision의 semantic segmentation과 유사한 접근이 필요하다. 셋째, 이벤트 클래스, 공간 위치, 순간 에너지를 모두 동시에 인코딩하는 dynamic polygon mask를 출력해야 한다.

### 4.5 추천 모델 및 접근법

**Audio Backbone**: DCASE SELD 시리즈 baseline인 SELDnet, EINV2(Event-Independent Network V2)를 기반으로 한다. GitHub: https://github.com/sharathadavanne/seld-dcase2024. Log-mel spectrogram + intensity vector(FOA에서 추출)를 입력으로 사용하며, BEATs/EAT 등으로 semantic feature를 보강한다.

**Dense Prediction Decoder**: Computer vision에서 차용하여, U-Net 또는 SegFormer(https://github.com/NVlabs/SegFormer) 스타일의 encoder-decoder 아키텍처로 dense energy map을 생성한다. Mask2Former(https://github.com/facebookresearch/Mask2Former)도 polygon mask 출력에 적합하다.

**전통적 SELD 접근**: CRNN + Conformer 기반의 Multi-ACCDOA(Activity-Coupled Cartesian DOA) 출력을 dense map으로 확장하는 방법도 있다.

### 4.6 전략 요약

```
단계 1: 4ch FOA input에서 Log-mel spectrogram + Intensity vector 추출
단계 2: BEATs/EAT로 semantic feature 추출
단계 3: U-Net 또는 SegFormer decoder로 dense energy map 생성
단계 4: 32ch STARSS 데이터를 GT dense map으로 변환하여 supervised 학습
단계 5: Multi-task learning: event class + energy + spatial location 동시 최적화
```

---

## 5. Task 4 — Spatial Semantic Segmentation of Sound Scenes (S5)

### 5.1 과제 정의

다채널 입력 신호에서 sound event를 검출하고 분리하여 6DoF(6 Degrees of Freedom) 정보를 포함한 dry sound object signal과 metadata를 출력한다. DCASE 2025 Task 4의 후속 과제로, immersive communication의 기반 기술 개발을 목표로 한다. 주최: NTT, Tampere University, Universite de Lorraine, Tokyo Metropolitan University.

### 5.2 2026년 신규 도전 요소

DCASE 2025 Task 4 대비 두 가지 새로운 도전이 추가되었다. 첫째, 같은 클래스 내에서 겹치는 소스를 처리해야 한다. 예를 들어, 두 대의 자동차가 서로 다른 위치에서 동시에 소리를 낼 때, 같은 클래스이지만 다른 인스턴스로 구분해야 한다. 둘째, 분리 대상이 부재한 상황을 올바르게 판별해야 한다. 타겟 소스가 실제로 없는 경우에 false positive를 방지하는 것이 과제이다.

### 5.3 출력 형식

각 sound object에 대해 dry signal(분리된 개별 소리 파형)과 metadata(sound event class, direction, spatial information)를 출력한다.

### 5.4 추천 모델 및 접근법

**Source Separation Backbone**: SepFormer(SpeechBrain 내장, https://github.com/speechbrain/speechbrain), Conv-TasNet(https://github.com/naplab/Conv-TasNet), BandSplit-RNN(https://github.com/amanteur/BandSplitRNN-Pytorch), TF-GridNet(ESPnet 내장, https://github.com/espnet/espnet).

**SELD Component**: EINV2(https://github.com/sharathadavanne/seld-dcase2024), Multi-ACCDOA representation.

**Spatial Audio Processing**: Multi-channel beamforming + neural network 결합. FaSNet(https://github.com/yluo42/TAC).

Same-class overlap 처리에는 Permutation Invariant Training(PIT)이 핵심이며, absence detection에는 confidence threshold 기반 null source class 도입이 필요하다.

### 5.5 전략 요약

```
단계 1: Multi-channel input에서 beamforming + spatial feature 추출
단계 2: Separation backbone(SepFormer/TF-GridNet)으로 source 분리
단계 3: 분리된 각 source에 대해 event classification + DOA estimation
단계 4: Same-class overlap 대응 — PIT(Permutation Invariant Training)
단계 5: Absence detection — confidence threshold + null source class
```

---

## 6. Task 5 — Audio-Dependent Question Answering (ADQA)

### 6.1 과제 정의

오디오를 실제로 들어야만 정답을 맞출 수 있도록 설계된 객관식 question answering 과제이다. 기존 Large Audio-Language Model(LALM) 벤치마크에서 오디오를 무음으로 대체해도 높은 정확도를 달성하는 문제를 해결하기 위해 설계되었다. 주최: The Chinese University of Hong Kong, Antgroup, University of Rochester, University of Surrey, Shanghai Jiao Tong University, King's College London.

### 6.2 데이터셋

**AudioMCQ (학습 세트)**: 571,118개 샘플, Sound(39.1%), Music(8.1%), Speech(47.0%), Temporal(5.8%) 4개 도메인 커버. Dual Chain-of-Thought annotation(structured + unstructured reasoning path) 포함. Audio-Contribution Filtering 적용: Weak(54.8%, 텍스트만으로 어느 정도 추론 가능) / Strong(45.2%, 오디오 없이는 불가능). GitHub: https://github.com/inclusionAI/AudioMCQ. HuggingFace: inclusionAI/AudioMCQ.

**ADQA-Bench (평가 세트)**: 기존 벤치마크에서 수집된 샘플에 multi-stage audio-dependency filtering과 data leakage 방지, 최종 인간 검증을 거쳐 구성. 세부 규모는 4월 1일 공개 예정.

### 6.3 평가 메트릭

Top-1 accuracy(audio-dependent 문제에 대해). Answer shuffling robustness(선택지 순서 변경에 대한 강건성)도 평가에 반영될 수 있다.

### 6.4 주요 기술적 도전

첫째, audio-dependent reasoning이 핵심이다. 텍스트 shortcut에 의존하지 않고 오디오를 실제로 이해해야 한다. 둘째, Sound, Music, Speech, Temporal 4개 도메인을 모두 커버해야 한다. 셋째, DCASE 2025 1위 시스템(AudioMCQ, ICLR 2026)이 이미 Weak-to-Strong/Mixed-to-Strong 학습 전략을 제시했으므로, 이를 넘어서는 접근이 필요하다.

### 6.5 추천 모델

**Large Audio-Language Models (LALMs)**

Qwen2-Audio(8.2B params, Whisper-large-v3 encoder + Qwen-7B LLM, https://github.com/QwenLM/Qwen2-Audio, HuggingFace: Qwen/Qwen2-Audio-7B-Instruct). DCASE 2025 AQA baseline 모델 중 하나였다.

Qwen2.5-Omni(최신 버전). AudioMCQ 논문에서 MMAU-test-mini 78.2%, MMSU 71.7% 달성에 사용되었다. https://github.com/QwenLM/Qwen2.5-Omni.

SALMONN(ByteDance, Whisper + BEATs 이중 인코더 + Vicuna LLM, https://github.com/bytedance/SALMONN). 다중 오디오 인코더 결합으로 다양한 오디오 이해에 강점.

AudioFlamingo 2(NVIDIA, DCASE 2025 AQA baseline, https://github.com/NVIDIA/audio-flamingo).

**학습 전략 (DCASE 2025 1위)**

Audio-Contribution Filtering 기반 2-stage post-training이 핵심이다. Stage 1에서 SFT(Supervised Fine-Tuning)를 weak audio-contribution 데이터로 수행하고, Stage 2에서 GRPO(Group Relative Policy Optimization, RL 기반)를 strong audio-contribution 데이터로 수행한다. 이것이 Weak-to-Strong 전략이며, Mixed-to-Strong 변형도 있다.

### 6.6 전략 요약

```
단계 1: Qwen2-Audio 또는 Qwen2.5-Omni를 base LALM으로 선택
단계 2: AudioMCQ 571k 데이터셋으로 SFT
단계 3: Audio-Contribution Filtering → Strong subset으로 GRPO 학습
단계 4: ADQA-Bench에 맞는 prompt engineering 최적화
단계 5: Answer shuffling augmentation으로 robustness 확보
```

---

## 7. Task 6 — Audio Moment Retrieval from Long Audio

### 7.1 과제 정의

긴 오디오 녹음에서 텍스트 쿼리와 일치하는 특정 시간 구간(moment)을 찾아내는 temporal grounding/localization 과제이다. 기존 language-based audio retrieval이 전체 오디오 클립을 매칭하는 데 초점을 맞추었다면, 이 Task는 긴 오디오 내부에서 정확히 어느 구간이 쿼리에 대응하는지를 localize해야 한다. DCASE에 처음 등장하는 완전히 새로운 유형의 과제이다. 주최: LY Corporation, Kyoto University, Sony Interactive Entertainment, JKU Linz, Tampere University.

### 7.2 기존 Audio Retrieval과의 차이

| 항목 | 기존 Audio Retrieval | Audio Moment Retrieval |
|---|---|---|
| 대상 | 전체 오디오 클립 (5~30초) | 긴 오디오 내 특정 구간 (수분~수십분) |
| 출력 | Clip-level ranking/similarity | Temporal boundary (시작 시간, 종료 시간) |
| 핵심 능력 | Audio-text matching | Temporal grounding + long-form processing |

### 7.3 평가 메트릭 (예상)

R@1,IoU=0.5 / R@1,IoU=0.7(상위 1 결과의 IoU threshold별 recall), mIoU(예측 구간과 GT 구간의 평균 IoU)가 유력하다. Video moment retrieval에서 표준적으로 사용되는 메트릭을 차용할 가능성이 높다.

### 7.4 주요 기술적 도전

첫째, 수분에서 수십분에 달하는 긴 오디오를 효율적으로 처리해야 한다. 대부분의 pretrained audio model은 10~30초 클립을 기준으로 학습되었으므로, sliding window 또는 hierarchical processing이 필요하다. 둘째, 긴 시퀀스에서 쿼리에 해당하는 구간만 정확히 찾아내는 temporal context modeling이 핵심이다. 셋째, DCASE에 처음 등장하는 Task이므로 기존 참조 시스템이 없고, video moment retrieval에서 기법을 차용해야 한다.

### 7.5 추천 모델 및 접근법

**Audio Encoder**: CLAP(LAION, https://github.com/LAION-AI/CLAP / Microsoft, https://github.com/microsoft/CLAP)으로 text-audio joint embedding 계산. BEATs/EAT/CED로 frame-level audio feature 추출. Whisper encoder로 긴 오디오의 frame-level representation 추출(30초 windowing).

**Temporal Grounding Architecture (Video 분야에서 차용)**

Moment-DETR(https://github.com/jayleicn/moment_detr): Video moment retrieval의 대표 모델. Transformer decoder로 moment(시작-끝)을 직접 예측한다.

QD-DETR(https://github.com/wjun0830/QD-DETR): Query-Dependent DETR. 쿼리에 따라 video feature를 재가중하여 highlight detection 수행.

UniVTG(https://github.com/showlab/UniVTG): Moment retrieval + highlight detection을 통합한 프레임워크.

CG-DETR(https://github.com/wjun0830/CGDETR): Correlation-Guided DETR. Video-text correlation을 활용한 temporal grounding.

핵심은 이들 모델의 video feature를 audio feature(CLAP/BEATs embedding)로 교체하는 것이다.

**Text Encoder**: CLAP의 text encoder 또는 Sentence-BERT/RoBERTa를 활용.

### 7.6 전략 요약

```
단계 1: 긴 오디오를 sliding window로 segment 분할
단계 2: 각 segment에서 CLAP/BEATs frame-level feature 추출
단계 3: Text query를 CLAP text encoder 또는 Sentence-BERT로 인코딩
단계 4: Moment-DETR 또는 QD-DETR 아키텍처의 video feature를 audio feature로 교체
단계 5: Audio-text cross-attention으로 query-relevant 구간 localize
단계 6: NMS(Non-Maximum Suppression)로 최종 moment 선택
```

---

## 8. Task 7 — Domain-Agnostic Incremental Learning for Audio Classification

### 8.1 과제 정의

여러 도메인의 오디오 데이터를 순차적으로 학습하면서, 이전 도메인의 지식을 잃지 않는 범용 Domain-Incremental Learning(DIL) 시스템을 개발한다. 각 학습 단계에서는 현재 도메인 데이터만 사용 가능하며, 이전 도메인 데이터에는 접근할 수 없다. 주최: Tampere University.

### 8.2 Continual Learning 시나리오 분류

| 시나리오 | 설명 | Task 7 해당 여부 |
|---|---|---|
| Class-Incremental (CIL) | 새로운 클래스가 추가됨 | 해당 없음 |
| Domain-Incremental (DIL) | 같은 클래스, 다른 도메인에서 데이터 제공 | 해당 |
| Task-Incremental (TIL) | 추론 시 Task ID가 주어짐 | 해당 없음 (domain-agnostic) |

핵심 제약은 세 가지이다. 이전 도메인 데이터 접근 불가, 추론 시 도메인 ID 미제공(domain-agnostic), 특정 도메인에 한정되지 않는 범용 시스템 요구.

### 8.3 예상 데이터셋 구성

여러 도메인(예: ESC-50, UrbanSound8K, DCASE ASC, 기타 도메인)의 sound event classification 데이터가 순차적으로 제공되며, 각 단계에서 이전 데이터 없이 학습해야 한다. 구체적 데이터셋은 4월 1일 공개 예정.

### 8.4 평가 메트릭 (예상)

Average Accuracy(AA): 모든 도메인에 대한 최종 평균 정확도. Forgetting(F): 이전 도메인 성능 하락 정도. AA가 높고 F가 낮을수록 좋은 시스템이다.

### 8.5 주요 기술적 도전

첫째, catastrophic forgetting 방지가 가장 핵심이다. 새 도메인 학습 시 이전에 학습한 지식이 크게 훼손되지 않아야 한다. 둘째, domain-agnostic inference가 필요하다. 추론 시 어떤 도메인의 입력인지 알 수 없으므로, 모든 도메인에서 일관되게 동작해야 한다. 셋째, replay가 제한되거나 불가능하다.

### 8.6 추천 모델 및 접근법

**Tier 1: Frozen Pretrained Encoder + Incremental Head**

가장 안전하고 효과적인 접근이다. BEATs, EAT, CED, PaSST 등 강력한 pretrained encoder를 완전히 freeze하고, 분류 head만 incremental하게 학습한다. Task 7 organizer인 Mulimani et al.의 연구(https://arxiv.org/abs/2508.20732)에서 이 접근이 가장 효과적임이 확인되었다. Frozen model의 feature는 domain shift에 강건하므로 forgetting이 거의 발생하지 않는다.

RanPAC(NeurIPS 2023, https://github.com/RanPAC/RanPAC)는 pretrained model output에 random projection을 적용하여 feature 차원을 확장하고, class prototype을 Nearest Class Mean 방식으로 관리한다. Task 7 organizer가 이 방법을 audio에 직접 적용한 연구를 발표한 바 있다.

**Tier 2: Continual Learning 전용 방법론**

EWC(Elastic Weight Consolidation): Fisher information matrix로 중요 파라미터를 보호. LwF(Learning without Forgetting): 이전 모델의 출력을 soft target으로 knowledge distillation. GDumb/Experience Replay: 소량의 메모리 버퍼에 이전 데이터 저장(허용 시). L2P(Learning to Prompt, https://github.com/google-research/l2p), CODA-Prompt(https://github.com/GT-RIPL/CODA-Prompt): pretrained model에 task-specific learnable prompt를 추가하는 prompt-based continual learning.

통합 CL 프레임워크로는 Mammoth(https://github.com/aimagelab/mammoth, EWC/LwF/GEM/A-GEM/GDumb/Replay 등 다수 방법론 통합)와 Avalanche(https://github.com/ContinualAI/avalanche, PyTorch 기반 CL 프레임워크)가 있다.

**Tier 3: Generative Replay (Diffusion 기반)**

이전 도메인 데이터를 생성 모델로 replay하는 전략이다. 각 도메인 학습 후 해당 도메인의 mel spectrogram을 DDPM으로 학습하고, 다음 도메인 학습 시 이전 도메인 데이터를 DDPM으로 생성하여 실제 데이터(현재 도메인)와 혼합 학습한다.

이 접근은 diffusion model/flow matching 전문성을 직접 활용할 수 있으며, Wang et al. (WASPAA 2019) "Continual learning of new sound classes using generative replay"가 선행 연구이지만 diffusion model을 적용한 오디오 continual learning 연구는 아직 드물어 novelty가 높다.

### 8.7 전략 옵션

**Strategy A (안전 우선, forgetting 최소화)**
```
1. BEATs/EAT를 frozen feature extractor로 사용
2. RanPAC 방식: random projection으로 feature 차원 확장
3. 각 도메인의 class prototype을 Nearest Class Mean으로 관리
4. 추론 시 가장 가까운 prototype에 매칭
```

**Strategy B (생성 모델 전문성 활용, 논문 contribution 강력)**
```
1. BEATs/EAT frozen encoder + 경량 classifier
2. 각 도메인 학습 후 해당 도메인의 mel spectrogram을 DDPM으로 학습
3. 다음 도메인 학습 시 이전 도메인 데이터를 DDPM으로 생성 (generative replay)
4. Real data(현재 도메인) + Generated data(이전 도메인) 혼합 학습
```

**Strategy C (Prompt-based CL)**
```
1. BEATs/EAT를 frozen backbone으로
2. Domain-specific prompt를 learnable parameter로 추가 (L2P/CODA-Prompt)
3. 각 도메인에서 새 prompt만 학습, backbone은 freeze
4. 추론 시 input에 가장 적합한 prompt를 자동 선택
```

---

## 9. 공통 Pretrained Audio Model 카탈로그

아래는 여러 Task에 걸쳐 공통적으로 활용 가능한 pretrained audio model의 종합 목록이다.

### 9.1 성능 최상위 Tier (AudioSet-2M mAP 49% 이상)

**BEATs (Microsoft, ICML 2023)**
- 타입: Self-supervised, iterative acoustic tokenizer + masked prediction
- AudioSet-2M mAP: 50.6% (fine-tuned, audio-only SOTA)
- ESC-50: 98.1%
- 파라미터: 약 90M (Base)
- 입력: 16 kHz, fbank feature
- GitHub: https://github.com/microsoft/unilm/tree/master/beats
- 체크포인트: BEATs_iter3+ (SSL), BEATs_iter3+_AS2M (fine-tuned)
- 사용법:
```python
from BEATs import BEATs, BEATsConfig
checkpoint = torch.load('BEATs_iter3_plus_AS2M.pt')
cfg = BEATsConfig(checkpoint['cfg'])
model = BEATs(cfg)
model.load_state_dict(checkpoint['model'])
model.eval()
representation = model.extract_features(audio_16khz, padding_mask)[0]
```
- 활용 Task: 1, 2, 3, 5, 6, 7 (범용 feature extractor)

**EAT (Efficient Audio Transformer, IJCAI 2024)**
- 타입: Self-supervised, data2vec 2.0 스타일 bootstrap + Utterance-Frame Objective(UFO) loss
- AudioSet-2M mAP: 49.5% (Base)
- ESC-50: 96.6%
- 파라미터: 약 90M (Base), 약 300M (Large)
- 입력: 16 kHz, 128-dim mel spectrogram
- Pre-training 속도: BEATs 대비 약 15배 빠름
- GitHub: https://github.com/cwx-worst-one/EAT
- HuggingFace: cwx-worst-one/eat-base
- 활용 Task: 1, 2, 6, 7

**CED (Consistent Ensemble Distillation, ICASSP 2024)**
- 타입: Knowledge distillation (teacher ensemble → student)
- AudioSet-2M mAP: 49.0% (Base, 87M)
- 파라미터: Tiny(5M), Mini(10M), Small(22M), Base(87M)
- 입력: 16 kHz, 64-dim mel spectrogram
- GitHub: https://github.com/RicherMans/CED
- HuggingFace: mispeech/ced-tiny, mispeech/ced-mini, mispeech/ced-small, mispeech/ced-base
- 사용법:
```python
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
model = AutoModelForAudioClassification.from_pretrained("mispeech/ced-base", trust_remote_code=True)
extractor = AutoFeatureExtractor.from_pretrained("mispeech/ced-base", trust_remote_code=True)
inputs = extractor(audio, sampling_rate=16000, return_tensors="pt")
logits = model(**inputs).logits
```
- 활용 Task: 1, 2, 6, 7 (특히 경량 모델이 필요한 경우)

### 9.2 고성능 Tier (AudioSet-2M mAP 45~49%)

**PaSST (Patchout Audio Spectrogram Transformer, Interspeech 2022)**
- AudioSet-2M mAP: 48.6% (ensemble), 47.1% (single)
- 파라미터: 약 87M
- 입력: 32 kHz
- GitHub: https://github.com/kkoutini/PaSST
- DCASE 챌린지에서 가장 많이 사용되는 backbone 중 하나

**ATST-Frame (Audio Teacher-Student Transformer)**
- AudioSet-2M mAP: 약 47% (fine-tuned)
- Frame-level representation에서 BEATs보다 우수한 temporal resolution
- GitHub: https://github.com/fschmid56/PretrainedSED

**HTS-AT (Hierarchical Token-Semantic Audio Transformer, ICASSP 2022)**
- AudioSet-2M mAP: 약 47.1%
- 파라미터: 약 30M (매우 경량)
- CLAP의 audio encoder로 사용됨
- GitHub: https://github.com/RetroCirce/HTS-Audio-Transformer

**AST (Audio Spectrogram Transformer, Interspeech 2021)**
- AudioSet-2M mAP: 45.9% (single), 48.5% (ensemble)
- HuggingFace Transformers 공식 지원 (가장 사용하기 쉬움)
- GitHub: https://github.com/YuanGongND/ast
- HuggingFace: MIT/ast-finetuned-audioset-10-10-0.4593

### 9.3 멀티모달 / Audio-Language Tier

**LAION-CLAP (Contrastive Language-Audio Pretraining)**
- Zero-shot ESC-50: 90.14%
- Audio encoder: HTS-AT, Text encoder: RoBERTa
- GitHub: https://github.com/LAION-AI/CLAP
- HuggingFace: laion/clap-htsat-fused, laion/larger_clap_general, laion/larger_clap_music
- 활용 Task: 1(멀티모달), 6(text-audio alignment)

**M2D-CLAP (NTT, IEEE Access 2025)**
- Masked Modeling Duo + CLAP
- GitHub: https://github.com/nttcslab/m2d
- 평가 프레임워크: https://github.com/nttcslab/eval-audio-repr

**Qwen2-Audio (Alibaba, 2024)**
- 8.2B params, Whisper-large-v3 + Qwen-7B LLM
- GitHub: https://github.com/QwenLM/Qwen2-Audio
- HuggingFace: Qwen/Qwen2-Audio-7B-Instruct
- 활용 Task: 5 (ADQA의 핵심 모델)

**Whisper-large-v3 (OpenAI)**
- Speech 중심 인코더, 대부분 LALM의 audio encoder로 활용
- GitHub: https://github.com/openai/whisper
- HuggingFace: openai/whisper-large-v3

### 9.4 경량 / 효율 Tier

**EfficientAT (MobileNetV3 + KD)**
- AudioSet-2M mAP: 최대 47.6% (DyMN ensemble)
- 파라미터: 0.5M ~ 68M
- GitHub: https://github.com/fschmid56/EfficientAT

**PANNs (Pretrained Audio Neural Networks)**
- AudioSet-2M mAP: 약 43.1% (CNN14)
- DCASE 베이스라인에서 가장 오래 사용된 모델
- GitHub: https://github.com/qiuqiangkong/audioset_tagging_cnn

---

## 10. Task별 적합도 분석 및 최종 권고

### 10.1 적합도 평가 기준

현재 연구 배경(생성 모델, diffusion, flow matching, 오디오 AI, 수중 음향 신호 개선)과 보유 인프라(연구실 GPU, 석사 과정 일정)를 종합적으로 고려하여 평가한다.

### 10.2 Task별 적합도

| Task | 적합도 | 핵심 판단 근거 |
|---|---|---|
| Task 1 | 높음 | Pretrained model fine-tune 중심으로 진입장벽이 낮고, 생성 모델 기반 data augmentation을 부가 전략으로 활용 가능. 빠른 결과 도출 가능. |
| Task 2 | 보통 | ASD 자체는 별도 전문성이 필요하나, noise-aware 요소에서 수중 음향 신호 개선(Wenz-DDPM) 경험을 변형 적용할 여지가 있음. |
| Task 3 | 낮음 | Spatial audio와 acoustic imaging은 새로운 분야이며, 32채널 spatial 데이터 처리 경험이 필요. |
| Task 4 | 낮음 | Source separation + spatial processing이 동시에 필요하여 진입장벽이 높음. |
| Task 5 | 높음 | LALM 기반으로, AudioMCQ 학습 데이터와 학습 전략이 이미 공개되어 있음. SB-CFM 경험과 직접 관련은 없으나 트렌드에 부합. |
| Task 6 | 보통 | 완전히 새로운 Task로 기존 reference가 적음. Video moment retrieval에서 차용이 필요하여 추가 학습 필요. |
| Task 7 | 매우 높음 | Diffusion 기반 generative replay로 차별화 가능. 생성 모델 전문성을 100% 활용할 수 있으며, continual learning 자체가 2027 PhD 지원에도 강력한 research direction. Task organizer의 기존 연구(frozen pretrained + RanPAC)에 generative replay를 결합하면 확실한 novelty. |

### 10.3 최종 권고

**1순위: Task 7 (Domain-Agnostic Incremental Learning)**

근거: Diffusion model 기반 generative replay는 이 Task에 대한 기존 연구가 거의 없어 novelty가 높다. Wenz-DDPM 개발 경험에서 mel spectrogram 생성 파이프라인을 재활용할 수 있고, Task organizer(Mulimani, Tampere Univ.)의 frozen pretrained + RanPAC baseline에 generative replay를 추가하는 명확한 contribution이 가능하다. 워크숍 논문으로도 강력하다.

**2순위: Task 1 (Heterogeneous Audio Classification)**

근거: 진입장벽이 가장 낮고 pretrained model fine-tune 중심이라 빠른 결과를 낼 수 있다. CLAP multimodal 접근으로 차별화가 가능하며, 7번과 동시 진행 시 부담이 적다.

**병행 전략**: Task 7을 주력으로 하되, Task 1을 보조 Task로 동시 진행하여 최소 2개 Task에 제출하는 것을 권장한다.

---

## 전체 GitHub 링크 종합

| 카테고리 | 이름 | URL |
|---|---|---|
| Audio Encoder | BEATs | https://github.com/microsoft/unilm/tree/master/beats |
| Audio Encoder | EAT | https://github.com/cwx-worst-one/EAT |
| Audio Encoder | CED | https://github.com/RicherMans/CED |
| Audio Encoder | PaSST | https://github.com/kkoutini/PaSST |
| Audio Encoder | ATST-Frame / PretrainedSED | https://github.com/fschmid56/PretrainedSED |
| Audio Encoder | HTS-AT | https://github.com/RetroCirce/HTS-Audio-Transformer |
| Audio Encoder | AST | https://github.com/YuanGongND/ast |
| Audio Encoder | EfficientAT | https://github.com/fschmid56/EfficientAT |
| Audio Encoder | PANNs | https://github.com/qiuqiangkong/audioset_tagging_cnn |
| Audio Encoder | OpenBEATs | https://github.com/shikhar-s/OpenBEATs |
| Audio-Language | LAION-CLAP | https://github.com/LAION-AI/CLAP |
| Audio-Language | M2D-CLAP | https://github.com/nttcslab/m2d |
| Audio-Language | Qwen2-Audio | https://github.com/QwenLM/Qwen2-Audio |
| Audio-Language | Qwen2.5-Omni | https://github.com/QwenLM/Qwen2.5-Omni |
| Audio-Language | SALMONN | https://github.com/bytedance/SALMONN |
| Audio-Language | AudioFlamingo | https://github.com/NVIDIA/audio-flamingo |
| Audio-Language | Whisper | https://github.com/openai/whisper |
| Task 1 Dataset | BSD10k | https://github.com/allholy/BSD10k |
| Task 2 | Sub-cluster AdaCos (2022 1위) | https://github.com/wilkinghoff/dcase2022 |
| Task 2 | Sub-cluster AdaCos (2023 1위) | https://github.com/wilkinghoff/DCASE2023_task2 |
| Task 2 | DCASE ASD Baseline | https://github.com/nttcslab/dcase2024_task2_baseline |
| Task 3/4 | SELD Baseline | https://github.com/sharathadavanne/seld-dcase2024 |
| Task 3 | SegFormer | https://github.com/NVlabs/SegFormer |
| Task 3 | Mask2Former | https://github.com/facebookresearch/Mask2Former |
| Task 4 | SpeechBrain (SepFormer) | https://github.com/speechbrain/speechbrain |
| Task 4 | Conv-TasNet | https://github.com/naplab/Conv-TasNet |
| Task 4 | BandSplit-RNN | https://github.com/amanteur/BandSplitRNN-Pytorch |
| Task 4 | FaSNet | https://github.com/yluo42/TAC |
| Task 5 | AudioMCQ (ICLR 2026, 1위) | https://github.com/inclusionAI/AudioMCQ |
| Task 6 | Moment-DETR | https://github.com/jayleicn/moment_detr |
| Task 6 | QD-DETR | https://github.com/wjun0830/QD-DETR |
| Task 6 | UniVTG | https://github.com/showlab/UniVTG |
| Task 6 | CG-DETR | https://github.com/wjun0830/CGDETR |
| Task 7 | RanPAC | https://github.com/RanPAC/RanPAC |
| Task 7 | Mammoth (CL framework) | https://github.com/aimagelab/mammoth |
| Task 7 | Avalanche (CL framework) | https://github.com/ContinualAI/avalanche |
| Task 7 | L2P (Prompt CL) | https://github.com/google-research/l2p |
| Task 7 | CODA-Prompt | https://github.com/GT-RIPL/CODA-Prompt |
| 평가 도구 | EVAR | https://github.com/nttcslab/eval-audio-repr |

---

작성 완료: 2026-03-26
[DCASE2026_Complete_Analysis.md](https://github.com/user-attachments/files/26264324/DCASE2026_Complete_Analysis.md)
