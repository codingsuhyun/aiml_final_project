# 배드민턴 풋워크 스텝 분류 (MediaPipe 3D 키포인트 + PyTorch MLP)

「인공지능과 머신러닝」 기말 프로젝트. 영상 속 배드민턴 스텝 한 번을 **hop / side / running** 세 종류로 분류한다.

| 클래스 | 판별 기준 |
|---|---|
| hop (홉, 깽깽이) | 한 동작 안에서 같은 발이 연속 두 번 착지 |
| side (사이드) | 몸통(가슴)은 원래 보던 방향을 유지한 채 옆·사선으로 이동, 두 발이 교차하지 않고 벌렸다 모음 (어깨선이 이동 방향과 나란함). 몸 방향이 애매하면 발 교차 여부 우선 |
| running (러닝) | 양발이 번갈아 서로를 앞질러 나가고, 몸통이 이동 방향을 향함 |

**핵심 질문:** 실제 풋워크에서는 방향마다 쓰는 스텝이 거의 정해져 있다. 모델이 스텝의 모양 대신 "어느 쪽으로 움직이는가"를 외우지 않는지 확인하고, 그 지름길을 줄이는 것이 이 프로젝트의 실험 주제다.

파이프라인: `MP4 → 구간 라벨(segments.csv) → MediaPipe 3D 키포인트 → 구간 리샘플링 (N, 30, 99) → PyTorch MLP → 평가`

---

## 1. 환경 설치

- Python **3.9.25** (Windows 11, conda 가상환경에서 확인)

```bash
conda create -n ai_ml_3 python=3.9
conda activate ai_ml_3
pip install -r requirements.txt
```

- 영상 다운로드(p0)에만 외부 프로그램이 필요하다: `yt-dlp`, `ffmpeg` (Windows: `winget install yt-dlp.yt-dlp`, `winget install Gyan.FFmpeg`)
- 원본 영상은 저작권·초상권 때문에 저장소에 없다. **키포인트(`data/raw_keypoints`, `data/test_keypoints`)와 체크포인트가 저장소에 있으므로 p2부터는 영상 없이 재실행할 수 있다.**

## 2. 실행 순서

```bash
python scripts/p0_download_videos.py          # (영상이 필요할 때만) data/urls.csv의 유튜브 영상 → data/raw_videos/
python scripts/p1_create_raw_keypoints.py     # segments.csv 구간(앞뒤 1초 포함)만 MediaPipe 3D 키포인트 추출
python scripts/p2_create_dataset.py           # 구간 하나 → 30프레임 리샘플링 → data/dataset/
python scripts/p2_create_dataset.py --rotate  # (exp04부터) 구간마다 몸통 방향을 정면으로 회전 → data/dataset_rot/
python scripts/p3_train_mlp.py ...            # 학습 (아래 3절)
python scripts/p4_evaluate.py ...             # 검증·테스트 평가, 혼동행렬 (아래 3절)
python scripts/p5_demo.py                     # 데모: 영상 전체에 예측 라벨 표시 (아래 6절)
```

베이스라인의 `p1_2_post_processing.py`(슬라이딩 윈도우 전처리)는 쓰지 않는다. 이 프로젝트는 슬라이딩 윈도우 대신 **라벨 구간 하나를 30프레임으로 리샘플링**해 샘플 하나로 만든다. 스텝 한 번이 30fps에서 30프레임보다 짧은 경우가 많아 윈도우가 만들어지지 않고, 레슨 영상과 실제 움직임의 속도 차이도 줄이기 위해서다. 결측 프레임은 선형 보간하고, 구간 안 결측이 30%를 넘으면 그 구간은 제외한다.

## 3. 실험 재현 (학습·평가 명령)

시드는 결과를 보기 전에 42·0·1로 정했고, 모든 실험을 세 시드로 반복한다. 학습: Adam, lr 1e-3, batch 16, 30 epoch, 검증 정확도가 가장 높은 시점의 가중치 저장.

| 실험 | 바꾼 것 (한 가지) | 학습 명령 (시드 42 예시) | 평가 명령 |
|---|---|---|---|
| exp01 | 베이스라인 (구간 리샘플링 + 베이스라인 MLP) | `python scripts/p3_train_mlp.py --exp exp01 --seed 42` | `python scripts/p4_evaluate.py exp01_s42 checkpoints/exp01_s42.pth` |
| exp02 | 손실 함수에 클래스 가중치 | `... --exp exp02 --seed 42 --class-weight` | `... exp02_s42 checkpoints/exp02_s42.pth` |
| exp03 | 학습 데이터에 hop 시범 영상 추가 | `... --exp exp03 --seed 42 --class-weight` | `... exp03_s42 checkpoints/exp03_s42.pth` |
| exp04 | 입력을 몸통 방향 기준으로 회전 | `... --exp exp04 --seed 42 --class-weight --data dataset_rot` | `... exp04_s42 checkpoints/exp04_s42.pth dataset_rot` |
| **exp05 (최종)** | 학습 영상 4개 추가 (사람·방향 다양화) | `... --exp exp05 --seed 42 --class-weight --data dataset_rot` | `... exp05_s42 checkpoints/exp05_s42.pth dataset_rot` |

- 실험별 데이터: exp01·exp02는 `data/segments_exp01.csv`(165구간), exp03·exp04는 `data/segments_exp03.csv`(168구간), exp05는 `data/segments_exp05.csv`(246구간, 현재 `segments.csv`와 같음). 재현할 때는 해당 파일을 `data/segments.csv`로 복사한 뒤 p2부터 실행한다(exp04·exp05는 `--rotate`).
- 검증·테스트 구간은 exp03부터 exp05까지 같다. 학습 데이터만 실험에 따라 달라진다.
- 최종 모델 `checkpoints/best_mlp.pth`는 `exp05_s42.pth`를 복사한 것이다. 시드는 성능으로 고르지 않고 처음부터 기본값으로 쓴 42를 썼다.
- 결과: `results/{실험}_s{시드}_confusion_matrix.png`, `_test_predictions.csv`, `_train_log.txt`, `_eval_log.txt`, 전체 요약은 `results/summary.csv`
- 실험별 진단·결과·해석은 [`EXPERIMENTS.md`](EXPERIMENTS.md)에 있다.

## 4. 데이터

- 학습·검증: 유튜브 배드민턴 레슨·시범 영상(고정 카메라, 전신, 정상 속도인 구간만). 출처 URL과 사용 구간은 `data/segments.csv`의 `source`·`start_sec`·`end_sec` 열, 영상 정보는 `data/sources.csv`
- 테스트: 지인 선수를 직접 촬영한 영상 (사람·장소·세션이 학습과 다름)
- **분할은 영상 단위**: 같은 영상의 구간은 모두 같은 split (`tools/merge_reviews.py`가 영상 이름으로 지정하고, p2가 한 영상이 두 split에 걸치면 중단)
- 라벨 단위: 스텝 한 번 = 구간 하나 = 라벨 하나. 준비 자세 뒤 첫 이동부터 타구 직전까지. 두 스텝이 이어지는 경우는 경계에서 나눠 각각 라벨링하고 `combo` 열에 같은 번호를 적는다(평가 이후 추가된 규칙)

| split | 영상 | hop | running | side |
|---|---|---|---|---|
| train | yt_rilla_01, yt_mabro_02, yt_jam_01, (exp05 추가) yt_mabro_03, yt_hobby_01, yt_jeyuk_01, yt_cokcok_01 | 29 | 65 | 67 |
| val | yt_mabro_01 | 14 | 27 | 21 |
| test | mycoach_front_01 (직접 촬영) | 1 | 13 | 9 |

(exp05 기준 246구간. exp03·exp04의 학습은 앞의 세 영상, hop 16 · running 25 · side 42)

- 클래스별 영상 수(학습·검증·테스트 합계): hop 8, running 7, side 8
- 학습 hop의 이동 방향: left 10, back_left 12, back 7. **오른쪽으로 가는 hop은 없다** → 오른쪽 hop은 학습에서 본 적 없는 조합
- `yt_jeyuk_01`은 거울모드로 찍힌 영상이라 그대로 보면 왼손잡이 동작이다. 다른 영상과 같은 오른손잡이 기준으로 맞추려고 p1에서 프레임을 좌우반전한 뒤 키포인트를 뽑는다(`MIRROR_VIDEOS`). 라벨과 방향도 반전한 화면 기준
- `direction` 열은 검토 도구에서 직접 입력했거나, 초안의 화면 이동량(정면 카메라, 선수가 카메라를 봄)으로 채웠다. 채운 규칙은 `CHANGES_AFTER_EXAM.md`에 있다
- 내려받았지만 학습에 쓰지 않은 영상: `yt_inho_01`, `yt_thecock_01`, `yt_jam_02`, `yt_mabro_04`, `yt_mabro_05`, `yt_eocoach_01` (라벨 검토를 마치지 못함). 목록은 `data/sources.csv`

### 라벨링 도구

라벨링 순서: **(1) 영상 훑어보기 → (2) 자동 초안 → (3) 사람이 검토 → (4) 합치기**. 초안은 출발점일 뿐이고, 최종 라벨·경계는 모두 검토 도구에서 사람이 정했다.

| 단계 | 도구 | 하는 일 |
|---|---|---|
| 1 | `tools/sheets.py`, `tools/fine_sheet.py` | 영상을 일정 간격으로 캡처한 격자 이미지 → 쓸 만한 구간(한 사람·전신·고정 카메라) 고르기, 경계 세밀 확인 |
| 2 | `tools/track_sections.py` | 고른 구간의 화면 좌표(골반·발목·코 등)를 MediaPipe로 추적 → `data/tracks/*_track.npz` |
| 2 | `tools/make_draft_hop.py`, `tools/make_draft_new.py`, `tools/make_draft_cokcok_leftback.py` | 골반 위치·몸 높이가 빠르게 변하는 움직임 1회 = 시범 1회로 보고 초안 `data/segments_draft_*.csv` 작성. 자막에서 읽은 스텝 이름을 힌트로 넣음 |
| 2 | `tools/plot_hop.py` | 추적 좌표 그래프. 자동 검출이 놓친 느린 움직임을 눈으로 찾을 때 |
| 3 | `tools/label_review.html` | 초안 CSV와 원본 영상을 불러와 구간을 반복 재생하며 라벨·경계·방향 확정, 섞인 스텝 나누기(`combo`), 좌우반전 보기 (브라우저에서 파일 열기) → `data/reviewed_*.csv` |
| 4 | `tools/merge_reviews.py` | 검토 완료 파일을 `data/segments.csv`로 합침. 영상 이름으로 split을 지정(영상 단위 분할) |

- 실패 분석: `tools/make_error_clips.py`는 테스트 오답 구간을 스켈레톤·예측 확률과 함께 클립으로 저장한다(출력은 저장소 제외)
- 보고서 그림: `tools/make_report_figures.py`는 `results/fig*_exp*.png` 4장을 체크포인트와 로그에서 다시 계산해 그린다
- 1~2단계는 원본 영상이 있어야 실행된다. 초안을 다시 만들면 손으로 고친 부분은 사라진다(`make_draft_hop.py`의 mabro_03 주석 참고). 실제 검토 결과는 `data/reviewed_*.csv`에 있다

## 5. 결과 요약 (3시드 평균)

| | exp01 베이스라인 | exp02 +클래스 가중치 | exp03 +hop 영상 | exp04 +몸통 회전 | **exp05 +학습 영상 4개 (최종)** |
|---|---|---|---|---|---|
| val acc (62구간) | 0.672 | 0.721 | 0.742 | 0.806 | **0.834** |
| val hop recall | 0.000 | 0.405 | 0.452 | 0.810 | **0.857** |
| ㄴ val back 방향 hop (6개) | 0/6 | 0/6 | 0/6 | **6/6** | 89% |
| val running recall | 0.766 | 0.803 | 0.790 | 0.827 | **0.889** |
| val side recall | **1.000** | 0.826 | 0.873 | 0.778 | 0.746 |
| test acc (23구간) | **0.710** | 0.667 | 0.696 | 0.652 | 0.696 |
| test hop 예측 수 (정답 1, 시드별) | 0 | 4~7 | 4 | 8 | 6~7 |

- **방향 지름길의 근거 (exp04):** exp01~03에서 학습에 없던 방향(back)의 hop은 9번 실행 모두 0/6이었다. 학습 hop의 골반 방향은 카메라 기준 약 0°, 검증 back hop은 약 −121°로 몸 전체가 돌아가 있었다. exp04에서 구간마다 몸통 방향을 정면으로 회전하자, back 방향 hop을 추가하지 않았는데도 6/6이 되었다 → 모델이 카메라 기준 몸 방향을 단서로 쓰고 있었다
- **데이터 추가 (exp05):** 회전 때문에 떨어졌던 검증 running left가 73% → 91%로 회복됐고, 검증 정확도는 다섯 실험 중 가장 높다. 검증 side 중 앞으로 가는 side(5개)는 계속 틀린다(학습 side가 대부분 좌우 이동)
- **테스트:** 23구간뿐이라 1구간 차이가 4.3%p다. 최종 모델(0.696)은 베이스라인(0.710)보다 1구간 낮다. 베이스라인은 hop을 하나도 예측하지 않아 hop recall이 0인 모델이므로, 정확도만으로 비교하기 어렵다. 그래서 개선은 검증 지표와 방향별 분석으로 판단했다
- **남은 실패:** 테스트의 왼쪽 이동 running·side 3구간은 exp03부터 exp05까지 계속 hop으로 예측되고, exp05에서는 실제 hop과 같은 확신(p≈1.0)을 보인다. 라벨 경계를 옮겨도 예측이 바뀌지 않아서, 스텝 시작·끝 자세가 아니라 구간 전체의 움직임에 반응하는 것으로 보인다. 원인 후보는 레슨 시범과 실전 움직임의 차이, 또는 테스트 선수 한 명의 습관이다. 테스트가 한 사람이라 둘 중 어느 쪽인지 가를 수 없다 (`EXPERIMENTS.md` 실패 분석)

## 6. 데모

`scripts/p5_demo.py`는 영상 한 편 전체에 최종 모델(`checkpoints/best_mlp.pth` = exp05 시드 42)을 적용해, 프레임마다 예측한 스텝 종류를 영상 위에 표시해 저장한다.

```bash
python scripts/p5_demo.py                                   # 기본: 테스트 영상 mycoach_front_01.mp4
python scripts/p5_demo.py 내영상.mp4                         # 다른 영상 (data/raw_videos/에 넣어 둘 것)
python scripts/p5_demo.py 내영상.mp4 checkpoints/exp04_s42.pth   # 다른 체크포인트로 비교
```

- 출력: `outputs/demo_<영상이름>.mp4` (H.264, ffmpeg가 없으면 mp4v). 처음 실행할 때 영상 전체의 키포인트를 뽑아 `outputs/demo_cache_<영상이름>.npz`에 저장하므로, 두 번째부터는 추출을 건너뛴다
- 데모 영상은 테스트 선수의 얼굴이 나오므로 저장소에 올리지 않고 별도로 제출했다. 원본 영상도 저장소에 없으므로, 직접 실행하려면 자신의 영상을 `data/raw_videos/`에 넣는다(전신이 보이는 고정 카메라, 한 사람)

**동작 방식**
- 학습은 사람이 자른 "스텝 1회 구간"을 썼지만, 실제 영상에서는 구간 경계를 모른다. 그래서 **1초 윈도우를 0.2초씩 밀며** 예측한다. 1초는 학습 구간 길이의 중앙값(약 0.9~1초)에 맞춘 값이다
- 각 윈도우는 학습과 같은 함수(p2의 `resample_segment`, `rotate_segment`)로 30프레임 리샘플링 → 몸통 방향 회전을 거쳐 모델에 들어간다. 키포인트 추출 설정도 p1과 같다(`new_pose_model`, 거울모드 영상 좌우반전)
- 이웃 윈도우 3개(±0.2초)의 확률을 평균해 라벨이 깜빡이는 것을 줄인다

**화면 읽는 법**

| 표시 | 뜻 |
|---|---|
| `HOP` / `RUNNING` / `SIDE` (색) | 예측 결과 (hop 주황, running 초록, side 파랑) |
| `RUNNING?` (회색) | 최고 확률이 0.5 미만 — 불확실 |
| `-` (회색) | 몸이 거의 이동하지 않는 구간(정지) 또는 사람이 검출되지 않음 |
| 확률 막대 | 세 클래스의 확률 (스무딩 후) |
| 빨간 테두리 + `GT: ... O/X` | `segments.csv`에 라벨이 있는 구간: 정답과 맞음(O)/틀림(X) |
| 아래쪽 두 줄 | 영상 전체 타임라인. 위 = 예측, 아래 = 정답, 흰 선 = 지금 위치 |

**한계**
- 모델에 "정지" 클래스가 없다. 서 있는 순간도 셋 중 하나로 분류되므로, 몸의 이동 속도(골반 위치·몸 높이 변화)로 정지를 따로 걸러 `-`로 표시한다. 이 기준은 모델이 아니라 규칙이다
- 윈도우가 두 스텝, 또는 스텝과 정지에 걸치면 학습 때 본 적 없는 입력이 된다. 스텝이 바뀌는 경계 근처의 예측은 믿기 어렵다
- 윈도우 중심 기준으로 표시하므로 0.5초 뒤의 프레임까지 보고 판단한다(실시간이 아닌 영상 후처리)

**결과 (테스트 영상 `mycoach_front_01`, 150초):**
- 전체 윈도우 중 31%가 `-`(정지), 나머지는 running 39% · hop 18% · side 10%, 불확실(`?`) 3%
- 라벨 구간 23개 안에서는 `-`가 거의 나오지 않음(라벨 구간 안 움직임 비율 중앙값 1.00, 밖 0.67) → 정지 기준이 실제 스텝을 지우지 않음
- 구간마다 가장 많이 표시된 라벨로 채점하면 15/23 = 0.652 (구간 단위 평가의 0.696보다 1구간 낮음: 121.28 side가 윈도우 방식에서는 hop)
- 틀린 8구간 중 7개가 hop 오예측으로, exp04 실패 분석(`EXPERIMENTS.md`)의 7구간과 같다. 나머지 1개는 77.17 side left → running

## 7. 평가 이후 변경 사항

12/16 서술형 평가 이후의 변경은 [`CHANGES_AFTER_EXAM.md`](CHANGES_AFTER_EXAM.md)에 무엇을·왜 바꿨는지 기록했다. exp04부터가 평가 이후 실험이다.

## 8. 폴더 구조

```
scripts/      p0~p5 파이프라인 (p1_2, p4_predict, ex2_mnist는 베이스라인 제공 파일로 이 프로젝트에서는 사용하지 않음)
tools/        라벨링·병합·실패 분석 도구
data/         urls.csv, sources.csv, segments*.csv, reviewed_*.csv, raw_keypoints/, test_keypoints/
checkpoints/  실험·시드별 가중치 (best_mlp.pth = 최종 모델 exp05 시드 42)
outputs/      데모·오답 클립 영상 (Git 제외)
results/      혼동행렬, 예측 결과, 학습·평가 로그, summary.csv
```
