# 평가 이후 변경 사항 (12/16 13:30 서술형 평가 이후)

- 평가 시점의 상태: exp01(베이스라인) · exp02(클래스 가중치) · exp03(잼TV hop 3개 추가)까지 완료
  - 근거: 평가 전 마지막 파일 수정은 12/16 12:47 (`EXPERIMENTS.md`, `data/segments.csv`, `results/summary.csv`, `docs/exam_study_notes.md`)
  - 평가 시점의 데이터: `data/segments.csv` 168구간 (exp01·exp02의 165구간은 `data/segments_exp01.csv`)
- 아래에는 평가 이후의 변경을 날짜순으로 **무엇을 · 왜** 바꿨는지 기록한다. 보고서에는 '평가 이후 변경 사항'으로 표시한다.

| 날짜 | 무엇을 | 왜 |
|---|---|---|
| 12/19 | `CHANGES_AFTER_EXAM.md` 생성 | 평가 이후 변경을 평가 시점의 상태와 구분하기 위해 |
| 12/19 | `data/urls.csv`에 hop 시범 영상 2개 추가 (`yt_mabro_03` = 마형TV "Master the Hop Step", `yt_jam_02` = 잼TV "the so-called hop step") | exp03 결과 학습 hop이 left·back_left 방향뿐이라 검증 back hop이 0/6 → back·right 방향 hop을 찾기 위해 (방향 다양성 실험 재료) |
| 12/19 | `scripts/p2_create_dataset.py`에 `--rotate` 옵션 추가 (`segment_yaw`, `rotate_segment` 함수, 결과는 `data/dataset_rot/`) | exp04: 검증 back hop 골반 방향 −121° vs 학습 hop 약 0° → 카메라 기준 몸 방향을 지워 방향 지름길 가설 확인. 옵션 없이 실행하면 기존과 동일 |
| 12/19 | `scripts/p3_train_mlp.py`에 `--data`, `scripts/p4_evaluate.py`에 세 번째 인자(데이터 폴더) 추가 | 회전본 데이터로 학습·평가하기 위해. 기본값은 기존 `dataset` (exp03 시드 42 재학습으로 가중치 일치 확인) |
| 12/19 | `data/segments_exp03.csv` 생성 (평가 시점 `segments.csv` 168구간 복사) | 이후 hop 영상을 추가해도 exp03·exp04를 같은 데이터로 재현하기 위해 |
| 12/19 | exp04 실행 (시드 42·0·1), 결과 `results/exp04_*`, `EXPERIMENTS.md` | 평가 이후 실험 |
| 12/19 | hop 초안 `data/segments_draft_yt_mabro_03.csv`(22행, 정면 4행은 그래프에서 수동) · `data/segments_draft_yt_jam_02.csv`(21행) 생성, 검토 전 | exp05(회전 + hop 데이터 추가) 재료. 두 영상 모두 back_left(왼쪽 후위) hop 강좌 |
| 12/19 | `tools/make_error_clips.py` 추가 → `outputs/exp04_hop_clips/` (GitHub 제외) | 실패 분석: exp04가 테스트에서 hop으로 예측한 8구간(오답 7 + 정답 1)을 스켈레톤·예측 확률과 함께 다시 보기 위해 |
| 12/19 | 몸통 회전 실험 번호를 exp05 → **exp04**로 변경 (같은 시드로 다시 학습해 가중치 일치 확인 후 옛 exp05 파일 삭제) | 원래 계획의 exp04(THECOCK 데이터 추가)보다 회전 실험을 먼저 해서 번호가 비었음 → 보고서에서 exp01→02→03→04로 끊김 없이 잇기 위해. 다음 실험(데이터 추가)은 exp05 |
| 12/19 | 최종 방법 결정: 베이스라인 MLP 구조는 유지하고 "클래스 가중치 + 몸통 회전 + 학습 데이터 보강"을 최종 방법으로 exp01(베이스라인)과 비교 | 실험이 한 줄로 이어지는 논리(진단→한 가지 변경)를 유지하기 위해 (수현 결정) |
| 12/19 | 라벨 규칙 변경: 두 스텝이 빠르게 이어지는 구간은 **경계에서 나눠 각각 라벨링**하고 `combo` 열에 같은 번호 (조각 0.3초 미만이면 제외). 새로 추가하는 학습 영상에만 적용 | 기존 규칙("섞인 구간은 제외")으로는 실전형 연결 동작을 학습에 못 씀. 모델은 클립 하나 = 라벨 하나 구조라 한 클립에 라벨 여러 개는 불가 → 나눠서 학습하고, 연속 표시는 데모의 슬라이딩 윈도우로 해결. val·test는 exp01~04와 비교 가능하도록 그대로 둠 (수현 결정) |
| 12/19 | `tools/label_review.html`에 "지금 시각에서 나누기"(D 키) 버튼과 `combo` 열 추가, 행 수가 늘어도 작업 내용이 이어서 불러와지도록 수정. `tools/merge_reviews.py`가 `combo` 열을 segments.csv까지 전달 | 위 규칙을 위해. 병합 다시 실행 → 기존 168구간 8개 열 내용 동일 확인 |
| 12/19 | `data/urls.csv`에 학습 후보 영상 6개 추가 (yt_cokcok_01, yt_mabro_04 4:00~8:30, yt_jeyuk_01, yt_hobby_01, yt_eocoach_01, yt_mabro_05 5:18~16:00) | side·running 영상 수(각 4개) 기준 미달 해소, 학습에 나오는 사람·방향·속도 다양화 |
| 12/19 | `README.md`, `requirements.txt`, `.gitignore` 작성 | 재현성 요건(Python 버전, 설치, 학습 명령, 실행 순서, 결과 요약). 원본·출력 영상은 저작권·초상권 때문에 제외 |
| 12/19 | `scripts/p1_create_raw_keypoints.py`에 `MIRROR_VIDEOS` 추가: 거울모드 영상(`yt_jeyuk_01`)은 프레임을 좌우반전(`cv2.flip`)한 뒤 MediaPipe에 넣음. `tools/label_review.html`에 "좌우반전 보기" 체크 추가 | 거울모드 영상은 그대로 보면 왼손잡이 스텝 → 다른 영상과 같은 오른손잡이 기준으로 맞추기 위해 (수현 결정). 다른 영상은 영향 없음 |
| 12/19 | 초안 생성: `segments_draft_yt_hobby_01.csv`(40행), `yt_cokcok_01`(19행), `yt_jeyuk_01`(12행, 좌우반전 추적) · 검토 전. 초안 도구(`track_sections.py`, `make_draft_hop.py`, `make_draft_new.py`, `plot_hop.py`, `sheets.py`, `fine_sheet.py`)를 임시 폴더에서 `tools/`로 복사 | side·running 영상 수 기준 충족용 학습 데이터. 초안 도구는 재현성(라벨링 과정 공개)을 위해 저장소에 포함 — 경로 정리는 제출 전 |
| 12/19 | 사이드 스텝 정의 문장 수정 (`README.md`, 레포에 올리지 않은 작업 지침 문서): "어깨선이 이동 방향과 수직" → "몸통(가슴)은 원래 보던 방향을 유지한 채 옆·사선으로 이동, 어깨선이 이동 방향과 나란함. 애매하면 발 교차 여부 우선" | 기존 문장은 러닝(몸통이 이동 방향을 향함 → 어깨선이 수직)을 설명하는 거꾸로 된 표현이었음. 라벨은 처음부터 발 교차로 판단했으므로 재라벨링 없음 (수현 확인) |
| 12/19 | 작업 지침 문서의 "섞인 구간 제외" 문장을 위의 나누기 규칙으로 갱신 (README 4절 라벨 단위에도 반영) | 이미 결정한 규칙 변경을 프로젝트 지침에 반영 |
| 12/19 | `yt_hobby_01` 리뷰 반영(train): 정면 35행 사용. 방향 열은 초안의 화면 이동량으로 자동 채움(선수가 카메라를 봄 → 화면 왼쪽=오른쪽 방향, 카메라로 다가옴=앞). "9:16~ 일직선" 6행은 exclude | 방향 열이 비어 있었음(수현 승인 후 자동 채움). 일직선 구간은 컷마다 카메라 각도가 바뀌고 방향이 애매함 + exp05의 변경을 "데이터 추가" 하나로 유지 (수현 결정) |
| 12/19 | `yt_mabro_03` 리뷰 반영(train): hop 8, side 2. `merge_reviews.py`의 SPLIT에 hobby·mabro_03 추가. 합친 결과 213행(train hop 24 / running 44 / side 60), 기존 168행은 변화 없음 | exp05(데이터 추가) 재료 |
| 12/19 | `yt_cokcok_01` 좌측 후위 보충 초안 `segments_draft_yt_cokcok_01_leftback.csv`(3행) 생성 | 초안 검출의 "구간 중앙값에서 멀어지는 움직임만" 조건이, 구간 앞부분에 구석에서 오래 머문 탓에 중앙값이 구석 쪽으로 치우쳐 **돌아오는 동작만** 잡고 나가는 동작을 놓침. 나가는 방향(화면 오른쪽)만 골라 다시 검출 |
| 12/19 | `yt_mabro_03` 방향 입력(수현 확인): 툴 16번 hop(182.80)은 back_left, 나머지 hop 7개는 back, side 2개는 back | 사선 카메라라 자동 추정 불가 → 영상 보고 직접 판단. 학습 hop 방향 분포에 "back"이 처음 생김 |
| 12/19 | `yt_jeyuk_01` 리뷰 반영(train): running 8, side 2, hop 2. 방향은 자막 순서로 정한 예상 방향(좌우반전 화면 = 오른손잡이 기준)으로 채움. SPLIT에 추가 | 리뷰 파일의 방향 열이 비어 있었음. 초안 12행 모두 반전 화면의 실제 이동이 예상 방향과 일치함을 확인했으므로 그대로 사용 |
| 12/20 | `yt_cokcok_01` 리뷰 반영(train): 본 초안 18행(exclude 1) + 좌측 후위 보충 3행(`reviewed_yt_cokcok_01_leftback.csv`, hop back_left). 방향은 hobby와 같은 규칙으로 자동 채움. 예외: 헤어핀 구간은 자막(전위)에 따라 front_ 접두, 65.10은 같은 동작의 다른 3행과 맞춰 front_right | 방향 열이 비어 있었음. 런지 동작은 몸 높이가 줄어 "카메라로 다가옴"이 높이 변화로 잡히지 않음 |
| 12/20 | exp05 실행: `data/segments_exp05.csv`(246구간) 보존 → p2 `--rotate` → p3 `--exp exp05 --class-weight --data dataset_rot` 시드 42·0·1 → p4. 결과는 `EXPERIMENTS.md` exp05 절 | 학습 데이터 추가 실험 (exp04 설정에서 데이터만 변경) |
| 12/20 | 최종 모델 확정: `checkpoints/exp05_s42.pth` → `checkpoints/best_mlp.pth`, `results/exp05_s42_confusion_matrix.png` → `results/confusion_matrix.png` | 최종 방법 = 클래스 가중치 + 몸통 회전 + 데이터 추가(exp05). 시드는 성능으로 고르지 않고 처음부터 기본값으로 쓴 42 |
| 12/20 | `scripts/p5_demo.py` 추가: 영상 전체를 1초 윈도우·0.2초 간격으로 예측(학습과 같은 p2 리샘플링·회전 함수 사용), 이웃 3개 확률 평균, 정지 윈도우는 "-", 최고 확률 0.5 미만은 "?". 라벨 구간 안은 빨간 테두리 + 정답·맞음/틀림, 아래쪽에 예측/정답 타임라인. 출력은 `outputs/`(Git 제외) | 과제 데모 영상. 학습은 사람이 자른 구간 단위라 경계를 모르는 실제 영상에서는 윈도우 방식이 필요 |
| 12/20 | 데모 실행: `outputs/demo_mycoach_front_01.mp4`(150초, Git 제외). 정지 기준 MOVE_TH=0.3 유지(라벨 구간 안 움직임 비율 중앙값 1.00, 밖 0.67 → 구간 안 스텝이 `-`로 지워지지 않음). README 6절(데모)·2절·8절 갱신 | 데모 제출용. 구간별 다수 표시 라벨 정답률 15/23 |
| 12/20 | README 3절(exp05 재현 명령·데이터 파일·최종 모델), 4절(학습 영상 7개·246구간, 클래스별 영상 수, 학습 hop 방향, 거울모드 처리, 미사용 영상), 5절(exp05 열 추가, 해석 4항목) 갱신 | 최종 결과 기준으로 문서 맞춤 |
| 12/20 | exp05 학습·평가 로그(`results/exp05_s{42,0,1}_train_log.txt`, `_eval_log.txt`)를 같은 명령으로 다시 실행해 저장. 가중치는 원래 체크포인트와 3시드 모두 일치(`torch.equal`), 평가 수치도 동일. p4가 덧붙인 중복 행은 `summary.csv`를 백업본으로 되돌려 제거 | 처음 실행 때 출력을 파일로 남기지 않아 학습 곡선을 그릴 수 없었음 |
| 12/20 | `tools/make_report_figures.py` 추가 → `results/fig1_exp01-05_accuracy.png`, `fig2_exp01-05_val_hop_by_direction.png`, `fig3_exp01-05_test_false_hop_by_side.png`, `fig4_exp05_learning_curve.png` | 보고서 그림. 체크포인트·로그에서 다시 계산하므로 재실행으로 재현 가능 |
| 12/20 | tools/ 경로 정리: `make_draft_hop.py`·`make_draft_new.py`·`sheets.py`의 절대 경로를 프로젝트 기준 경로로, 추적 결과는 `data/tracks/`(Git 제외)에서 읽도록 변경. 모든 도구에 실행 방법 주석. 제육 초안 생성(4~59초 한 구간 검출 + 시범 순서로 예상 방향)을 `make_draft_new.py`에 코드로 남기고, cokcok 보충 초안 스크립트를 `tools/make_draft_cokcok_leftback.py`로 옮김 → 다시 실행해 검토에 쓴 초안과 바이트 단위로 같음을 확인. mabro_03 수동 추가 4행은 주석으로 기록 | 재현성: 임시 폴더·명령창에서만 하던 단계를 저장소에 남김 |
| 12/20 | `.gitignore`에 `data/tracks/`, `Final_Project_Guide.pdf`(강의 자료) 추가. README 라벨링 도구 절을 단계별 표로 갱신. `git init -b main` (커밋 전) | GitHub 업로드 준비 |
| 12/20 | GitHub 업로드: 기존 저장소 `aiml_final_project`(12/2에 올린 베이스라인 코드 15개 파일)를 강제 푸시로 덮어씀. 개인 노트(`docs/exam_study_notes.md`)와 작업 지침 문서는 `.gitignore`로 제외, 실험별 체크포인트는 포함 | 기존 저장소의 코드는 로컬에 모두 같은 내용으로 있어 잃는 것이 없음. 저장소 이름·링크·Private 설정 유지 (수현 결정) |
| 12/20 | 최종 보고서 `report/report_v2.pptx` 작성 (19장: 표지·구성·본문 16장·마무리). 본문 20장 초안에서 exp01–03, 최종 vs 베이스라인·혼동행렬, 실패 분석 ①②, 레포·재현성을 각각 한 장으로 합침. 캡처는 `report/img/`(테스트·데모 장면은 얼굴 흐림)에 두고 `.gitignore`에 추가 | 최종 보고서 PDF 준비, 핵심 내용만 남겨 분량 축소. 얼굴이 나오는 캡처는 레포에 올리지 않기로 한 원칙 유지 |
| 12/20 | 제출용 보고서를 영어로 작성: `report/report_en.pptx`·`report_en.pdf` (report_v2와 같은 19장 구성). 보고서 그림의 한국어 라벨도 영어로 다시 그림(`report/img/en_*.png`, `results/` 그림은 그대로) | 보고서를 영어로 제출해야 함 |
| 12/20 | 문서·주석이 레포에 없는 작업 지침 문서를 가리키던 참조를 README 절 참조로 변경 (`EXPERIMENTS.md`, `scripts/p1_create_raw_keypoints.py` 주석, `tools/merge_reviews.py` 주석), 이 파일의 해당 기록 문구 정리 | 레포에 없는 파일을 가리키는 참조를 없애 README만으로 확인할 수 있게 함. 코드 동작은 바뀌지 않음(주석만 수정) |
