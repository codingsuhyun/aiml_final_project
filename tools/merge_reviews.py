# 검토 끝난 라벨 파일(data/reviewed_*.csv)들을 하나의 data/segments.csv로 합친다
# 실행: python tools/merge_reviews.py
import csv                                                    # CSV 읽기/쓰기
import glob                                                   # 파일 이름 패턴으로 찾기
import os                                                     # 경로 처리

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 프로젝트 루트
DATA = os.path.join(ROOT, "data")                             # data 폴더
OUT = os.path.join(DATA, "segments.csv")                      # 최종 라벨 파일

# segments.csv의 기본 열 8개 (README 4절 데이터, 보조 열 label_hint, note 등은 버린다)
# [12/19 추가] combo: 섞인 스텝을 나눈 조각끼리 같은 번호 (단독 시범은 빈칸). p1·p2는 열 이름으로 읽으므로 영향 없음
FIELDS = ["video", "start_sec", "end_sec", "label", "direction", "view", "source", "split", "combo"]

# 영상 단위 분할 (12/16 결정 A): 같은 영상의 구간은 모두 같은 split
SPLIT = {
    "yt_rilla_01.mp4": "train",
    "yt_mabro_02.mp4": "train",
    "yt_mabro_01.mp4": "val",
    "mycoach_front_01.mp4": "test",                           # 지인 선수 직접 촬영
    "mycoach_front_02.mp4": "test",
    "yt_jam_01.mp4": "train",                                 # [12/16 12시 추가] 잼TV 후위 스텝. hop·side 5번째 영상, exp03 재료 (병합은 exp03 시작 때)
    "yt_hobby_01.mp4": "train",                               # [12/19 추가] exp05 재료. 새 사람·실전형 시범, running·side 5번째 영상
    "yt_mabro_03.mp4": "train",                               # [12/19 추가] exp05 재료. hop 전용 시범(정면 1 + 사선)
    "yt_jeyuk_01.mp4": "train",                               # [12/19 추가] exp05 재료. 거울모드 → p1에서 좌우반전, 6방향 2바퀴
    "yt_cokcok_01.mp4": "train",                              # [12/20 추가] exp05 재료. 후위·드라이브·헤어핀 (보충 초안 리뷰 파일 _leftback 포함)
}
LABELS = {"hop", "side", "running"}                           # 학습에 쓰는 클래스 3개
DIR_FIX = {"front_?": "front", "back_?": "back"}              # 좌우를 못 정한 방향은 앞/뒤로만 기록

rows, dropped = [], 0                                         # 합친 행, 제외한 행 수
for path in sorted(glob.glob(os.path.join(DATA, "reviewed_*.csv"))):   # 검토 파일 전부
    with open(path, encoding="utf-8-sig") as f:               # 검토 페이지가 BOM을 붙여 저장함
        for r in csv.DictReader(f):
            if r["label"] not in LABELS:                      # exclude 등은 학습에서 뺀다
                dropped += 1
                continue
            if r["video"] not in SPLIT:                       # 분할이 정해지지 않은 영상이면 멈춤 (누수 방지)
                raise SystemExit(f"split 미정 영상: {r['video']} ({path})")
            r["split"] = SPLIT[r["video"]]                    # 영상 이름으로 split 지정
            r["direction"] = DIR_FIX.get(r["direction"], r["direction"])
            if float(r["end_sec"]) <= float(r["start_sec"]):  # 경계가 뒤집힌 행 검사
                raise SystemExit(f"경계 오류: {r['video']} {r['start_sec']}~{r['end_sec']}")
            rows.append({k: r.get(k, "") for k in FIELDS})    # [12/19 수정] 9개 열만 남김 (combo 없는 옛 검토 파일은 빈칸)

rows.sort(key=lambda r: (r["split"], r["video"], float(r["start_sec"])))   # 보기 좋게 정렬
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(rows)

# 요약: split별·라벨별 개수
from collections import Counter
print(f"저장: {OUT}  ({len(rows)}행, 제외 {dropped}행)")
for (s, l), n in sorted(Counter((r["split"], r["label"]) for r in rows).items()):
    print(f"  {s:5s} {l:8s} {n}")
