# tools/make_draft_cokcok_leftback.py
# [12/20 추가] cokcok '좌측 후위동작'(46~72초) 보충 초안
# 이유: make_draft_new.py의 "구간 중앙값에서 멀어지는 움직임만" 조건이, 이 구간 앞부분에 선수가 구석에서 오래 서 있어
#   중앙값이 구석 쪽으로 치우친 탓에 돌아오는 동작만 잡고 나가는 동작을 놓쳤다
#   → 나가는 방향(화면 오른쪽 = 선수의 왼쪽, 선수가 카메라를 봄)만 골라 다시 검출한다
# 실행: python tools/make_draft_cokcok_leftback.py   (data/tracks/cokcok_01_track.npz 필요)
# 출력: data/segments_draft_yt_cokcok_01_leftback.csv
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent                # 프로젝트 루트
SRC = "https://www.youtube.com/watch?v=1lP7DfAS9Ws"           # 출처 URL


def fill(x):
    """결측(NaN)은 앞 값으로 채우고 7프레임 이동평균 (make_draft_new.py와 같음)"""
    x = x.copy()
    for i in range(1, len(x)):
        if np.isnan(x[i]): x[i] = x[i-1]
    return np.convolve(x, np.ones(7) / 7, "same")


a = np.load(ROOT / "data" / "tracks" / "cokcok_01_track.npz")["data"]
m = (a[:, 0] >= 44) & (a[:, 0] < 71.4); a = a[m]; t = a[:, 0]   # 좌측 후위 구간 (71.4초 이후는 화면 전환)
x = fill((a[:, 10] + a[:, 13]) / 2)                           # 골반 중심 x (화면 비율)
h = fill((a[:, 17] + a[:, 20]) / 2 - a[:, 2])                 # 몸 높이 = 발목 y - 코 y (작아지면 카메라에서 멀어짐)
dt = np.gradient(t)
mv = np.hypot(np.gradient(x) / dt, np.gradient(h) / dt) > 0.10   # 느린 첫 시범도 잡히게 속도 기준을 0.15 → 0.10
rows, i = [], 0
while i < len(t):
    if not mv[i]: i += 1; continue
    j = i
    while j < len(t) - 1 and (mv[j+1] or (j + 8 < len(t) and mv[j+1:j+9].any())): j += 1   # 0.25초 미만 멈춤은 이어붙임
    dx, dh = x[j] - x[i], h[j] - h[i]
    if t[j] - t[i] >= 0.3 and dx > 0.08:                      # 화면 오른쪽으로 나가는 움직임 = 좌측 후위로 가는 시범
        rows.append(["yt_cokcok_01.mp4", f"{t[i]-0.1:.2f}", f"{t[j]:.2f}", "", "back_left", "front", SRC, "", "?",
                     "0:44 '좌측 후위동작' (보충 초안)", f"{np.hypot(dx, dh):.2f}", "", "",
                     f"화면 오른쪽 {dx:.2f}, 높이 {dh:+.2f} / 기존 초안은 돌아오는 동작만 잡혀서 보충함"])
    i = j + 1
with open(ROOT / "data" / "segments_draft_yt_cokcok_01_leftback.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["video", "start_sec", "end_sec", "label", "direction", "view", "source", "split", "label_hint",
                "hint_basis", "move_dist", "checked", "combo", "note"])
    w.writerows(rows)
print("yt_cokcok_01 좌측 후위 보충:", len(rows), "행")
