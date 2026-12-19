# hop 영상 초안: 골반 x·몸 높이가 빠르게 변하는 구간 = 움직임 1회. 준비 위치에서 '바깥으로' 가는 움직임만 시범 1회로 기록
# 실행: python tools/make_draft_hop.py   (먼저 tools/track_sections.py로 data/tracks/<이름>_track.npz를 만들어 둘 것)
# 출력: data/segments_draft_<영상이름>.csv → tools/label_review.html에서 검토
import csv, sys, numpy as np
from pathlib import Path                                      # [12/20 추가] 경로를 프로젝트 기준으로
ROOT = Path(__file__).resolve().parent.parent                 # [12/20 추가] 프로젝트 루트 (tools/의 상위)
TRACKS = ROOT / "data" / "tracks"                             # [12/20 추가] 추적 결과(npz) 폴더
def fill(x):
    x = x.copy()
    for i in range(1, len(x)):
        if np.isnan(x[i]): x[i] = x[i-1]
    return np.convolve(x, np.ones(7)/7, "same")
def detect(npz, s, e):
    a = np.load(TRACKS / npz)["data"]; m = (a[:, 0] >= s) & (a[:, 0] < e); a = a[m]; t = a[:, 0]   # [12/20 수정] data/tracks/에서 읽음
    raw_x = (a[:, 10] + a[:, 13]) / 2; raw_h = (a[:, 17] + a[:, 20]) / 2 - a[:, 2]       # 골반 x, 코~발목 높이
    cut = np.r_[False, np.abs(np.diff(raw_x)) > 0.08] | np.r_[False, np.abs(np.diff(raw_h)) > 0.08]   # 화면 전환·추적 튐
    x, h = fill(raw_x), fill(raw_h); dt = np.gradient(t)
    v = np.hypot(np.gradient(x) / dt, np.gradient(h) / dt)                               # 화면 비율/초
    mv = v > 0.15
    cx, ch = np.median(x), np.median(h)                                                  # 준비 위치(가장 오래 머문 곳)
    out, i = [], 0
    while i < len(t):
        if not mv[i]: i += 1; continue
        j = i
        while j < len(t) - 1 and (mv[j+1] or (j + 8 < len(t) and mv[j+1:j+9].any())): j += 1   # 0.25초 미만 멈춤은 이어붙임
        dx, dh = x[j] - x[i], h[j] - h[i]
        far0, far1 = np.hypot(x[i]-cx, h[i]-ch), np.hypot(x[j]-cx, h[j]-ch)
        if t[j] - t[i] >= 0.3 and np.hypot(dx, dh) >= 0.08 and far1 > far0 and not cut[i:j+1].any():
            out.append((t[i] - 0.1, t[j], dx, dh, np.hypot(dx, dh)))
        i = j + 1
    return out
def write(name, src, secs, npz):
    rows = []
    for s, e, view, basis in secs:
        for st, en, dx, dh, dist in detect(npz, s, e):
            mvdesc = f"화면 {'오른' if dx > 0 else '왼'}쪽 {abs(dx):.2f}" + (f", 카메라에서 멀어짐(높이 {dh:+.2f})" if dh < -0.04 else (f", 카메라로 다가옴(높이 {dh:+.2f})" if dh > 0.04 else ""))
            rows.append([name, f"{st:.2f}", f"{en:.2f}", "", "", view, src, "", "hop", basis, f"{dist:.2f}", "", mvdesc + " / 끝 경계=가장 멀리 간 지점, 타구 직전으로 조정"])
    with open(ROOT / "data" / f"segments_draft_{name[:-4]}.csv", "w", newline="", encoding="utf-8-sig") as f:   # [12/20 수정] 절대 경로 → 프로젝트 기준
        w = csv.writer(f); w.writerow(["video","start_sec","end_sec","label","direction","view","source","split","label_hint","hint_basis","move_dist","checked","note"]); w.writerows(rows)
    print(name, len(rows))
    for r in rows: print(" ", r[1], r[2], r[5], r[9][:28], "|", r[12].split(" / ")[0])
# [12/20 기록] mabro_03 정면 구간(65~99초)은 뒤로 천천히 물러나 속도 기준(0.15)에 걸리지 않아 자동 검출이 놓쳤다.
#   plot_hop.py 그래프에서 몸 높이가 줄어드는 곳을 읽어 4행(67.60–69.80, 77.70–79.00, 90.40–91.30, 95.70–98.60)을 손으로 추가했다
#   → 이 스크립트를 다시 실행하면 그 4행은 빠진다 (검토에 쓴 초안과 결과는 data/reviewed_yt_mabro_03.csv)
write("yt_mabro_03.mp4", "https://www.youtube.com/watch?v=PxM7Fcv3ViA", [
    (65, 99, "front", "1:05 '기본 동작'·1:25 '왼발 하나 뒤로'·1:28 '깽깽이를 뛰면서'"),
    (102, 129, "diag", "1:42~ 코트 사선 카메라 시범"),
    (129, 153, "diag", "2:09~2:33 뒤쪽 카메라 - view 확인"),
    (153, 198, "diag", "1:57~3:18 '깽깽이 스텝의 중요 포인트!'"),
    (324, 358, "diag", "5:24~ '스플릿 스텝과 동시에 오른발을 밀어'")], "mabro_03_track.npz")
write("yt_jam_02.mp4", "https://www.youtube.com/watch?v=-YGjbDVr68Y", [
    (90, 141, "front", "1:24~ '첫번째 스텝: 왼발 먼저 나가기' - 부분 동작일 수 있음"),
    (141, 182, "front", "2:21~ '두번째 스텝: 몸의 방향 전환' - 부분 동작일 수 있음"),
    (182, 254, "front", "3:03~ '세번째 스텝: 오른발 위치/발의 모양'"),
    (273, 344, "front", "4:33~ '스윙 후 오른다리의 움직임'"),
    (344, 420, "front", "5:45~ '잼코치의 TIP'"),
    (420, 457, "front", "7:00~ '스타트 스텝' 연습")], "jam_02_track.npz")
