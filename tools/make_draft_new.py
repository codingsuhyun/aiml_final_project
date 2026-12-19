# 새 학습 영상 초안: make_draft_hop.py와 같은 검출(골반 x·몸 높이가 빠르게 변하는 '바깥으로 가는' 움직임 1회 = 시범 1회)
# 구간마다 자막에서 읽은 스텝 이름을 label_hint로 넣는다 (최종 라벨은 수현이 정의 기준으로 판단)
# 실행: python tools/make_draft_new.py   (먼저 tools/track_sections.py로 data/tracks/<이름>_track.npz를 만들어 둘 것)
# 출력: data/segments_draft_<영상이름>.csv → tools/label_review.html에서 검토 (실행하면 기존 초안을 덮어씀)
import csv, numpy as np
from pathlib import Path                                      # [12/20 추가] 경로를 프로젝트 기준으로
ROOT = Path(__file__).resolve().parent.parent                 # [12/20 추가] 프로젝트 루트 (tools/의 상위)
TRACKS = ROOT / "data" / "tracks"                             # [12/20 추가] 추적 결과(npz) 폴더
def fill(x):
    x = x.copy()
    for i in range(1, len(x)):
        if np.isnan(x[i]): x[i] = x[i-1]
    return np.convolve(x, np.ones(7)/7, "same")
def detect(npz, s, e, vth=0.15):
    a = np.load(TRACKS / npz)["data"]; m = (a[:, 0] >= s) & (a[:, 0] < e); a = a[m]; t = a[:, 0]   # [12/20 수정] data/tracks/에서 읽음
    if len(t) < 10: return []
    raw_x = (a[:, 10] + a[:, 13]) / 2; raw_h = (a[:, 17] + a[:, 20]) / 2 - a[:, 2]     # 골반 x, 코~발목 높이
    cut = np.r_[False, np.abs(np.diff(raw_x)) > 0.08] | np.r_[False, np.abs(np.diff(raw_h)) > 0.08]   # 화면 전환·추적 튐
    x, h = fill(raw_x), fill(raw_h); dt = np.gradient(t)
    v = np.hypot(np.gradient(x) / dt, np.gradient(h) / dt); mv = v > vth
    cx, ch = np.median(x), np.median(h)
    out, i = [], 0
    while i < len(t):
        if not mv[i]: i += 1; continue
        j = i
        while j < len(t) - 1 and (mv[j+1] or (j + 8 < len(t) and mv[j+1:j+9].any())): j += 1
        dx, dh = x[j] - x[i], h[j] - h[i]
        if t[j] - t[i] >= 0.3 and np.hypot(dx, dh) >= 0.08 and np.hypot(x[j]-cx, h[j]-ch) > np.hypot(x[i]-cx, h[i]-ch) and not cut[i:j+1].any():
            out.append((t[i] - 0.1, t[j], dx, dh, np.hypot(dx, dh)))
        i = j + 1
    return out
def write(name, src, secs, npz, extra_note=""):
    rows = []
    for s, e, view, hint, basis in secs:
        for st, en, dx, dh, dist in detect(npz, s, e):
            desc = f"화면 {'오른' if dx > 0 else '왼'}쪽 {abs(dx):.2f}" + (f", 카메라에서 멀어짐({dh:+.2f})" if dh < -0.04 else (f", 카메라로 다가옴({dh:+.2f})" if dh > 0.04 else ""))
            rows.append([name, f"{st:.2f}", f"{en:.2f}", "", "", view, src, "", hint, basis, f"{dist:.2f}", "", "",
                         desc + " / 끝=가장 멀리 간 지점, 타구 직전으로 조정" + extra_note])
    with open(ROOT / "data" / f"segments_draft_{name[:-4]}.csv", "w", newline="", encoding="utf-8-sig") as f:   # [12/20 수정] 절대 경로 → 프로젝트 기준
        w = csv.writer(f); w.writerow(["video","start_sec","end_sec","label","direction","view","source","split","label_hint","hint_basis","move_dist","checked","combo","note"]); w.writerows(rows)
    from collections import Counter
    print(name, len(rows), dict(Counter(r[8] for r in rows)))
H = "https://www.youtube.com/watch?v=Zrju7-k-Ez8"
write("yt_hobby_01.mp4", H, [
    (62, 96, "front", "?", "1:04~ 스텝 3종 소개(앞으로 교차/사이드/뒤로 교차) - 설명용일 수 있음"),
    (96, 130, "front", "running?", "뒤-오른쪽 1. 앞으로 교차 스텝"),
    (130, 158, "front", "side", "뒤-오른쪽 2. 사이드 스텝"),
    (158, 224, "front", "?", "뒤-오른쪽 3. 최종 스텝(점프하며 이동) - 정의로 판단"),
    (224, 242, "front", "running?", "뒤-왼쪽 1. 교차 스텝"),
    (242, 262, "front", "side", "뒤-왼쪽 2. 사이드 스텝"),
    (262, 342, "front", "?", "뒤-왼쪽 3. 최종 스텝 - 정의로 판단"),
    (342, 370, "front", "running?", "앞-오른쪽 1. 교차 스텝"),
    (370, 390, "front", "?", "앞-오른쪽 2. 투스텝"),
    (390, 410, "front", "?", "앞-오른쪽 3. 최종 스텝"),
    (410, 430, "front", "running?", "앞-왼쪽 1. 교차 스텝"),
    (430, 436, "front", "side", "앞-왼쪽 2. 사이드 스텝"),
    (436, 464, "front", "?", "앞-왼쪽 3. 최종 스텝"),
    (464, 482, "front", "running?", "가운데-오른쪽 1. 교차 스텝"),
    (482, 490, "front", "side", "가운데-오른쪽 2. 사이드 스텝"),
    (490, 505, "front", "?", "가운데-오른쪽 3. 최종 스텝"),
    (505, 516, "front", "running?", "가운데-왼쪽 1. 교차 스텝"),
    (516, 525, "front", "side", "가운데-왼쪽 2. 사이드 스텝"),
    (525, 552, "front", "?", "가운데-왼쪽 3. 최종 스텝"),
    (556, 596, "side", "?", "9:16~ 일직선 뒤 스텝 (측면 카메라)"),
    (596, 630, "side", "?", "9:56~ 일직선 앞 스텝 (측면 카메라)")], "hobby_01_track.npz",
    " / 발 확대 화면(빨간 테두리)이 겹친 구간이면 note에 '확대' 표시")
C = "https://www.youtube.com/watch?v=1lP7DfAS9Ws"
write("yt_cokcok_01.mp4", C, [
    (17, 30, "front", "?", "0:18~ 후위 이동 동작 (첫 시범, 느림)"),
    (30, 46, "front", "?", "0:32 '우측 후위동작'"),
    (46, 72, "front", "?", "0:44 '좌측 후위동작'"),
    (76, 96, "front", "?", "1:16~ 사이드 드라이브 (설명 시범)"),
    (96, 117, "front", "side?", "1:44 '사이드 드라이브 동작!' 반복"),
    (120, 153, "front", "?", "2:02~ 전위 헤어핀 (설명 시범)"),
    (153, 177, "front", "?", "2:40 '전위 헤어핀 동작!' 반복")], "cokcok_01_track.npz")
J = "https://www.youtube.com/watch?v=hhMZgbJgLFU"
# [12/20 수정] 제육: 1바퀴·2바퀴로 나눠 검출하면 6개만 잡혀서(구간 경계에서 움직임이 잘림), 4~59초를 한 구간으로 검출한 뒤
#   시범 순서(자막: 우측 전위→우측 드라이브→우측 후위→좌측 전위→좌측 드라이브→좌측 후위, 2바퀴)대로 예상 방향을 붙였다.
#   좌우는 track_sections.py를 MIRROR=1로 돌린 반전 화면 기준 = 오른손잡이 기준
ORDER = [("front_right", "우측 전위"), ("right", "우측 드라이브"), ("back_right", "우측 후위"),
         ("front_left", "좌측 전위"), ("left", "좌측 드라이브"), ("back_left", "좌측 후위")]   # 한 바퀴 6방향
rows = []
for k, (st, en, dx, dh, dist) in enumerate(detect("jeyuk_01_track.npz", 4, 59)):          # 12개 = 6방향 × 2바퀴
    d, kor = ORDER[k % 6]
    depth = ", 카메라에서 멀어짐" if dh < -0.04 else (", 카메라로 다가옴" if dh > 0.04 else "")   # 높이 변화 = 앞뒤 이동
    rows.append(["yt_jeyuk_01.mp4", f"{st:.2f}", f"{en:.2f}", "", "", "front", J, "", "?",
                 f"{k // 6 + 1}바퀴 {k % 6 + 1}번째, 예상 방향 {d}({kor})", f"{dist:.2f}", "", "",
                 f"반전 화면 기준 {'오른' if dx > 0 else '왼'}쪽 {abs(dx):.2f}{depth} / 거울모드: 툴에서 '좌우반전 보기' 켜고 검토 / 끝=가장 멀리 간 지점, 타구 직전으로 조정"])
with open(ROOT / "data" / "segments_draft_yt_jeyuk_01.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["video","start_sec","end_sec","label","direction","view","source","split","label_hint","hint_basis","move_dist","checked","combo","note"]); w.writerows(rows)
print("yt_jeyuk_01.mp4", len(rows))
