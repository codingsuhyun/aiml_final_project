# 1단계 거르기용 contact sheet: step초마다 한 장, 6x6 격자(36장)씩 data/frames/<이름>/sheet_NNN.jpg
# 실행: python tools/sheets.py data/raw_videos/<영상>.mp4 <간격초> [mirror]   (세 번째 인자가 있으면 좌우반전)
import sys, os, cv2, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # [12/20 추가] 프로젝트 루트 (tools/의 상위)
video, step, mirror = sys.argv[1], float(sys.argv[2]), len(sys.argv) > 3
name = os.path.splitext(os.path.basename(video))[0]; out = os.path.join(ROOT, "data", "frames", name); os.makedirs(out, exist_ok=True)   # [12/20 수정] 절대 경로 → 프로젝트 기준
cap = cv2.VideoCapture(video); dur = cap.get(7) / cap.get(5); tiles = []; t = 0.0; k = 0
def flush():
    global tiles, k
    while len(tiles) % 6 or len(tiles) < 6: tiles.append(np.zeros_like(tiles[0]))
    k += 1; cv2.imwrite(f"{out}/sheet_{k:03d}.jpg", np.vstack([np.hstack(tiles[i:i+6]) for i in range(0, len(tiles), 6)])); tiles = []
while t < dur:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = cap.read()
    if not ok: break
    if mirror: f = cv2.flip(f, 1)
    f = cv2.resize(f, (320, 180)); cv2.putText(f, f"{int(t//60):02d}:{t%60:04.1f}", (4, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(f); t += step
    if len(tiles) == 36: flush()
if tiles: flush()
print(name, "sheets:", k, "dur:", round(dur))
