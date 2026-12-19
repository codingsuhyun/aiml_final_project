# 지정 구간을 일정 간격으로 잘라 시각을 찍은 6열 격자 이미지로 저장
# 실행: python tools/fine_sheet.py data/raw_videos/<영상>.mp4 <시작초> <끝초> <간격초> <출력.jpg>   (경계를 0.1초 단위로 확인할 때)
import sys, cv2, numpy as np
video, t0, t1, step, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
cap = cv2.VideoCapture(video)
tiles = []
t = t0
while t <= t1:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    if not ok: break
    f = cv2.resize(f, (320, int(f.shape[0] * 320 / f.shape[1])))
    cv2.putText(f, f"{int(t//60)}:{t%60:05.2f}", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(f); t += step
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i+6]) for i in range(0, len(tiles), 6)]
cv2.imwrite(out, np.vstack(rows)); print(out, len(tiles))
