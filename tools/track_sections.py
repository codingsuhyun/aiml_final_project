# 라벨링 보조용: 지정한 구간만 골반·발목 등의 화면 좌표를 추적 (track_pose.py와 같은 출력 형식)
# 실행: python tools/track_sections.py data/raw_videos/<영상>.mp4 data/tracks/<이름>_track.npz 시작:끝 [시작:끝 ...]   (거울모드 영상은 환경변수 MIRROR=1)
import sys, cv2, numpy as np, mediapipe as mp
import os; MIRROR = os.environ.get("MIRROR") == "1"   # 거울모드 영상이면 p1처럼 좌우반전
video, out = sys.argv[1], sys.argv[2]
secs = [tuple(map(float, s.split(":"))) for s in sys.argv[3:]]     # "시작:끝" 초 목록
cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS); step = max(1, round(fps / 30))
IDX = [0, 15, 16, 23, 24, 27, 28, 31, 32]
rows = []
for s, e in secs:
    pose = mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=True)   # 구간마다 새로 (추적 상태 초기화)
    i = int(s * fps); cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    while i < e * fps:
        ok = cap.grab()
        if not ok: break
        if i % step == 0:
            _, frame = cap.retrieve(); frame = cv2.flip(frame, 1) if MIRROR else frame; res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            lm = res.pose_landmarks.landmark if res.pose_landmarks else None
            rows.append([i / fps] + ([v for k in IDX for v in (lm[k].x, lm[k].y, lm[k].visibility)] if lm else [np.nan] * 27))
        i += 1
    pose.close()
arr = np.array(rows, dtype=np.float32)
np.savez(out, data=arr, fps=fps, idx=np.array(IDX))
print("frames:", len(arr), "fps:", fps, "missing:", int(np.isnan(arr[:, 1]).sum()))
