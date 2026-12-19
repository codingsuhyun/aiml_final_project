# tools/make_error_clips.py
# [12/19 추가] 실패 분석용: 테스트에서 exp04가 hop으로 예측한 구간을 스켈레톤·예측 결과와 함께 클립으로 저장
# 실행: python tools/make_error_clips.py
# 출력: outputs/exp04_hop_clips/ (지인 얼굴이 나오므로 GitHub에 올리지 않음)

from pathlib import Path
import sys
import cv2
import json
import numpy as np
import pandas as pd
import torch
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))                    # p3의 모델 구조를 불러오기 위함
from p3_train_mlp import ActionMLP

VIDEO = ROOT / "data" / "raw_videos" / "mycoach_front_01.mp4"
OUT_DIR = ROOT / "outputs" / "exp04_hop_clips"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAD = 1.0                                                    # 구간 앞뒤로 1초씩 더 보여줌 (앞뒤 맥락)
SLOW = 0.5                                                   # 재생 속도 0.5배
W, H = 540, 960                                              # 세로 영상을 절반 크기로 저장


def probs(exp, data):
    """테스트 구간별 클래스 확률. return: (N, 3)"""
    labels = json.load(open(ROOT / "data" / data / "labels.json", encoding="utf-8"))
    model = ActionMLP(num_classes=len(labels))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{exp}_s42.pth", map_location="cpu"))
    model.eval()
    X = torch.tensor(np.load(ROOT / "data" / data / "X_test.npy"))   # (N, 30, 99)
    with torch.no_grad():
        return torch.softmax(model(X), dim=1).numpy()                # (N, 3) -> 행마다 합 1


names = ["hop", "running", "side"]                            # labels.json 번호 순서
meta = pd.read_csv(ROOT / "data" / "dataset_rot" / "meta_test.csv")   # 샘플 순서와 같은 구간 정보
p03, p04 = probs("exp03", "dataset"), probs("exp04", "dataset_rot")   # 각각 (23, 3)
meta["exp03"] = [names[i] for i in p03.argmax(1)]
meta["exp04"] = [names[i] for i in p04.argmax(1)]
targets = meta[meta["exp04"] == "hop"]                        # exp04가 hop으로 예측한 구간 (오답 7 + 정답 1)

cap = cv2.VideoCapture(str(VIDEO))
cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)                     # p1과 같게 세로 회전 정보 적용
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
all_writer = cv2.VideoWriter(str(OUT_DIR / "all_clips.mp4"), fourcc, fps * SLOW, (W, H))   # 전체 이어보기용
draw = mp.solutions.drawing_utils

for k, (i, r) in enumerate(targets.iterrows(), 1):
    ok_pred = r["label"] == "hop"
    tag = f"{k:02d}_{r['start_sec']:.2f}_{r['label']}_{r['direction']}"
    writer = cv2.VideoWriter(str(OUT_DIR / f"{tag}.mp4"), fourcc, fps * SLOW, (W, H))
    pose = mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True)   # p1과 같은 설정, 클립마다 새로
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, r["start_sec"] - PAD) * 1000)
    lines = [                                                 # 화면 위쪽에 쓸 정보
        f"#{k}  {r['start_sec']:.2f}-{r['end_sec']:.2f}s  ({'CORRECT' if ok_pred else 'WRONG'})",
        f"GT: {r['label']}  dir: {r['direction']}",
        f"exp03: {r['exp03']}   exp04: {r['exp04']}",
        "exp04 p: " + " ".join(f"{n[:3]} {p04[i, j]:.2f}" for j, n in enumerate(names)),
    ]
    while True:
        ok, frame = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or t > r["end_sec"] + PAD:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks:                                # 스켈레톤 그리기 (원본 해상도에서)
            draw.draw_landmarks(frame, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
        frame = cv2.resize(frame, (W, H))
        inside = r["start_sec"] <= t <= r["end_sec"]          # 라벨 구간 안인지
        if inside:                                            # 구간 안: 빨간 테두리
            cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 12)
        cv2.rectangle(frame, (0, 0), (W, 130), (0, 0, 0), -1) # 글자 배경
        for n, s in enumerate(lines):
            cv2.putText(frame, s, (10, 28 + n * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, f"t={t:.2f}s  {'IN SEGMENT' if inside else 'context'}  x{SLOW}",
                    (10, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if inside else (200, 200, 200), 2)
        writer.write(frame)
        all_writer.write(frame)
    pose.close()
    writer.release()
    print("saved", tag, "| exp04 p(hop) =", round(float(p04[i, 0]), 2))

all_writer.release()
print("done:", OUT_DIR)
