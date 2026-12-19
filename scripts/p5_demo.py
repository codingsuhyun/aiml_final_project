# scripts/p5_demo.py
# [12/20 추가] 데모: 영상 전체를 슬라이딩 윈도우로 훑으며 스텝 종류를 예측하고, 영상 위에 표시해 저장한다
# 실행: python scripts/p5_demo.py [영상이름.mp4] [체크포인트]
#       기본값: 테스트 영상 mycoach_front_01.mp4, checkpoints/best_mlp.pth (exp05 시드 42)
# 출력: outputs/demo_<영상이름>.mp4  (사람 얼굴이 나오므로 GitHub에 올리지 않음, .gitignore의 outputs/)
#
# 학습과 다른 점: 학습은 사람이 자른 "스텝 1회 구간"을 넣었지만, 데모는 구간 경계를 모르므로
#   1초 윈도우를 0.2초씩 밀며 예측한다 → 두 스텝에 걸친 윈도우, 서 있는 윈도우도 셋 중 하나로 분류됨(한계)

from pathlib import Path
import sys
import json
import glob
import subprocess
import numpy as np
import pandas as pd
import cv2
import torch
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent                # 프로젝트 루트
sys.path.insert(0, str(ROOT / "scripts"))                    # p1·p2·p3 함수를 불러오기 위함
_argv, sys.argv = sys.argv, [sys.argv[0]]                    # p2는 import 때 인자를 읽으므로 잠시 비워 둠
from p1_create_raw_keypoints import new_pose_model, MIRROR_VIDEOS   # 키포인트 추출 설정을 p1과 똑같이
from p2_create_dataset import resample_segment, rotate_segment      # 학습과 똑같은 리샘플링·회전
from p3_train_mlp import ActionMLP                                  # 학습과 같은 모델 구조
sys.argv = _argv                                             # 원래 인자 되돌리기

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "mycoach_front_01.mp4"           # 데모 영상 이름
CKPT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "checkpoints" / "best_mlp.pth"   # 최종 모델
DATA = "dataset_rot"                                         # 최종 모델(exp05)은 회전한 데이터로 학습함
OUT_DIR = ROOT / "outputs"                                   # 결과 폴더 (Git 제외)
OUT_DIR.mkdir(exist_ok=True)
CACHE = OUT_DIR / f"demo_cache_{Path(VIDEO).stem}.npz"       # 키포인트 추출 결과 캐시 (다시 돌릴 때 시간 절약)

WIN = 1.0          # 윈도우 길이(초): 학습 구간 길이 중앙값(약 0.9~1초)에 맞춤
STRIDE = 0.2       # 윈도우 간격(초): 화면 라벨이 0.2초마다 갱신
SMOOTH = 3         # 이웃 윈도우 3개(±0.2초)의 확률을 평균 → 라벨 깜빡임 줄이기
CONF_TH = 0.5      # 최고 확률이 이보다 낮으면 "?"(불확실) 표시
MOVE_TH = 0.30     # 윈도우 안 "움직이는 프레임" 비율이 이보다 낮으면 정지로 보고 "-" 표시 (라벨 구간 안/밖 비교로 정함)
SPEED_TH = 0.15    # 프레임별 이동 속도 기준 (몸 높이 단위/초, 초안 검출과 같은 값)
OUT_H = 960        # 저장 영상 높이(px). 가로는 비율대로

COLORS = {"hop": (0, 140, 255), "running": (60, 200, 60), "side": (255, 150, 0)}   # 클래스별 색 (BGR)
GRAY = (150, 150, 150)                                       # 정지·불확실 표시 색


def extract(video_path, mirror):
    """영상 전체 프레임에서 3D(world) 키포인트와 2D(화면) 키포인트를 뽑는다. 결과는 캐시에 저장"""
    if CACHE.exists():                                       # 이미 뽑아 두었으면 그대로 사용
        d = np.load(CACHE)
        return d["kp"], d["img"], d["t"], float(d["fps"])
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)                # p1과 같게 휴대폰 세로 회전 정보 적용
    fps = cap.get(cv2.CAP_PROP_FPS)
    pose = new_pose_model()                                  # p1과 같은 설정 (complexity 2)
    kp_l, img_l, t_l, i = [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:                                           # 영상 끝
            break
        if mirror:                                           # 거울모드 영상이면 p1처럼 좌우반전
            frame = cv2.flip(frame, 1)
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        kp = np.full((33, 3), np.nan, np.float32)            # 검출 실패 시 NaN (p1과 같은 규칙)
        img = np.full((33, 2), np.nan, np.float32)           # 화면 좌표 (0~1 정규화)
        if res.pose_world_landmarks:
            kp[:] = [(l.x, -l.y, l.z) for l in res.pose_world_landmarks.landmark]   # p1과 같이 y 뒤집기, (33, 3)
            img[:] = [(l.x, l.y) for l in res.pose_landmarks.landmark]               # (33, 2)
        kp_l.append(kp); img_l.append(img); t_l.append(i / fps)                    # 프레임 시각 = 번호/fps (p1과 같음)
        i += 1
        if i % 300 == 0:
            print(f"  추출 {i}프레임 ({i / fps:.0f}초)")
    pose.close(); cap.release()
    kp, img, t = np.stack(kp_l), np.stack(img_l), np.array(t_l)   # (T, 33, 3), (T, 33, 2), (T,)
    np.savez(CACHE, kp=kp, img=img, t=t, fps=fps)
    return kp, img, t, fps


def moving_per_frame(img, t, w, h):
    """프레임마다 '몸이 이동 중인가'(True/False). 골반 중심의 화면 위치와 몸 높이(카메라와의 거리)의 변화 속도로 판단"""
    px = img[..., 0] * w; py = img[..., 1] * h               # 정규화 좌표 -> 픽셀, 각각 (T, 33)
    body = np.nanmedian(py[:, [27, 28]].mean(1) - py[:, 0])  # 영상 전체의 대표 몸 높이(발목~코, px)
    hip_x = (px[:, 23] + px[:, 24]) / 2 / body               # 골반 중심 x를 몸 높이 단위로, (T,)
    height = (py[:, [27, 28]].mean(1) - py[:, 0]) / body     # 몸 높이 변화 = 카메라 쪽 앞뒤 이동, (T,)
    sm = lambda a: np.convolve(pd.Series(a).ffill().bfill().to_numpy(), np.ones(7) / 7, "same")   # 결측 채우고 7프레임 평균
    hip_x, height = sm(hip_x), sm(height)                    # 각각 (T,)
    dt = np.gradient(t)                                      # 프레임 간격(초), (T,)
    v = np.hypot(np.gradient(hip_x) / dt, np.gradient(height) / dt)   # 이동 속도, (T,)
    return v > SPEED_TH                                      # (T,) bool


def predict_windows(kp, t, model):
    """1초 윈도우를 0.2초씩 밀며 클래스 확률을 구한다. return: 중심 시각 (N,), 확률 (N, 3)"""
    centers = np.arange(WIN / 2, t[-1] - WIN / 2, STRIDE)   # 윈도우 중심 시각들, (N,)
    X, ok = [], []
    for c in centers:
        x = resample_segment(kp, t, c - WIN / 2, c + WIN / 2)   # 학습과 같은 30프레임 리샘플링, (30, 99) 또는 None
        ok.append(x is not None)                             # 결측 30% 초과 윈도우는 예측하지 않음
        X.append(rotate_segment(x) if x is not None else np.zeros((30, 99), np.float32))   # 학습과 같은 몸통 회전
    X = torch.tensor(np.stack(X))                            # (N, 30, 99)
    with torch.no_grad():
        P = torch.softmax(model(X), dim=1).numpy()           # (N, 3) 행마다 합 1
    P[~np.array(ok)] = np.nan                                # 사람이 안 잡힌 윈도우는 비워 둠
    Ps = pd.DataFrame(P).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy()   # 이웃 3개 평균, (N, 3)
    return centers, Ps


def main():
    names = sorted(json.load(open(ROOT / "data" / DATA / "labels.json", encoding="utf-8")).items(), key=lambda kv: kv[1])
    names = [n for n, _ in names]                            # 번호 순서의 클래스 이름 ['hop', 'running', 'side']
    model = ActionMLP(num_classes=len(names))
    model.load_state_dict(torch.load(CKPT, map_location="cpu")); model.eval()

    video_path = ROOT / "data" / "raw_videos" / VIDEO
    print("키포인트 추출 중 (처음 한 번만, 몇 분 걸림)...")
    kp, img, t, fps = extract(video_path, VIDEO in MIRROR_VIDEOS)   # (T, 33, 3), (T, 33, 2), (T,)
    cap = cv2.VideoCapture(str(video_path)); cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    ok, f0 = cap.read(); H0, W0 = f0.shape[:2]; cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # 원본 크기
    W, H = int(W0 * OUT_H / H0) // 2 * 2, OUT_H             # 저장 크기 (짝수로 맞춤)

    centers, P = predict_windows(kp, t, model)               # (N,), (N, 3)
    mv = moving_per_frame(img, t, W0, H0)                    # (T,)
    move_frac = np.array([mv[(t >= c - WIN / 2) & (t <= c + WIN / 2)].mean() for c in centers])   # 윈도우별 움직임 비율, (N,)

    seg = pd.read_csv(ROOT / "data" / "segments.csv")        # 정답 구간 (있으면 화면에 함께 표시)
    seg = seg[seg["video"] == VIDEO]
    def gt_at(x):                                            # 시각 x가 라벨 구간 안이면 그 라벨
        r = seg[(seg.start_sec <= x) & (x <= seg.end_sec)]
        return r.iloc[0]["label"] if len(r) else None
    inside_mv = [move_frac[i] for i, c in enumerate(centers) if gt_at(c)]   # 기준값 점검용 출력
    outside_mv = [move_frac[i] for i, c in enumerate(centers) if not gt_at(c)]
    if len(seg):
        print(f"움직임 비율 중앙값: 라벨 구간 안 {np.median(inside_mv):.2f} / 밖 {np.median(outside_mv):.2f} (기준 {MOVE_TH})")

    def state(i):                                            # 윈도우 i를 화면에 어떻게 표시할지
        if np.isnan(P[i]).any() or move_frac[i] < MOVE_TH:
            return "-", GRAY                                 # 사람 없음 또는 정지
        k = int(np.nanargmax(P[i])); name = names[k]
        return (name, COLORS[name]) if P[i, k] >= CONF_TH else (name + "?", GRAY)

    # 아래쪽 타임라인 그림 (영상 전체): 위 줄 = 예측, 아래 줄 = 정답
    TL = np.full((44, W, 3), 30, np.uint8)                   # (44, W, 3) 어두운 배경
    for x in range(W):
        sec = x / W * t[-1]                                  # 이 가로 위치의 시각
        i = int(np.argmin(np.abs(centers - sec)))
        TL[4:20, x] = state(i)[1]                            # 예측 색
        g = gt_at(sec)
        if g: TL[24:40, x] = COLORS[g]                       # 정답 색 (구간 밖은 비움)

    tmp = OUT_DIR / f"demo_{Path(VIDEO).stem}_tmp.mp4"
    out = OUT_DIR / f"demo_{Path(VIDEO).stem}.mp4"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    conn = mp.solutions.pose.POSE_CONNECTIONS                # 스켈레톤 연결선
    n_ok = n_in = 0                                          # 라벨 구간 안 프레임 중 맞힌 수 (화면 표시와 별개 점검용)
    for fi in range(len(t)):
        ok, frame = cap.read()
        if not ok:
            break
        if VIDEO in MIRROR_VIDEOS:                           # 추출과 같은 화면(반전)으로 보여줌
            frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (W, H))
        if np.isfinite(img[fi]).all():                       # 스켈레톤 그리기
            pts = (img[fi] * [W, H]).astype(int)             # (33, 2) 픽셀 좌표
            for a, b in conn:
                if a > 10 and b > 10:                        # 얼굴 점(0~10)은 빼고 몸만
                    cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 2)
        i = int(np.argmin(np.abs(centers - t[fi])))          # 지금 시각에 가장 가까운 윈도우
        label, color = state(i)
        g = gt_at(t[fi])
        if g:                                                # 라벨 구간 안: 빨간 테두리 + 정답
            cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 10)
            n_in += 1; n_ok += label == g
        cv2.rectangle(frame, (0, 0), (W, 150), (0, 0, 0), -1)   # 위쪽 글자 배경
        cv2.putText(frame, label.upper(), (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 4)
        for k, n in enumerate(names):                        # 클래스별 확률 막대
            p = 0.0 if np.isnan(P[i, k]) else float(P[i, k])
            y = 85 + k * 20
            cv2.putText(frame, n[:4], (15, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.rectangle(frame, (65, y), (65 + int(p * 180), y + 14), COLORS[n], -1)
            cv2.putText(frame, f"{p:.2f}", (250, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if g:                                                # 정답과 맞음/틀림
            mark, mc = ("O", (60, 200, 60)) if label == g else ("X", (0, 0, 255))
            cv2.putText(frame, f"GT: {g.upper()}  {mark}", (W - 230, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, mc, 2)
        frame[H - 60:H - 16] = TL                            # 타임라인 붙이기
        cx = int(t[fi] / t[-1] * (W - 1))                    # 지금 위치 표시선
        cv2.line(frame, (cx, H - 64), (cx, H - 12), (255, 255, 255), 2)
        cv2.putText(frame, f"pred / GT   t={t[fi]:5.1f}s", (10, H - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(frame)
    writer.release(); cap.release()
    if n_in:
        print(f"라벨 구간 안 프레임 중 화면 라벨이 정답과 같은 비율: {n_ok / n_in:.2f}")

    ff = glob.glob(str(Path.home() / "AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe"))
    if ff:                                                   # 어디서나 재생되도록 H.264로 다시 인코딩
        subprocess.run([ff[0], "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
        tmp.unlink()
    else:                                                    # ffmpeg가 없으면 mp4v 그대로 저장
        tmp.replace(out)
    print("저장:", out)


if __name__ == "__main__":
    main()
