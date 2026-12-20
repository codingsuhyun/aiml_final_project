# scripts/p1_create_raw_keypoints.py
# [12/16 수정] 유튜브 다운로드(pytubefix) 대신, data/raw_videos의 로컬 MP4에서
# data/segments.csv에 적힌 구간(앞뒤 여유 1초 포함)만 MediaPipe 3D 키포인트를 추출한다.
# 실행: python scripts/p1_create_raw_keypoints.py          (이미 추출한 영상은 건너뜀)
#       python scripts/p1_create_raw_keypoints.py --force  (전부 다시 추출)

import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")     # 학습·검증 영상 키포인트
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")        # 테스트 영상 키포인트 (README 4절 데이터)
SEGMENTS_CSV = os.path.join(ROOT, "data", "segments.csv")          # [추가] 구간 라벨 파일

MARGIN = 1.0      # [추가] 구간 앞뒤로 더 추출할 시간(초). 추적이 안정될 시간을 주기 위함

# [12/19 추가] 거울모드(좌우반전)로 올라온 영상: 그대로 보면 왼손잡이 스텝이므로
# 프레임을 좌우로 뒤집어 오른손잡이 기준으로 되돌린 뒤 MediaPipe에 넣는다 (다른 영상과 기준을 맞추기 위함)
MIRROR_VIDEOS = {"yt_jeyuk_01.mp4"}

os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
os.makedirs(RAW_TEST_DIR, exist_ok=True)

mp_pose = mp.solutions.pose


def new_pose_model():
    # [수정] 구간마다 새 모델을 만들기 위해 함수로 감쌈. 설정값은 베이스라인과 동일
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def merge_windows(segs, margin):
    # [추가] 구간들에 여유를 붙이고, 겹치는 구간은 하나로 합친다
    wins = sorted((max(0.0, s - margin), e + margin) for s, e in segs)   # (시작, 끝) 초 단위
    merged = [list(wins[0])]
    for s, e in wins[1:]:
        if s <= merged[-1][1]:                       # 앞 구간과 겹치면
            merged[-1][1] = max(merged[-1][1], e)    # 끝을 늘려서 합침
        else:
            merged.append([s, e])                    # 안 겹치면 새 구간
    return merged


def extract_3d_keypoints(video_path, windows, out_path, mirror=False):   # [12/19 수정] mirror: 좌우반전 여부
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)        # [추가] 휴대폰 세로 영상의 회전 정보 적용
    fps = cap.get(cv2.CAP_PROP_FPS)                  # [추가] 영상마다 fps가 다름 (30 / 60)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # [추가] 추출할 프레임 번호 범위로 변환: 초 × fps
    ranges = [(int(s * fps), int(np.ceil(e * fps))) for s, e in windows]

    kp_list, vis_list, t_list = [], [], []           # 프레임별 결과를 모을 리스트
    frame_idx = 0                                    # 지금 읽을 프레임 번호
    for f0, f1 in ranges:
        while frame_idx < f0:                        # [추가] 구간 전 프레임은 grab()으로 건너뜀 (디코딩 최소화)
            if not cap.grab():
                break
            frame_idx += 1
        pose_model = new_pose_model()                # [추가] 구간마다 추적 상태 초기화
        while frame_idx <= f1:
            ret, frame = cap.read()
            if not ret:                              # 영상 끝
                break
            if mirror:                               # [12/19 추가] 거울모드 영상이면 좌우 반전 (가로축 기준 뒤집기)
                frame = cv2.flip(frame, 1)           # (H, W, 3) -> (H, W, 3), 크기는 그대로
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)

            kp = np.full((33, 3), np.nan, dtype=np.float32)   # [수정] 검출 실패 시 NaN으로 자리 유지
            vis = np.zeros(33, dtype=np.float32)
            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    kp[i] = (lm.x, -lm.y, lm.z)      # 베이스라인과 같이 y 뒤집기 (미터 단위, 골반 중심 원점)
                    vis[i] = lm.visibility
            kp_list.append(kp)                       # (33, 3)
            vis_list.append(vis)                     # (33,)
            t_list.append(frame_idx / fps)           # [추가] 이 프레임의 시간(초)
            frame_idx += 1
        pose_model.close()
    cap.release()

    kp_arr = np.stack(kp_list)                       # (T, 33, 3)  T = 추출한 프레임 수
    vis_arr = np.stack(vis_list)                     # (T, 33)
    t_arr = np.array(t_list, dtype=np.float64)       # (T,)
    # [수정] 긴 표(DataFrame) 대신 배열로 저장. p2에서 시간으로 구간을 바로 잘라 쓰기 위함
    np.savez(out_path, kp=kp_arr, vis=vis_arr, t=t_arr, fps=fps)
    miss = np.isnan(kp_arr[:, 0, 0]).mean() * 100    # 검출 실패 비율(%)
    print(f"📌 Saved {out_path}  frames={len(t_arr)}/{total_frames}  fps={fps:.2f}  missing={miss:.1f}%")


def main():
    force = "--force" in sys.argv                                    # [추가] 다시 추출 옵션
    seg = pd.read_csv(SEGMENTS_CSV)                                  # [추가] 구간 목록 읽기
    for video, g in seg.groupby("video"):                           # 영상 하나씩
        name = os.path.splitext(video)[0]                            # 확장자 뺀 이름
        out_dir = RAW_TEST_DIR if (g["split"] == "test").all() else RAW_KEYPOINT_DIR   # 테스트는 따로 저장
        out_path = os.path.join(out_dir, f"{name}.npz")
        if os.path.exists(out_path) and not force:
            print(f"[skip] {out_path} (이미 있음)")
            continue
        windows = merge_windows(zip(g["start_sec"], g["end_sec"]), MARGIN)
        mirror = video in MIRROR_VIDEOS                              # [12/19 추가]
        print(f"🎬 {video}: 구간 {len(g)}개 → 추출 범위 {len(windows)}개" + ("  (좌우반전)" if mirror else ""))
        extract_3d_keypoints(os.path.join(RAW_VIDEO_DIR, video), windows, out_path, mirror)


if __name__ == "__main__":
    main()
