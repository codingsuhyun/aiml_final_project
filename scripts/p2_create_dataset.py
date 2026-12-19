# scripts/p2_create_dataset.py
# [12/16 수정] 슬라이딩 윈도우 대신 "구간 리샘플링":
#   data/segments.csv의 구간(스텝 1회) 하나 → 시간축 30등분 선형 보간 → 샘플 하나 (30, 99)
#   split(train/val/test)은 segments.csv의 split 열을 그대로 쓴다 (영상 단위로 미리 정해 둠)
# 실행: python scripts/p2_create_dataset.py   (p1을 먼저 실행해야 함)

from pathlib import Path
import argparse                                              # [12/19 추가] --rotate 옵션
import json
import pandas as pd
import numpy as np

# [12/19 추가] exp05: --rotate를 주면 구간마다 몸통 방향을 정면으로 돌려 data/dataset_rot/에 저장
parser = argparse.ArgumentParser()
parser.add_argument("--rotate", action="store_true", help="구간 평균 골반 방향(yaw)을 0으로 회전")
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent.parent
KEYPOINT_DIRS = [ROOT / "data" / "raw_keypoints", ROOT / "data" / "test_keypoints"]   # p1 결과 위치
SEGMENTS_CSV = ROOT / "data" / "segments.csv"                 # [추가] 구간 라벨 파일
OUTPUT_DIR = ROOT / "data" / ("dataset_rot" if args.rotate else "dataset")   # [12/19 수정] 회전 여부에 따라 폴더 분리

SEQ_LENGTH = 30           # 구간 하나를 몇 프레임으로 맞출지 (베이스라인과 같은 30)
MAX_MISSING = 0.30        # [추가] 구간 안 검출 실패 프레임이 30%를 넘으면 그 구간은 제외
# [삭제] STRIDE, VAL_RATIO, SEED: 슬라이딩 윈도우와 무작위 영상 분할을 쓰지 않으므로 필요 없음

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_keypoints(name):
    """[수정] p1이 저장한 배열을 읽는다. kp: (T, 33, 3), t: (T,) 초 단위"""
    for d in KEYPOINT_DIRS:
        path = d / f"{name}.npz"
        if path.exists():
            data = np.load(path)
            return data["kp"], data["t"]
    raise FileNotFoundError(f"키포인트 파일 없음: {name}.npz (p1을 먼저 실행)")


def resample_segment(kp, t, start, end):
    """
    [추가] 구간 [start, end]초를 SEQ_LENGTH개 시각으로 나눠 선형 보간한다.
    kp: (T, 33, 3), t: (T,)
    return: (SEQ_LENGTH, 99) 또는 None(결측이 너무 많을 때)
    """
    in_seg = (t >= start) & (t <= end)                       # 구간 안 프레임 표시, (T,)
    seg_kp = kp[in_seg]                                      # (n, 33, 3)  n = 구간 안 프레임 수
    seg_t = t[in_seg]                                        # (n,)
    ok = np.isfinite(seg_kp).all(axis=(1, 2))                # 검출 성공 프레임, (n,)
    if len(seg_t) == 0 or (1 - ok.mean()) > MAX_MISSING:     # 결측이 30% 초과면 제외
        return None
    seg_kp, seg_t = seg_kp[ok], seg_t[ok]                    # NaN 프레임은 빼고 남은 프레임만 사용

    new_t = np.linspace(start, end, SEQ_LENGTH)              # 구간을 30등분한 시각, (30,)
    flat = seg_kp.reshape(len(seg_t), 99)                    # (n, 33, 3) -> (n, 99)
    # 좌표 99개 각각에 대해, 30개 시각의 값을 앞뒤 실제 프레임 사이 비율로 계산
    out = np.stack([np.interp(new_t, seg_t, flat[:, j]) for j in range(99)], axis=1)   # (30, 99)
    return out.astype(np.float32)


def segment_yaw(x):
    """
    [12/19 추가] 구간의 평균 골반 방향(yaw, 라디안). 카메라를 정면으로 보면 0.
    x: (30, 99)
    """
    kp = x.reshape(SEQ_LENGTH, 33, 3)                        # (30, 99) -> (30, 33, 3)
    h = kp[:, 23] - kp[:, 24]                                # 골반선 = 왼골반 - 오른골반, (30, 3)
    yaw = np.arctan2(h[:, 2], h[:, 0])                       # x-z 평면(수평면)에서의 각도, (30,)
    # 원형 평균: 각도를 단위벡터로 바꿔 평균 → ±180° 경계에서 평균이 0°로 깨지는 것을 막음
    return np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean())   # 스칼라


def rotate_segment(x):
    """
    [12/19 추가] exp05 ②안: 구간 하나를 평균 yaw만큼 세로축(y) 둘레로 한 번 회전한다.
    → 카메라 기준 몸 방향(정면/사선/뒤돌아섬)은 지우고, 구간 안에서 몸이 도는 정도는 남긴다.
    x: (30, 99) -> return: (30, 99)
    """
    a = segment_yaw(x)                                       # 이 구간의 평균 골반 방향
    c, s = np.cos(a), np.sin(a)
    kp = x.reshape(SEQ_LENGTH, 33, 3).copy()                 # (30, 99) -> (30, 33, 3)
    X, Z = kp[..., 0].copy(), kp[..., 2].copy()              # 수평면 좌표, 각각 (30, 33)
    kp[..., 0] = X * c + Z * s                               # 각도 a인 벡터를 0°로 보내는 회전
    kp[..., 2] = -X * s + Z * c                              # y(높이)는 건드리지 않음
    return kp.reshape(SEQ_LENGTH, 99).astype(np.float32)     # (30, 33, 3) -> (30, 99)


def build_dataset():
    seg = pd.read_csv(SEGMENTS_CSV)

    # [추가] 누수 검사: 한 영상이 두 split에 걸쳐 있으면 중단
    n_split = seg.groupby("video")["split"].nunique()
    if (n_split > 1).any():
        raise RuntimeError(f"한 영상이 여러 split에 있음: {list(n_split[n_split > 1].index)}")

    # 라벨 번호: 베이스라인처럼 클래스 이름 알파벳순 → hop=0, running=1, side=2
    labels = {name: i for i, name in enumerate(sorted(seg["label"].unique()))}

    data = {s: ([], [], []) for s in ["train", "val", "test"]}   # split별 (X, y, 메타정보)
    cache = {}                                                   # 영상별 키포인트를 한 번만 읽기 위함
    skipped = 0
    for _, r in seg.iterrows():
        name = Path(r["video"]).stem                             # "yt_rilla_01.mp4" -> "yt_rilla_01"
        if name not in cache:
            cache[name] = load_raw_keypoints(name)
        kp, t = cache[name]
        x = resample_segment(kp, t, r["start_sec"], r["end_sec"])   # (30, 99) 또는 None
        if x is None:
            skipped += 1
            print(f"  Skipped (결측 많음): {r['video']} {r['start_sec']}~{r['end_sec']}")
            continue
        if args.rotate:                                          # [12/19 추가] exp05일 때만 회전
            x = rotate_segment(x)                                # (30, 99) -> (30, 99)
        X, y, meta = data[r["split"]]
        X.append(x)
        y.append(labels[r["label"]])
        meta.append(r.to_dict())                                 # [추가] 방향별 분석용으로 구간 정보 보관

    for split, (X, y, meta) in data.items():
        X = np.asarray(X, dtype=np.float32)                      # (N, 30, 99)
        y = np.asarray(y, dtype=np.int64)                        # (N,)
        np.save(OUTPUT_DIR / f"X_{split}.npy", X)
        np.save(OUTPUT_DIR / f"y_{split}.npy", y)
        pd.DataFrame(meta).to_csv(OUTPUT_DIR / f"meta_{split}.csv", index=False)   # [추가] 샘플 순서와 같은 구간 목록
        counts = {k: int((y == v).sum()) for k, v in labels.items()}
        print(f"{split:5s} X={X.shape}  y={y.shape}  videos={sorted(set(m['video'] for m in meta))}  {counts}")

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    print(f"\nDataset created!  skipped={skipped}  Labels: {labels}")


if __name__ == "__main__":
    build_dataset()
