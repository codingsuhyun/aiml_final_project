# scripts/p4_evaluate.py
# [12/16 추가] 저장된 최고 성능 모델(checkpoints/best_mlp.pth)로 검증·테스트 정확도와 혼동행렬을 계산한다.
# 실행: python scripts/p4_evaluate.py [실험번호] [체크포인트]     예) python scripts/p4_evaluate.py exp01
#       [12/16 exp02 추가] 체크포인트 지정: python scripts/p4_evaluate.py exp02_s42 checkpoints/exp02_s42.pth
# 결과: results/<실험번호>_confusion_matrix.png, results/<실험번호>_test_predictions.csv

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")                                     # 창 없이 파일로만 저장
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 같은 폴더의 p3를 불러오기 위함
from p3_train_mlp import ActionMLP                        # 학습 때와 같은 모델 구조

ROOT = Path(__file__).resolve().parent.parent
# [12/19 exp05 수정] 세 번째 인자로 데이터 폴더 지정 (예: dataset_rot). 없으면 기존처럼 dataset
DATA_DIR = ROOT / "data" / (sys.argv[3] if len(sys.argv) > 3 else "dataset")
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
if len(sys.argv) > 2:                                     # [12/16 exp02 추가] 두 번째 인자로 체크포인트 지정
    MODEL_PATH = ROOT / sys.argv[2]
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)
EXP = sys.argv[1] if len(sys.argv) > 1 else "exp01"      # 결과 파일 이름 앞에 붙일 실험 번호


def confusion(y_true, y_pred, n):
    """혼동행렬: cm[정답, 예측] = 개수.  (n, n)"""
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main():
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)                              # {"hop":0, "running":1, "side":2}
    names = sorted(labels, key=labels.get)                 # 번호 순서대로 클래스 이름
    model = ActionMLP(num_classes=len(names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()                                           # 평가 모드

    summary = {"exp": EXP, "ckpt": MODEL_PATH.name}         # [12/16 exp02 추가] results/summary.csv에 쌓을 한 줄
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, split in zip(axes, ["val", "test"]):
        X = torch.tensor(np.load(DATA_DIR / f"X_{split}.npy"))     # (N, 30, 99)
        y = np.load(DATA_DIR / f"y_{split}.npy")                   # (N,)
        with torch.no_grad():
            pred = model(X).argmax(dim=1).numpy()                  # (N, 3) -> (N,) 점수가 가장 큰 클래스
        acc = (pred == y).mean()
        cm = confusion(y, pred, len(names))                        # (3, 3)
        print(f"\n[{split}] accuracy = {acc:.3f}  ({(pred == y).sum()}/{len(y)})")
        print("rows=정답, cols=예측", names)
        print(cm)
        # [12/16 exp02 추가] 클래스별 재현율(recall) = 그 클래스 정답 중 맞힌 비율 = 대각선 / 행 합
        recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)     # (3,)  행 합이 0이면 0으로 나누지 않게 1로
        print("클래스별 recall:", dict(zip(names, recall.round(3))))
        print("클래스별 예측 개수:", dict(zip(names, cm.sum(axis=0))))  # 열 합 = 그 클래스로 예측한 개수
        summary[f"{split}_acc"] = round(float(acc), 3)
        for name, r in zip(names, recall):
            summary[f"{split}_recall_{name}"] = round(float(r), 3)

        meta = pd.read_csv(DATA_DIR / f"meta_{split}.csv")          # 샘플 순서와 같은 구간 정보
        meta["pred"] = [names[p] for p in pred]
        meta["correct"] = pred == y
        print("방향별 정확도:")
        print(meta.groupby(["label", "direction"])["correct"].agg(["mean", "count"]).round(2))
        if split == "test":
            meta.to_csv(RESULT_DIR / f"{EXP}_test_predictions.csv", index=False)

        ax.imshow(cm, cmap="Blues")                                # 칸 색 = 개수
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{EXP} {split}  acc={acc:.3f}  (n={len(y)})")
    plt.tight_layout()
    out = RESULT_DIR / f"{EXP}_confusion_matrix.png"
    plt.savefig(out, dpi=120)
    print(f"\n저장: {out}")
    # [12/16 exp02 추가] 실행마다 요약 한 줄을 results/summary.csv 끝에 추가 (시드별 비교용)
    summary_path = RESULT_DIR / "summary.csv"
    row = pd.DataFrame([summary])
    row.to_csv(summary_path, mode="a", header=not summary_path.exists(), index=False)


if __name__ == "__main__":
    main()
