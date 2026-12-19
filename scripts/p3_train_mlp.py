
from pathlib import Path
import json                                   # [12/16 추가] labels.json 읽기용
import argparse                               # [12/16 exp02 추가] 실험 번호·시드·클래스 가중치를 실행 인자로 받기

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def main():
    # [12/16 exp02 추가] 실행 인자. 아무것도 안 주면 exp01과 똑같이 동작 (시드 42, 가중치 없음, best_mlp.pth에 저장)
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default=None)                   # 실험 번호 (예: exp02). 주면 체크포인트를 따로 저장
    parser.add_argument("--seed", type=int, default=42)          # 재현용 시드 (성능 보고 고르지 않음)
    parser.add_argument("--class-weight", action="store_true")   # 켜면 학습 손실에 클래스 가중치 적용
    parser.add_argument("--data", default="dataset")             # [12/19 exp05 추가] data/ 아래 데이터 폴더 (회전본: dataset_rot)
    args = parser.parse_args()
    data_dir = ROOT / "data" / args.data                         # [12/19 exp05 추가] 기본값이면 기존 DATA_DIR과 같음

    torch.manual_seed(args.seed)                                 # 가중치 초기값·배치 섞는 순서를 고정
    # 저장 경로: 실험 번호가 없으면 기존 best_mlp.pth, 있으면 exp02_s42.pth처럼 따로 저장 (베이스라인 보존)
    ckpt_path = MODEL_DIR / ("best_mlp.pth" if args.exp is None else f"{args.exp}_s{args.seed}.pth")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(data_dir / "X_train.npy")                    # [12/19] data_dir 사용
    y_train = np.load(data_dir / "y_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    # [12/16 수정] 클래스 수를 labels.json에서 읽음 (hop/running/side → 3). 기본값 2로 두면 라벨 2(side)에서 에러
    with open(data_dir / "labels.json", encoding="utf-8") as f:
        num_classes = len(json.load(f))
    model = ActionMLP(num_classes=num_classes).to(device)   # 출력층: Linear(64, 3)

    # [12/16 exp02 추가] 클래스 가중치: w_c = N / (K * n_c). 개수가 적은 클래스(hop)를 틀리면 손실을 더 크게
    if args.class_weight:
        counts = np.bincount(y_train, minlength=num_classes)    # (3,) 학습 라벨만 사용 [13, 25, 42] (검증·테스트는 보지 않음)
        weights = len(y_train) / (num_classes * counts)         # (3,) 80/(3*13)=2.05, 80/(3*25)=1.07, 80/(3*42)=0.63
        print("Class weights:", np.round(weights, 3))
        criterion = nn.CrossEntropyLoss(                        # 학습용 손실에만 가중치 적용
            weight=torch.tensor(weights, dtype=torch.float32).to(device)
        )
    else:
        criterion = nn.CrossEntropyLoss()                       # exp01과 동일 (가중치 없음)
    val_criterion = nn.CrossEntropyLoss()                       # 검증 손실은 항상 가중치 없이 → exp01과 같은 기준으로 비교
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = val_criterion(logits, y)          # [12/16 exp02 수정] 검증은 가중치 없는 손실

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                ckpt_path                                # [12/16 exp02 수정] 실험·시드별 경로
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
