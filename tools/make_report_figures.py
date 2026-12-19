# tools/make_report_figures.py
# [12/20 추가] 보고서용 그림 4장을 results/에 저장한다 (실험·시드별 체크포인트와 로그에서 다시 계산)
# 실행: python tools/make_report_figures.py
#   fig1_exp01-05_accuracy.png               검증·테스트 정확도 (3시드 평균 + 시드별 점)
#   fig2_exp01-05_val_hop_by_direction.png   검증 hop의 방향별 정답률 (back / back_left)
#   fig3_exp01-05_test_false_hop_by_side.png 테스트 hop 오예측 비율 (왼쪽 / 오른쪽 이동)
#   fig4_exp05_learning_curve.png            exp05 학습 곡선 (손실, 정확도)

from pathlib import Path
import re
import sys
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")                                        # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent                # 프로젝트 루트
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP                           # 학습 때와 같은 모델 구조
RES = ROOT / "results"

EXPS = ["exp01", "exp02", "exp03", "exp04", "exp05"]         # 비교할 실험
SEEDS = [42, 0, 1]                                           # 결과를 보기 전에 정한 시드
DATA = {"exp01": "dataset", "exp02": "dataset", "exp03": "dataset",   # exp03까지는 회전 없는 데이터
        "exp04": "dataset_rot", "exp05": "dataset_rot"}               # exp04부터 몸통 회전 데이터
XLAB = ["exp01\n베이스라인", "exp02\n+클래스 가중치", "exp03\n+hop 영상", "exp04\n+몸통 회전", "exp05\n+학습 영상 4개"]

# 색: dataviz 기본 팔레트의 범주형 1·2번 (색약 구분 검증된 순서), 글자는 회색 계열 텍스트 색
C1, C2 = "#257de0", "#f47230"                                # 시리즈 1 파랑, 시리즈 2 주황
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"            # 본문 글자, 보조 글자, 격자선
plt.rcParams.update({
    "font.family": "Malgun Gothic",                          # 한글 표시용 (윈도우 기본 글꼴)
    "axes.unicode_minus": False,                             # 맑은 고딕에서 마이너스 기호 깨짐 방지
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,    # 위·오른쪽 테두리 없애기
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def val_predictions(exp, seed):
    """검증 62구간의 예측 라벨. return: meta DataFrame (+ pred 열)"""
    d = ROOT / "data" / DATA[exp]
    names = [n for n, _ in sorted(json.load(open(d / "labels.json", encoding="utf-8")).items(), key=lambda kv: kv[1])]
    model = ActionMLP(num_classes=len(names))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{exp}_s{seed}.pth", map_location="cpu")); model.eval()
    X = torch.tensor(np.load(d / "X_val.npy"))               # (62, 30, 99)
    with torch.no_grad():
        pred = model(X).argmax(1).numpy()                    # (62, 3) -> (62,)
    meta = pd.read_csv(d / "meta_val.csv")
    meta["pred"] = [names[p] for p in pred]
    return meta


def side_of(direction):
    """이동 방향을 왼쪽 계열 / 오른쪽 계열 / 앞뒤로 묶음"""
    d = str(direction)
    return "left" if "left" in d else ("right" if "right" in d else "front/back")


def bar_labels(ax, bars, vals, tops=None, fmt="{:.2f}"):
    """막대 위에 평균값을 적음 (글자는 텍스트 색, 막대 색 아님). tops: 글자를 놓을 높이(시드 점 위)"""
    tops = vals if tops is None else tops
    for b, v, top in zip(bars, vals, tops):
        ax.text(b.get_x() + b.get_width() / 2, top + 0.015, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=INK)


# ---------------- fig1: 검증·테스트 정확도 ----------------
summ = pd.read_csv(RES / "summary.csv")
summ["e"], summ["seed"] = summ.exp.str[:5], summ.exp.str.extract(r"_s(\d+)")[0]   # 실험 이름, 시드
summ = summ[summ.seed.notna()]                               # 시드 없는 옛 기록(exp01 단일 실행)은 제외
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(EXPS)); w = 0.36                           # 막대 위치와 폭
for k, (col, color, name) in enumerate([("val_acc", C1, "검증 (62구간)"), ("test_acc", C2, "테스트 (23구간)")]):
    m = [summ[summ.e == e][col].mean() for e in EXPS]        # 3시드 평균, (5,)
    bars = ax.bar(x + (k - 0.5) * w, m, w - 0.03, color=color, label=name)   # 0.03 = 막대 사이 틈
    bar_labels(ax, bars, m, tops=[summ[summ.e == e][col].max() for e in EXPS])   # 시드 점과 겹치지 않게 최댓값 위에
    for i, e in enumerate(EXPS):                             # 시드별 값은 점으로 (평균만 보면 흩어짐이 안 보임)
        v = summ[summ.e == e][col].to_numpy()
        ax.scatter(np.full(len(v), x[i] + (k - 0.5) * w), v, s=14, color=INK, zorder=3, linewidths=0)
ax.set_xticks(x); ax.set_xticklabels(XLAB); ax.set_ylim(0, 1.0); ax.set_ylabel("정확도")
ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("실험별 정확도 (막대 = 3시드 평균, 점 = 시드별)", loc="left", fontsize=11)
fig.text(0.01, -0.07, "테스트는 23구간이라 1구간 = 4.3%p. 시드 3개가 같은 값이면 점이 겹쳐 하나로 보임", fontsize=8, color=INK2)
fig.savefig(RES / "fig1_exp01-05_accuracy.png"); plt.close(fig)

# ---------------- fig2: 검증 hop의 방향별 정답률 ----------------
rows = []
for e in EXPS:
    for s in SEEDS:
        m = val_predictions(e, s)
        h = m[m.label == "hop"]                              # 검증 hop 14구간
        for d, g in h.groupby("direction"):
            rows.append((e, s, d, (g.pred == "hop").mean(), len(g)))
hop = pd.DataFrame(rows, columns=["e", "seed", "dir", "recall", "n"])
fig, ax = plt.subplots(figsize=(8, 4.2))
for d, color, name in [("back", C1, "back (뒤로, 6구간): exp04까지 학습 hop에 없던 방향"), ("back_left", C2, "back_left (뒤-왼쪽, 8구간): 학습 hop에 있던 방향")]:
    g = hop[hop.dir == d]
    mean = [g[g.e == e].recall.mean() for e in EXPS]         # 3시드 평균, (5,)
    ax.plot(x, mean, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2, label=name)
    for i, v in enumerate(mean):                             # 값 표시 (점 5개뿐이라 전부 표시)
        if d == "back_left" and v == 0:                      # exp01은 두 선이 같은 점(0%) → back 쪽 글자 하나만
            continue
        ax.text(x[i], v + (0.05 if d == "back" else -0.09), f"{v:.0%}", ha="center", fontsize=8.5, color=INK)
ax.axvspan(2.5, 4.5, color="#f2f2f2", zorder=0)              # 회전을 적용한 실험 구간 표시
ax.text(3.5, 0.03, "몸통 회전 적용", ha="center", fontsize=8.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(XLAB); ax.set_ylim(-0.05, 1.12); ax.set_ylabel("hop 정답률 (recall)")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
ax.set_title("검증 hop의 방향별 정답률 (3시드 평균)", loc="left", fontsize=11)
fig.savefig(RES / "fig2_exp01-05_val_hop_by_direction.png"); plt.close(fig)

# ---------------- fig3: 테스트 hop 오예측 비율 (왼쪽 / 오른쪽 이동) ----------------
rows = []
for e in EXPS:
    for s in SEEDS:
        t = pd.read_csv(RES / f"{e}_s{s}_test_predictions.csv")   # 열 이름으로 읽음 (exp05부터 combo 열이 있음)
        t = t[t.label != "hop"].copy()                       # hop이 아닌 22구간
        t["side"] = t.direction.map(side_of)
        for sd, g in t.groupby("side"):
            rows.append((e, s, sd, (g.pred == "hop").mean(), len(g)))
fh = pd.DataFrame(rows, columns=["e", "seed", "side", "rate", "n"])
fig, ax = plt.subplots(figsize=(8, 4.2))
for k, (sd, color, name) in enumerate([("left", C1, "왼쪽 계열 이동 (11구간)"), ("right", C2, "오른쪽 계열 이동 (11구간)")]):
    g = fh[fh.side == sd]
    m = [g[g.e == e].rate.mean() for e in EXPS]              # 3시드 평균, (5,)
    bars = ax.bar(x + (k - 0.5) * w, m, w - 0.03, color=color, label=name)
    bar_labels(ax, bars, m)
ax.set_xticks(x); ax.set_xticklabels(XLAB); ax.set_ylim(0, 0.5); ax.set_ylabel("hop으로 잘못 예측한 비율")
ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("테스트: hop이 아닌 구간을 hop으로 예측한 비율 (3시드 평균)", loc="left", fontsize=11)
fig.text(0.01, -0.07, "학습 hop은 모두 left·back_left·back 방향(오른쪽 hop 없음). 왼쪽 3구간은 exp03~05 모두 hop으로 예측", fontsize=8, color=INK2)
fig.savefig(RES / "fig3_exp01-05_test_false_hop_by_side.png"); plt.close(fig)

# ---------------- fig4: exp05 학습 곡선 ----------------
pat = re.compile(r"Epoch (\d+)/\d+ \| Train Loss: ([\d.]+) \| Train Acc: ([\d.]+) \| Val Loss: ([\d.]+) \| Val Acc: ([\d.]+)")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))            # 손실과 정확도는 단위가 달라 두 칸으로 나눔 (축 하나씩)
for s, ls in zip(SEEDS, ["-", "--", ":"]):                   # 시드는 선 모양으로 구분, 색은 학습/검증 구분
    log = np.array([[float(v) for v in m.groups()] for m in pat.finditer((RES / f"exp05_s{s}_train_log.txt").read_text(encoding="utf-8"))])   # (30, 5)
    ep = log[:, 0]
    axes[0].plot(ep, log[:, 1], color=C1, linestyle=ls, linewidth=2, label="학습" if s == 42 else None)   # 범례는 색만 (시드는 제목에 설명)
    axes[0].plot(ep, log[:, 3], color=C2, linestyle=ls, linewidth=2, label="검증" if s == 42 else None)
    axes[1].plot(ep, log[:, 2], color=C1, linestyle=ls, linewidth=2)
    axes[1].plot(ep, log[:, 4], color=C2, linestyle=ls, linewidth=2)
    b = int(np.argmax(log[:, 4]))                            # 검증 정확도가 가장 높은 에폭 = 저장된 체크포인트 (동률이면 처음)
    axes[1].scatter(ep[b], log[b, 4], s=60, color=C2, edgecolors="white", linewidths=2, zorder=3)
axes[0].set_title("손실 (학습 손실은 클래스 가중치 적용)", loc="left", fontsize=10.5); axes[0].set_xlabel("에폭"); axes[0].set_ylabel("손실")
axes[1].set_title("정확도 (큰 점 = 저장한 최고 검증 시점)", loc="left", fontsize=10.5); axes[1].set_xlabel("에폭"); axes[1].set_ylabel("정확도")
axes[1].set_ylim(0.3, 1.02)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.suptitle("exp05 학습 곡선 (시드 42 실선 · 0 파선 · 1 점선)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(RES / "fig4_exp05_learning_curve.png"); plt.close(fig)

print("저장 완료:", *sorted(p.name for p in RES.glob("fig*_exp*.png")), sep="\n  ")
print(hop.groupby(["e", "dir"]).recall.mean().unstack().round(2))   # fig2 수치 확인용
print(fh.groupby(["e", "side"]).rate.mean().unstack().round(2))     # fig3 수치 확인용
