# hop 초안용: 구간별 골반 x·y, 몸 높이(코~발목) 시계열 그림
# 실행: python tools/plot_hop.py data/tracks/<이름>_track.npz <그림.png> 시작:끝 [시작:끝 ...]   (초안 검출이 놓친 움직임을 눈으로 찾을 때)
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f, out = sys.argv[1], sys.argv[2]; secs = [tuple(map(float, s.split(":"))) for s in sys.argv[3:]]
a = np.load(f)["data"]; t = a[:, 0]; col = lambda j, c: a[:, 1 + 3 * j + c]   # IDX 0코 1,2손목 3,4골반 5,6발목
hx = (col(3,0)+col(4,0))/2; hy = (col(3,1)+col(4,1))/2; ht = (col(5,1)+col(6,1))/2 - col(0,1)  # 발목 y - 코 y
fig, axs = plt.subplots(len(secs), 1, figsize=(22, 3.2*len(secs)))
for ax, (s, e) in zip(np.atleast_1d(axs), secs):
    m = (t >= s) & (t < e)
    ax.plot(t[m], hx[m], label="hip x"); ax.plot(t[m], hy[m], label="hip y"); ax.plot(t[m], ht[m], label="height")
    ax.set_xticks(np.arange(np.ceil(s), e, 1)); ax.tick_params(labelsize=7); ax.grid(alpha=.3); ax.legend(loc="upper right", fontsize=7)
plt.tight_layout(); plt.savefig(out, dpi=70)
