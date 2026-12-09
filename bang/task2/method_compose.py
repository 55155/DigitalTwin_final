"""메서드 한 장 그림: ① 해석식 ② 물체만 여러 번 ③ 표본 세기 ④ 행동마다 P → ../fig/method_onepage.png
입력: method_fig.py 가 만든 ../fig/method_1_formula.png, method_2_drops.png, method_3_count.png, method_4_prob.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

FIG = Path(__file__).resolve().parent.parent / "fig"
sys.path.insert(0, str(FIG.parent))
import ppt_theme  # noqa: E402

ppt_theme.apply()
crop = lambda p: Image.open(FIG / p).crop((430, 170, 1190, 850))
fig = plt.figure(figsize=(14, 6.1))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.35], height_ratios=[1, 1], wspace=.06, hspace=.28)
panels = [
    (gs[0, 0], crop("method_1_formula.png"), "① Formula", "release → parabola → first hit (red)"),
    (gs[0, 1], crop("method_2_drops.png"), "② Object alone, many times",
     "after the hit it scatters (teal) → Δ"),
    (gs[1, 0:2], Image.open(FIG / "method_3_count.png"), "③ Red point + Δ samples → count in the basket",
     None),
    (gs[:, 2], Image.open(FIG / "method_4_prob.png"), "④ Every action gets a P → pick the best", None),
]
for g, im, title, sub in panels:
    ax = fig.add_subplot(g)
    ax.imshow(im)
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=14, pad=4)
    if sub:
        ax.text(0, -.03, sub, transform=ax.transAxes, va="top", fontsize=11.5, color=ppt_theme.TEXT)
fig.savefig(FIG / "method_onepage.png", bbox_inches="tight", dpi=170)
print(FIG / "method_onepage.png")
