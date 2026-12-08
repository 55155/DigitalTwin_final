"""A4 10 mm 체커보드 PDF. 실제 크기(100%)로 인쇄한다."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

W, H = 210.0, 297.0          # A4 [mm]
SQ, NX, NY = 10.0, 18, 27    # 18x27 칸 = 180x270 mm, 안쪽 코너 17x26 (짝·홀이라 방향 구분됨)
x0, y0 = (W - NX * SQ) / 2, (H - NY * SQ) / 2

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
for i in range(NX):
    for j in range(NY):
        if (i + j) % 2 == 0:
            ax.add_patch(Rectangle((x0 + i * SQ, y0 + j * SQ), SQ, SQ, color="black", lw=0))
ax.text(W / 2, y0 / 2, f"{SQ:.0f} mm squares, {NX}x{NY} (inner corners {NX - 1}x{NY - 1}). "
        f"Print at 100% (actual size). Check: {NX} squares = {NX * SQ:.0f} mm",
        ha="center", va="center", fontsize=7)
out = __file__.replace("make_checkerboard.py", "checkerboard_10mm_A4")
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=100)
print(out)
