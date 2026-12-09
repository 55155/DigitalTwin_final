"""원기둥(백승렬 β)으로 방법 3단계를 한 줄로 → ../fig/method_cyl.png
① 해석식: 놓는 점 → 포물선 → 첫 충돌 (물체만 100번 떨군 실제 첫 충돌과 비교)
② Δ: 첫 충돌 뒤 두 번째 접촉까지의 변위 분포 (bang_baek_drop.png 의 (a) 패널: 물체만 vs 로봇 던지기)
③ 계획: 예측 P vs 실제 결과 (bang_baek_drop.png 의 (c) 패널)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import ppt_theme  # noqa: E402

G = 9.81


def panel1(path, k=1):
    import matplotlib.pyplot as plt
    ppt_theme.apply()
    lib = json.loads((HERE / "runs" / "baek_drop" / "library.json").read_text(encoding="utf-8"))[k]
    y0, z0 = lib["target"][1], lib["target"][2]
    nf = lib["nominal_first"]
    y1, t1 = nf["xy"][1], nf["t"]
    vy = (y1 - y0) / t1
    first = np.array([d["impacts"][0]["p"] for d in lib["drops"]])
    second = np.array([d["impacts"][1]["c"] for d in lib["drops"] if len(d["impacts"]) > 1])
    err = np.linalg.norm(first[:, :2] - np.array(nf["xy"]), axis=1).mean()
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    t = np.linspace(0, t1, 60)
    z1 = first[:, 2].mean()
    vz = (z1 - z0 + 0.5 * G * t1 ** 2) / t1
    ax.plot(100 * (y0 + vy * t), 100 * (z0 + vz * t - 0.5 * G * t ** 2), "--", color=ppt_theme.OURS, lw=2.5,
            label="formula: parabola")
    ax.plot(100 * y0, 100 * z0, "o", color="black", ms=9)
    ax.annotate("release", (100 * y0, 100 * z0), xytext=(8, 4), textcoords="offset points", fontsize=12)
    ax.plot(100 * first[:, 1], 100 * first[:, 2], "o", color=ppt_theme.REF, ms=5, alpha=.5,
            label=f"100 drops: real 1st hit ({100 * err:.1f} cm off)")
    ax.plot(100 * y1, 100 * z1, "X", color=ppt_theme.OURS, ms=15, mec="white", label="formula: 1st hit")
    ax.plot(100 * second[:, 1], np.zeros(len(second)), "|", color="#2E75B6", ms=18, alpha=.5,
            label="after the bounce: spread → Δ")
    ax.set_xlabel("travel direction y (cm)")
    ax.set_ylabel("height z (cm)")
    ax.set_ylim(-3, 40)
    ax.set_title("1 · Formula gets the 1st hit", color=ppt_theme.OURS, fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p1 = ROOT / "fig" / "method_cyl_1.png"
    panel1(p1)
    src = Image.open(ROOT / "fig" / "bang_baek_drop.png")
    W, H = src.size
    a = src.crop((0, 0, int(W * 0.35), H))
    c = src.crop((int(W * 0.665), 0, W, H))
    from PIL import ImageDraw, ImageFont
    f = ImageFont.truetype("arialbd.ttf", 34)
    for im, title in ((a, "2 · Drops alone ≈ robot throws: Δ cloud"), (c, "3 · Count in basket → P; robot result")):
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, im.width, 62), fill="white")
        d.text((110 if im is a else 60, 12), title, fill=(139, 35, 35), font=f)
    one = Image.open(p1)
    one = one.resize((int(one.width * H / one.height), H), Image.LANCZOS)
    out = Image.new("RGB", (one.width + a.width + c.width + 60, H), "white")
    x = 0
    for im in (one, a, c):
        out.paste(im, (x, 0))
        x += im.width + 30
    out.save(ROOT / "fig" / "method_cyl.png")
    print(out.size)


if __name__ == "__main__":
    main()
