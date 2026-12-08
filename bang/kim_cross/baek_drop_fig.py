"""백승렬 β (원기둥) 확률 접촉 계획 그림 → ../fig/bang_baek_drop.png (팀 PPT 테마).
(a) 첫 충돌 → 두 번째 접촉 변위: 물체만 떨군 100번 (분포) vs 로봇 실제 던지기
(b) 15회 성공 수와 시행당 로봇 롤아웃
(c) 계획 단계 예측 확률 vs 실제 결과
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ppt_theme  # noqa: E402

RUN = HERE / "runs" / "baek_drop"


def main():
    import matplotlib.pyplot as plt
    ppt_theme.apply()
    libs = json.loads((RUN / "library.json").read_text(encoding="utf-8"))
    cal = json.loads((RUN / "calib.json").read_text(encoding="utf-8"))
    test = json.loads((RUN / "test.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))

    ax = axs[0]
    for k, color, label in ((1, ppt_theme.OURS, "H 0.35 m"), (4, ppt_theme.REF, "H 0.25 m")):
        D = []
        for r in libs[k]["drops"]:
            imp = r["impacts"]
            if len(imp) >= 2:
                D.append(np.asarray(imp[1]["c"][:2]) - imp[0]["p"][:2])
        D = 100 * np.array(D)
        ax.plot(D[:, 0], D[:, 1], "o", color=color, alpha=.25, ms=4, mec="none", label=f"Object-only drops ({label})")
        R = []
        for r in cal["rows"]:
            if r["tag"].startswith(f"s{k}_") and len(r["impacts"]) >= 2 and r["impacts"][1]["surface"] == "beige":
                R.append(np.asarray(r["impacts"][1]["p"][:2]) - r["impacts"][0]["p"][:2])
        R = 100 * np.array(R)
        ax.plot(R[:, 0], R[:, 1], "D", color=color, mec="white", ms=8, label=f"Robot throws ({label})")
    ax.axhline(0, color=ppt_theme.BASE, lw=.8)
    ax.axvline(0, color=ppt_theme.BASE, lw=.8)
    ax.set_xlabel("Δx after 1st impact (cm)")
    ax.set_ylabel("Δy after 1st impact (cm)")
    ax.set_title("Bounce of a cylinder: distribution from drops", pad=10)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_xlim(-22, 6)
    ax.set_ylim(-4, 14)

    ax = axs[1]
    names = ["Analytic\n(ABC)", "Rollout search\n(Kim)", "CEM\n(Baek)", "Analytic +\ncontact prob.\n(ours)"]
    k_ours = sum(r["success"] for r in test)
    vals = [0, 0, 8, k_ours]
    cost = ["0 rollouts", "48 rollouts", "48 rollouts", f"1 + {len(cal['rows']) / len(test):.1f} shared"]
    bars = ax.bar(names, vals, color=[ppt_theme.BASE, ppt_theme.REF, ppt_theme.BASE_DARK, ppt_theme.OURS], width=.62)
    for b, v, c in zip(bars, vals, cost):
        ax.annotate(f"{v}/15", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=11, fontweight="bold", color=ppt_theme.TEXT)
    ax.set_xticks(range(4), [n + "\n[" + c + "]" for n, c in zip(names, cost)], fontsize=9)
    ax.set_ylim(0, 16.5)
    ax.set_ylabel("Successes (of 15)  ·  [robot rollouts / trial]")
    ax.set_title("Task 2 β (cylinder) in Baek's twin", pad=10)

    ax = axs[2]
    P = np.array([r["P_verify"] for r in test])
    S = np.array([r["success"] for r in test])
    rng = np.random.default_rng(0)
    for s, color, lab in ((1, ppt_theme.OURS, "success"), (0, ppt_theme.BASE_DARK, "failure")):
        m = S == s
        ax.plot(P[m], s + rng.uniform(-.08, .08, m.sum()), "o", color=color, ms=8, label=lab)
    ax.set_yticks([0, 1], ["failure", "success"])
    ax.set_ylim(-.4, 1.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted P(basket) before execution")
    ax.set_title(f"Prediction: mean P {P.mean():.2f} vs actual {S.mean():.2f}", pad=10)
    ax.grid(axis="x", color="#E3E3E3")
    out = HERE.parent / "fig" / "bang_baek_drop.png"
    ppt_theme.save(fig, out)
    print(out)


if __name__ == "__main__":
    main()
