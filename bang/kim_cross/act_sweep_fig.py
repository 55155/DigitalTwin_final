"""데모 수 vs 성공 (김선태 환경): ACT(데모 N개) vs 내 방법(보정 실행) → fig/ablation_cost.png, results/act_sweep.json"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
POL = HERE / "external" / "kim_act" / "runs" / "policy"
RUNS = {"act-n10": 10 + 8, "act-n25": 25 + 8, "act-n50": 50 + 8, "act-v2": 200 + 24}   # 로봇 실행 = 학습 + 검증 데모


def collect():
    out = {"act": [], "ours": {}}
    for run, cost in RUNS.items():
        f = POL / run / "eval.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())
        out["act"].append(dict(run=run, demos=cost, **{t: sum(r["success"] for r in rows if r["task"] == t)
                                                        for t in ("block", "ball")}))
    s = json.loads((ROOT / "results" / "kim_env_ours.json").read_text(encoding="utf-8"))["summary"]
    for t in ("block", "ball"):
        out["ours"][t] = dict(success=s[t]["success"], n=s[t]["n"], calib=s[t]["shared_calib_rollouts"])
    (ROOT / "results" / "act_sweep.json").write_text(json.dumps(out, indent=1))
    return out


def figure(d):
    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, (t, name) in zip(axs, (("block", "α  block push"), ("ball", "β  ball throw"))):
        xs = [r["demos"] for r in d["act"]]
        ys = [r[t] for r in d["act"]]
        ax.plot(xs, ys, "o-", color="#7F7F7F", lw=2.2, ms=8, label="ACT (Kim)")
        for x, y in zip(xs, ys):
            ax.annotate(f"{y}/10", (x, y), textcoords="offset points", xytext=(0, -18 if y > 8 else 9),
                        ha="center", fontsize=11, color="#595959")
        o = d["ours"][t]
        ax.plot([o["calib"]], [o["success"]], "*", color="#C00000", ms=20, label="Ours (analytic + Δ)", zorder=5)
        ax.annotate(f"{o['success']}/10", (o["calib"], o["success"]), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=12, color="#C00000", fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks([18, 33, 58, 100, 224])
        ax.set_xticklabels(["18", "33", "58", "100", "224"])
        ax.set_ylim(-0.8, 11.8)
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("robot runs before testing (demos / calibration)")
        ax.grid(alpha=.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("success (out of 10)")
    axs[0].legend(loc="lower right", frameon=False, fontsize=11)
    fig.tight_layout()
    out = ROOT / "fig" / "ablation_cost.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    d = collect()
    print(json.dumps(d, indent=1))
    figure(d)
