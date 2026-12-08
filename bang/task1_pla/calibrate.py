"""Task 1 보정·검증. 측정값(ramp_trials.csv, ball_trials.csv) → MuJoCo 파라미터 → 조건별 오차 mean ± std.

12-08 재촬영 영상만 쓴다 (조건마다 3번 이상).
블록 IMG_1215–1218: 보정 = 책 239 mm (5번)·274 mm (4번), 검증 = 210 mm (4번)·309 mm (3번). 파라미터 mu_ramp, mu_floor.
  비교(ablation): MuJoCo 기본값(mu=1, 보정 없음) / 마찰 하나(mu_ramp = mu_floor)로 보정.
공 IMG_1219–1221: 보정 = 1.38 m (5번), 검증 = 1.07 m·0.73 m (각 5번), 낙하마다 잰 놓은 높이로 시뮬레이션. 파라미터 dampratio.
  비교: MuJoCo 기본 접촉(solref 0.02 1).
12-07 영상(1206–1212)은 측정 CSV 에 남겨 두지만 보정·검증에는 쓰지 않는다 (조건당 1–3번).
사용: python calibrate.py → results.json, fig/task1_results.png
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import minimize, minimize_scalar

import twin

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})
BLOCK_CAL = (239, 274)
MU_RAMP_MAX = 0.270   # 210 mm(15.2°)에서도 블록이 미끄러졌다 → 경사판 마찰 < tan 15.2° = 0.272


BLOCK_VIDEOS = ("IMG_1215", "IMG_1216", "IMG_1217", "IMG_1218")      # 12-08 재촬영: 높이마다 3–5번
BALL_GROUPS = {"IMG_1219": ("높음 1.38 m", "cal"), "IMG_1220": ("중간 1.07 m", "val"), "IMG_1221": ("낮음 0.73 m", "val")}


def load():
    blocks = [dict(book=int(r["book_mm"]), d=float(r["stop_mm"]) / 1000, video=r["video"], t=r["t_start"])
              for r in csv.DictReader((HERE / "ramp_trials.csv").open(encoding="utf-8")) if r["video"] in BLOCK_VIDEOS]
    balls = [dict(h0=float(r["drop_h_m"]), h1=float(r["bounce1_h_m"]), t=r["t_impact"], video=r["video"])
             for r in csv.DictReader((HERE / "ball_trials.csv").open()) if r["video"] in BALL_GROUPS]
    for b in balls:
        b["group"], b["split"] = BALL_GROUPS[b["video"]]
    return blocks, balls


def fit_block(blocks, single=False):
    cal = [b for b in blocks if b["book"] in BLOCK_CAL]
    books = sorted({b["book"] for b in cal})

    def loss(p):
        mr, mf = (p[0], p[0]) if single else p
        if mr <= 0 or mf <= 0 or (not single and mr > MU_RAMP_MAX): return 1e3
        sim = {h: twin.simulate_block(h, mr, mf) for h in books}
        return np.mean([(sim[b["book"]] - b["d"]) ** 2 for b in cal])
    if single:
        g = np.arange(0.15, 0.35, 0.005)
        i = int(np.argmin([loss([x]) for x in g]))
        r = minimize_scalar(lambda x: loss([x]), bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]), method="bounded")
        return dict(mu_ramp=r.x, mu_floor=r.x)
    best = min(((loss([mr, mf]), mr, mf) for mr in np.arange(0.20, MU_RAMP_MAX + 1e-9, 0.005) for mf in np.arange(0.06, 0.40, 0.01)))
    r = minimize(loss, [best[1], best[2]], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-8))
    return dict(mu_ramp=r.x[0], mu_floor=r.x[1])


def eval_block(blocks, p):
    out = {}
    for h in sorted({b["book"] for b in blocks}):
        sim = twin.simulate_block(h, p["mu_ramp"], p["mu_floor"])
        obs = np.array([b["d"] for b in blocks if b["book"] == h])
        err = sim - obs
        out[h] = dict(split="보정" if h in BLOCK_CAL else "검증", n=len(obs), obs_mean=obs.mean(), obs_std=obs.std(),
                      sim=sim, err_mean=np.abs(err).mean(), err_std=np.abs(err).std())
    return out


def fit_ball(balls):
    cal = [b for b in balls if b["split"] == "cal"]
    loss = lambda z: np.mean([(twin.simulate_ball(b["h0"], z) - b["h1"]) ** 2 for b in cal])
    g = np.arange(0.05, 0.6, 0.025)
    i = int(np.argmin([loss(z) for z in g]))
    r = minimize_scalar(loss, bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]), method="bounded")
    return r.x


def eval_ball(balls, sim_fn):
    out = {}
    for g in [v[0] for v in BALL_GROUPS.values()]:
        sub = [b for b in balls if b["group"] == g]
        err = np.array([sim_fn(b["h0"]) - b["h1"] for b in sub])
        out[g] = dict(split="보정" if sub[0]["split"] == "cal" else "검증", n=len(sub),
                      h0=np.mean([b["h0"] for b in sub]), obs_mean=np.mean([b["h1"] for b in sub]),
                      sim_mean=np.mean([sim_fn(b["h0"]) for b in sub]),
                      err_mean=np.abs(err).mean(), err_std=np.abs(err).std())
    return out


def default_ball(h0):
    m = mujoco.MjModel.from_xml_string(twin.ball_xml(h0, 0.02, 1).replace('solimp="0.99 0.99 0.001"', "")
                                       .replace(f'timestep="{twin.BALL_DT}"', 'timestep="0.002"'))
    d = mujoco.MjData(m); hit, best = False, 0.0
    while d.time < 3.0:
        mujoco.mj_step(m, d); z = d.qpos[2] - twin.BALL_R
        if d.ncon: hit = True
        if hit and not d.ncon: best = max(best, z)
    return best


def main():
    blocks, balls = load()
    p2 = fit_block(blocks); p1 = fit_block(blocks, single=True)
    res_b = {"보정 없음 (MuJoCo 기본 mu=1)": eval_block(blocks, dict(mu_ramp=1.0, mu_floor=1.0)),
             "마찰 하나 (경사판=바닥)": eval_block(blocks, p1),
             "마찰 둘 (경사판·바닥 따로)": eval_block(blocks, p2)}
    z = fit_ball(balls)
    res_c = {"보정 없음 (MuJoCo 기본 접촉)": eval_ball(balls, default_ball),
             "dampratio 보정": eval_ball(balls, lambda h: twin.simulate_ball(h, z))}
    e_sim = np.sqrt(twin.simulate_ball(1.0, z) / 1.0)
    print(f"블록 마찰 둘: mu_ramp {p2['mu_ramp']:.4f}, mu_floor {p2['mu_floor']:.4f};  마찰 하나: mu {p1['mu_ramp']:.4f}")
    print(f"공 dampratio {z:.4f} (timeconst 2 ms) → 반발계수 e {e_sim:.3f};  실측 e {np.mean([np.sqrt(b['h1'] / b['h0']) for b in balls]):.3f}")
    for name, r in res_b.items():
        print("[블록]", name)
        for h, v in r.items():
            print(f"  {h} mm {v['split']} n={v['n']}  실측 {v['obs_mean'] * 1000:6.1f}±{v['obs_std'] * 1000:5.1f}  sim {v['sim'] * 1000:6.1f}  "
                  f"|오차| {v['err_mean'] * 1000:6.1f}±{v['err_std'] * 1000:5.1f} mm")
    for name, r in res_c.items():
        print("[공]", name)
        for g, v in r.items():
            print(f"  {g} {v['split']} n={v['n']}  h0 {v['h0'] * 100:5.1f}  실측 {v['obs_mean'] * 100:5.2f}  sim {v['sim_mean'] * 100:5.2f}  "
                  f"|오차| {v['err_mean'] * 100:5.2f}±{v['err_std'] * 100:4.2f} cm")
    json.dump(dict(block=dict(two=p2, one=p1, table=res_b), ball=dict(dampratio=z, timeconst=0.001, e=e_sim, table=res_c)),
              (HERE / "results.json").open("w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    plot(blocks, balls, p2, p1, z)


def plot(blocks, balls, p2, p1, z):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    hs = np.linspace(205, 315, 23)
    ax[0].plot(hs, [1000 * twin.simulate_block(h, p2["mu_ramp"], p2["mu_floor"]) for h in hs], "C0-", lw=2,
               label=f"트윈: 마찰 둘 (경사판 {p2['mu_ramp']:.3f}, 바닥 {p2['mu_floor']:.3f})")
    ax[0].plot(hs, [1000 * twin.simulate_block(h, p1["mu_ramp"], p1["mu_floor"]) for h in hs], "C1--", lw=1.5,
               label=f"트윈: 마찰 하나 ({p1['mu_ramp']:.3f})")
    for b in blocks:
        cal = b["book"] in BLOCK_CAL
        ax[0].plot(b["book"], b["d"] * 1000, "o" if cal else "s", ms=8, mfc="k" if cal else "w", mec="k")
    ax[0].plot([], [], "ko", label="실측 (보정에 씀)"); ax[0].plot([], [], "s", mfc="w", mec="k", label="실측 (검증)")
    ax[0].set_xlabel("책 높이 (mm)"); ax[0].set_ylabel("경사판 끝에서 멈춘 거리 (mm)")
    ax2 = ax[0].secondary_xaxis("top", functions=(lambda h: np.degrees(np.arcsin(np.clip(h, 1, 799) / 800)),
                                                    lambda a: 800 * np.sin(np.radians(a))))
    ax2.set_xlabel("경사각 (°)")
    ax[0].set_title("A. 블록 미끄럼: 멈춘 거리", fontsize=12); ax[0].legend(fontsize=9)
    h0 = np.linspace(0.3, 1.85, 20)
    ax[1].plot(h0 * 100, [100 * twin.simulate_ball(h, z) for h in h0], "C0-", lw=2, label=f"트윈 (dampratio {z:.3f})")
    for b in balls:
        cal = b["split"] == "cal"
        ax[1].plot(b["h0"] * 100, b["h1"] * 100, "o" if cal else "s", ms=8, mfc="k" if cal else "w", mec="k")
    ax[1].plot([], [], "ko", label="실측 (보정에 씀)"); ax[1].plot([], [], "s", mfc="w", mec="k", label="실측 (검증)")
    ax[1].set_xlabel("놓은 높이 (cm)"); ax[1].set_ylabel("첫 튐 높이 (cm)")
    ax[1].set_title("B. 공 튀기기: 첫 튐 높이", fontsize=12); ax[1].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(HERE / "fig" / "task1_results.png", dpi=130)


if __name__ == "__main__":
    main()
