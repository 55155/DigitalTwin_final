"""방성진 메서드 설명 그림 (해석식 + 확률 분포) → ../fig/method_*.png

석찬희 트윈, β (탁구공 던지기), 시험 seed 0 에서 ours_prob.py 가 고른 행동을 그대로 쓴다.
  method_scene.png : MuJoCo 렌더 위에 (빨강) 해석식 포물선과 첫 충돌점, (주황) 해석식 + Δ 표본 200개가
                     바구니 벽 높이를 지나는 점, (파랑) 로봇이 실제로 던진 공의 궤적
  method_delta.png : Δ 분포 (물체만 300번): 같은 해석식이라도 물체마다 Δ 가 다르다 (PLA 공 vs 탁구공)
  method_prob.png  : 던지는 속도 v 만 바꿨을 때 위치 예측과 성공 확률 — 해석식만 / 해석식 + Δ / 물체만 시뮬레이션
입력은 ours_prob.py 의 runs/ours_prob/{calib,library,test}.json (다시 보정하지 않는다).
예) python method_fig.py --workers 8
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

import ours_prob as op
from policies import POLICIES

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "ours_prob"
FIG = HERE.parent / "fig"
sys.path.insert(0, str(HERE.parent))
TWIN, TASK, SEED = "seok", "beta", 0
N_MC, N_SIM = 200, 24


def release_model(twin, task):
    cal = json.loads((RUN / "calib.json").read_text(encoding="utf-8"))
    env = op.sim(task, twin).env
    rows = [dict(act=c["act"], s=op.to_state(env, task, np.array(c["goal"]), c["act"],
                                             (np.array(c["rel"][0]), np.array(c["rel"][1]))))
            for c in cal if c["twin"] == twin and c["task"] == task and c["rel"] is not None]
    return op.fit_release(task, rows)


def library(twin, task):
    return json.loads((RUN / "library.json").read_text(encoding="utf-8"))[f"{twin}/{task}"]


def mc_points(env, rm, lib, goal, act, rng, n):
    """plan() 과 같은 계산: 놓는 상태 표본 → 해석식 첫 충돌점 + 가까운 충돌 속력의 Δ 표본."""
    mu = op.coef(TWIN)["mu"]
    E = np.array([[*l["e"], 1] if l["ok"] else [0, 0, 0] for l in lib])
    C = np.array([l["c"] for l in lib])
    cs = C.std(0) + 1e-6
    pts, ok = [], []
    for (p, v, w, yaw) in op.sample_release(rm, env, TASK, goal, act, rng, n):
        pr, vh = op.analytic(env, TASK, p, v, mu)
        near = np.argsort(np.linalg.norm((C - op.impact_feat(env, TASK, p, v)) / cs, axis=1))[:op.K_LIB]
        e = E[rng.choice(near)]
        pts.append(pr + e[0] * vh + e[1] * np.array([-vh[1], vh[0]]))
        clear = bool(np.any(np.abs(pr - goal) > env.info["basket_inner"] / 2 + env.info["basket_wall"]
                            + env.info["ball_radius"] + .005))
        ok.append(e[2] > 0 and clear)
    pts, ok = np.array(pts), np.array(ok)
    return pts, ok, op.success_geom(env, TASK, goal, pts, ok)


def sim_job(act, k):
    """물체만 시뮬레이션 N_SIM 번 (바구니 있음, plan() 의 verify 와 같은 판정)."""
    rm = release_model(TWIN, TASK)
    env = op.sim(TASK, TWIN).env
    env.reset(SEED)
    goal = env.goal.copy()
    rng = np.random.default_rng(500 + k)
    out = []
    for (p, v, w, yaw) in op.sample_release(rm, env, TASK, goal, act, rng, N_SIM):
        r = op.object_run(TASK, TWIN, SEED, p, v, w, yaw)
        ok = bool(r["in_basket"] and r["one_bounce"] and not r["touched_after_release"])
        out.append(dict(success=ok, cross=None if r["cross"] is None else list(map(float, r["cross"]))))
    return out


def robot_path(act):
    """로봇 실행 1번: 공 궤적과 놓는 순간의 상태 (렌더용)."""
    s = op.sim(TASK, TWIN)
    env, ctl = s.env, s.ctl
    policy = POLICIES[TASK](op.coef(TWIN), act)
    obs = env.reset(SEED)
    policy.reset(env, obs)
    ctl.reset(env.q_arm())
    qa, _ = op.obj_idx(env)
    path, snap = [], None
    while env.t < policy.plan.t_end + 3.0:
        p, v, R, grip = policy.command(env.t)
        before = env.ev["release"]
        env.step(np.r_[ctl.step(p, v, R, env.dt), grip])
        if before is None and env.ev["release"] is not None:
            snap = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.mocap_pos.copy())
        if snap is not None:
            path.append(env.data.qpos[qa:qa + 3].copy())
        if env.t > policy.plan.t_end and env.settled():
            break
    return np.array(path), snap, env.result()


def object_path(p, v, w):
    """물체만 실행 1번의 공 궤적 (object_run 과 같은 실행, env.step 을 감싸 위치만 기록)."""
    env = op.sim(TASK, TWIN).env
    qa, _ = op.obj_idx(env)
    path, step = [], env.step

    def rec(ctrl):
        step(ctrl)
        path.append(env.data.qpos[qa:qa + 3].copy())
    env.step = rec
    try:
        r = op.object_run(TASK, TWIN, SEED, p, v, w)
    finally:
        del env.step
    return np.array(path), r


def render_scene(act, rm, lib, prefix):
    env = op.sim(TASK, TWIN).env
    m = env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = 1600, 1200
    path, snap, res = robot_path(act)
    goal = env.goal.copy()
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.mocap_pos[:] = snap
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(1)
    pts, ok, succ = mc_points(env, rm, lib, goal, act, rng, N_MC)
    p, v, w, _ = op.from_state(env, TASK, goal, act, op.rel_mean(rm, TASK, act))
    R = env.info["ball_radius"]
    t_imp = (v[2] + np.sqrt(v[2] ** 2 + 2 * op.G * (p[2] - R))) / op.G
    ts = np.linspace(0, t_imp, 45)
    para = np.c_[p[0] + v[0] * ts, p[1] + v[1] * ts, p[2] + v[2] * ts - .5 * op.G * ts ** 2]
    Hm = env.info["basket_height"] + R
    # 물체만 여러 번: 놓는 상태 표본에서 출발한 궤적 (렌더용 12개)
    drops = []
    for (pp, vv, ww, yaw) in op.sample_release(rm, env, TASK, goal, act, np.random.default_rng(5), 12):
        drops.append(object_path(pp, vv, ww)[0])

    W, H = 1500, 1000
    r = mujoco.Renderer(m, height=H, width=W)

    def shot(view, draw):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        mid = .5 * (p[:2] + goal)
        if view == "side":
            cam.lookat[:] = [mid[0], mid[1], .14]
            cam.distance, cam.azimuth, cam.elevation = 1.0, -135, -20
        else:
            cam.lookat[:] = [goal[0], goal[1], .02]
            cam.distance, cam.azimuth, cam.elevation = .42, -90, -89
        r.update_scene(d, camera=cam)
        scn = r.scene

        def ball(pos, size, rgba):
            if scn.ngeom < scn.maxgeom:
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                                    np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
                scn.ngeom += 1
        draw(ball)
        return r.render().copy()

    RED, TEAL = [.80, .08, .08, 1], [.12, .45, .55, .75]
    IN, OUT = [.98, .58, .05, 1], [.45, .45, .45, .8]

    def d1(ball):
        for q in para:
            ball(q, .005, RED)
        ball([*para[-1, :2], R], .014, RED)

    def d2(ball):
        for q in para:
            ball(q, .004, RED)
        ball([*para[-1, :2], R], .012, RED)
        for pth in drops:
            for q in pth[::12]:
                ball(q, .0028, TEAL)

    def d3(ball):
        for q, s_ in zip(pts, succ):
            ball([q[0], q[1], Hm], .0042, IN if s_ else OUT)

    from PIL import Image
    imgs = {"1_formula": shot("side", d1), "2_drops": shot("side", d2), "3_count": shot("top", d3)}
    r.close()
    for k, im in imgs.items():
        Image.fromarray(im).save(f"{prefix}{k}.png")
    return dict(P_mc=float(succ.mean()), n_in=int(succ.sum()), n=len(succ), robot_success=bool(res["success"]),
                analytic_impact=para[-1, :2].tolist(), goal=goal.tolist())


def top_shots(act, rm, lib, speeds, out):
    """위에서 본 바구니: 속도마다 해석식 첫 충돌점(빨강) + Δ 표본 200개 (주황 = 성공, 회색 = 실패)."""
    from PIL import Image
    env = op.sim(TASK, TWIN).env
    m = env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = 1600, 1200
    env.reset(SEED)
    goal = env.goal.copy()
    d = env.data
    R = env.info["ball_radius"]
    Hm = env.info["basket_height"] + R
    mu = op.coef(TWIN)["mu"]
    r = mujoco.Renderer(m, height=900, width=900)
    res = []
    for v_ in speeds:
        ac = {**act, "v": float(v_)}
        pts, ok, succ = mc_points(env, rm, lib, goal, ac, np.random.default_rng(1), N_MC)
        p, v, _, _ = op.from_state(env, TASK, goal, ac, op.rel_mean(rm, TASK, ac))
        pr, _ = op.analytic(env, TASK, p, v, mu)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [goal[0], goal[1] - .05, .02]
        cam.distance, cam.azimuth, cam.elevation = .70, -90, -89.9
        r.update_scene(d, camera=cam)
        scn = r.scene

        def ball(pos, size, rgba):
            if scn.ngeom < scn.maxgeom:
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                                    np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
                scn.ngeom += 1
        for q, s_ in zip(pts, succ):
            ball([q[0], q[1], Hm], .0042, [.98, .58, .05, 1] if s_ else [.35, .35, .35, .9])
        ball([*pr, R], .010, [.80, .08, .08, 1])
        res.append((float(v_), r.render().copy(), int(succ.sum())))
    r.close()
    return res


def figure_steps(act, rm, lib, curves):
    """③ 세 속도의 위에서 본 컷 + ④ 성공 확률 곡선."""
    import matplotlib.pyplot as plt
    import ppt_theme
    ppt_theme.apply()
    speeds = (.40, act["v"], .80)
    shots = top_shots(act, rm, lib, speeds, None)
    names = ("too slow", "chosen", "too fast")
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.4))
    for ax, (v_, im, k), nm in zip(axs, shots, names):
        ax.imshow(im[30:-10, 90:-90])
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(ppt_theme.ACCENT if nm == "chosen" else "#BFBFBF")
            sp.set_linewidth(3 if nm == "chosen" else 1)
        ax.set_title(f"v = {v_:.2f} m/s ({nm})", fontsize=12, loc="center",
                     color=ppt_theme.ACCENT if nm == "chosen" else ppt_theme.TEXT)
        ax.text(.5, -.08, f"{k} / {N_MC} in basket  →  P = {k / N_MC:.2f}", transform=ax.transAxes, ha="center",
                va="top", fontsize=12, fontweight="bold", color=ppt_theme.OURS if k > N_MC / 2 else ppt_theme.TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "method_3_count.png", bbox_inches="tight", dpi=200)

    vs, Pm, Ps = curves["v"], curves["P_mc"], curves["P_sim"]
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.plot(vs, Pm, "-o", color=ppt_theme.OURS, ms=5, label="predicted: formula + Δ (200 samples, 0.02 s)")
    ax.plot(vs, Ps, "s", color=ppt_theme.REF, ms=7, mfc="white", mew=2,
            label=f"check: object-only simulation ({N_SIM} runs, 0.16 s each)")
    for v_, nm in zip(speeds, names):
        ax.axvline(v_, color=ppt_theme.ACCENT if nm == "chosen" else "#BFBFBF", lw=1.2, ls=":", zorder=0)
        ax.text(v_, 1.1, nm, ha="center", fontsize=10, color=ppt_theme.ACCENT if nm == "chosen" else ppt_theme.BASE_DARK,
                fontweight="bold" if nm == "chosen" else None)
    ax.set_ylim(-.05, 1.2)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_xlabel("throw speed v (m/s)  (height, release point fixed)")
    ax.set_ylabel("P(success)")
    ax.legend(loc="upper center", fontsize=10, bbox_to_anchor=(.5, -.2))
    fig.savefig(FIG / "method_4_prob.png", bbox_inches="tight", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--replot", action="store_true", help="method_fig.json 으로 ③④ 만 다시 그림")
    a = ap.parse_args()
    if a.replot:
        c = json.loads((FIG / "method_fig.json").read_text(encoding="utf-8"))
        figure_steps(c["act"], release_model(TWIN, TASK), library(TWIN, TASK), c)
        return
    import matplotlib.pyplot as plt
    import ppt_theme
    ppt_theme.apply()
    FIG.mkdir(exist_ok=True)
    test = json.loads((RUN / "test.json").read_text(encoding="utf-8"))
    act = next(r["act"] for r in test if r["twin"] == TWIN and r["task"] == TASK and r["seed"] == SEED)
    rm, lib = release_model(TWIN, TASK), library(TWIN, TASK)
    info = render_scene(act, rm, lib, str(FIG / "method_"))
    print("scene", info)

    # ── Δ 분포: PLA 공 vs 탁구공 ──
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for tw, col, name in (("bang_pla", ppt_theme.REF, "PLA ball (78 g)"), ("seok", ppt_theme.OURS, "Ping-pong ball (2.7 g)")):
        e = 100 * np.array([l["e"][0] for l in library(tw, TASK) if l["ok"]])
        ax.hist(e, bins=np.arange(-5, 65, 2.5), color=col, alpha=.75, label=f"{name}: {e.mean():+.0f} ± {e.std():.0f} cm")
    ax.axvline(0, color=ppt_theme.TEXT, lw=1.2, ls="--")
    ax.annotate("analytic\nfirst impact", (0, ax.get_ylim()[1] * .82), xytext=(6, 0), textcoords="offset points",
                fontsize=9, color=ppt_theme.TEXT)
    ax.set_xlabel("Δ = actual − analytic, along the throw (cm)")
    ax.set_ylabel("object-only drops")
    ax.set_title("Same formula, different object → different Δ")
    ax.legend(loc="upper right", fontsize=9)
    ppt_theme.save(fig, FIG / "method_delta.png") if hasattr(ppt_theme, "save") else fig.savefig(FIG / "method_delta.png", bbox_inches="tight")

    # ── 속도 v 만 바꿔 가며: 위치 예측과 성공 확률 ──
    env = op.sim(TASK, TWIN).env
    env.reset(SEED)
    goal = env.goal.copy()
    vs = [round(v, 3) for v in np.arange(.35, 1.101, .05)
          if op.in_range(rm, TASK, {**act, "v": float(v)})]
    acts = [{**act, "v": float(v)} for v in vs]
    o, u = op.frame(env, TASK, goal, act)
    mu = op.coef(TWIN)["mu"]
    rng = np.random.default_rng(3)
    ana, mc_lo, mc_mid, mc_hi, P_mc, P_ana = [], [], [], [], [], []
    half = env.info["basket_inner"] / 2 - env.info["ball_radius"] - .006
    for ac in acts:
        p, v, _, _ = op.from_state(env, TASK, goal, ac, op.rel_mean(rm, TASK, ac))
        pr, _ = op.analytic(env, TASK, p, v, mu)
        ana.append(100 * (pr - goal) @ u)
        P_ana.append(float(np.all(np.abs(pr - goal) <= half)))
        pts, ok, succ = mc_points(env, rm, lib, goal, ac, rng, N_MC)
        s = 100 * (pts[ok] - goal) @ u if ok.any() else np.array([np.nan])
        mc_lo.append(np.percentile(s, 10)); mc_mid.append(np.median(s)); mc_hi.append(np.percentile(s, 90))
        P_mc.append(float(succ.mean()))
    with ProcessPoolExecutor(a.workers) as ex:
        sims = list(ex.map(sim_job, acts, range(len(acts))))
    P_sim = [np.mean([x["success"] for x in s]) for s in sims]
    sim_s = [[100 * (np.array(x["cross"]) - goal) @ u for x in s if x["cross"] is not None] for s in sims]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1]))
    ax1.axhspan(-100 * half, 100 * half, color=ppt_theme.PANEL, zorder=0)
    ax1.text(vs[0], 100 * half + .8, "basket", fontsize=9, color=ppt_theme.BASE_DARK)
    ax1.plot(vs, ana, "-", color=ppt_theme.BASE_DARK, label="analytic only (first impact)")
    ax1.fill_between(vs, mc_lo, mc_hi, color=ppt_theme.OURS, alpha=.18, lw=0)
    ax1.plot(vs, mc_mid, "-", color=ppt_theme.OURS, label="analytic + Δ (median, 10–90 %)")
    for v, s in zip(vs, sim_s):
        ax1.plot([v] * len(s), s, "o", color=ppt_theme.REF, ms=3, alpha=.45, mec="none")
    ax1.plot([], [], "o", color=ppt_theme.REF, ms=4, label="object-only simulation")
    ax1.axvline(act["v"], color=ppt_theme.ACCENT, lw=1, ls=":")
    ax1.set_ylabel("position vs goal (cm)")
    ax1.set_ylim(-45, 45)
    ax1.set_title("Throw speed → where the ball ends up")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax2.plot(vs, P_ana, "-", color=ppt_theme.BASE_DARK, drawstyle="steps-mid", label="analytic only")
    ax2.plot(vs, P_mc, "-o", color=ppt_theme.OURS, ms=4, label="analytic + Δ (predicted)")
    ax2.plot(vs, P_sim, "s", color=ppt_theme.REF, ms=5, label=f"object-only simulation ({N_SIM} runs)")
    ax2.axvline(act["v"], color=ppt_theme.ACCENT, lw=1, ls=":")
    ax2.annotate("chosen", (act["v"], 1.02), ha="center", fontsize=9, color=ppt_theme.ACCENT)
    ax2.set_ylim(-.05, 1.12)
    ax2.set_xlabel("throw speed v (m/s), other action values fixed")
    ax2.set_ylabel("P(success)")
    ax2.legend(loc="center right", fontsize=8.5)
    fig.align_ylabels()
    fig.savefig(FIG / "method_detail.png", bbox_inches="tight")
    json.dump(dict(scene=info, act=act, v=vs, analytic=ana, mc_mid=mc_mid, P_mc=P_mc, P_sim=P_sim, P_ana=P_ana),
              open(FIG / "method_fig.json", "w"), indent=1)
    figure_steps(act, rm, lib, dict(v=vs, P_mc=P_mc, P_sim=P_sim))
    print("v", vs)
    print("P_mc ", np.round(P_mc, 2))
    print("P_sim", np.round(P_sim, 2))


if __name__ == "__main__":
    main()
