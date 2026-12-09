"""방성진 메서드 설명 그림 α (블록 밀기) — method_fig.py 의 '물체만 여러 번' 그림과 같은 형식.

방성진 PLA 블록 트윈, α, 시험 seed 0 에서 ours_prob.py 가 고른 행동을 그대로 쓴다.
  (빨강) 손가락이 떨어지는 순간의 평균 상태에서 해석식 미끄럼 D = v²/(2μg) 의 경로와 멈춤점
  (청록) 로봇 없이 블록만, 놓는 상태 잡음 + μ 잡음(σ 2 %)으로 12번 미끄러뜨린 경로와 멈춤점 → Δ  (24번)
결과 → ../fig/method_2_slides_alpha.png (+ 수치 method_fig_alpha.json)
예) python method_fig_alpha.py
"""
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import ours_prob as op
from method_fig import release_model
from policies import POLICIES

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "ours_prob"
FIG = HERE.parent / "fig"
TWIN, TASK, SEED, N_DROP = "bang_pla", "alpha", 0, 24


def robot_snapshot(act):
    """로봇 실행 1번: 손가락이 블록에서 떨어지는 순간의 장면 (렌더용)."""
    s = op.sim(TASK, TWIN)
    env, ctl = s.env, s.ctl
    policy = POLICIES[TASK](op.coef(TWIN), act)
    obs = env.reset(SEED)
    policy.reset(env, obs)
    ctl.reset(env.q_arm())
    robot, objm = env.robot_geoms, env._mask(env.g_block)
    was, snap = False, None
    while env.t < policy.plan.t_end + 3.0:
        p, v, R, grip = policy.command(env.t)
        env.step(np.r_[ctl.step(p, v, R, env.dt), grip])
        now = env._has(env._contact_pairs(), robot, objm)
        if was and not now and snap is None:
            snap = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.mocap_pos.copy())
        was = now
        if env.t > policy.plan.t_end and env.settled():
            break
    return snap, env.result()


def slide_path(p, v, w, yaw, mu_scale):
    env = op.sim(TASK, TWIN).env
    qa, _ = op.obj_idx(env)
    path, step = [], env.step

    def rec(ctrl):
        step(ctrl)
        path.append(env.data.qpos[qa:qa + 3].copy())
    env.step = rec
    try:
        r = op.object_run(TASK, TWIN, SEED, p, v, w, yaw, mu_scale)
    finally:
        del env.step
    return np.array(path), r


def main():
    test = json.loads((RUN / "test.json").read_text(encoding="utf-8"))
    act = next(r["act"] for r in test if r["twin"] == TWIN and r["task"] == TASK and r["seed"] == SEED)
    rm = release_model(TWIN, TASK)
    env = op.sim(TASK, TWIN).env
    env.reset(SEED)
    goal = env.goal.copy()
    snap, res = robot_snapshot(act)
    m = env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = 1600, 1200
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.mocap_pos[:] = snap
    mujoco.mj_forward(m, d)

    mu = op.coef(TWIN)["mu"]
    p, v, w, _ = op.from_state(env, TASK, goal, act, op.rel_mean(rm, TASK, act))
    stop, vh = op.analytic(env, TASK, p, v, mu)
    z = p[2]
    line = np.c_[np.linspace(p[0], stop[0], 30), np.linspace(p[1], stop[1], 30), np.full(30, z)]
    rng = np.random.default_rng(5)
    paths, ends = [], []
    for (pp, vv, ww, yaw) in op.sample_release(rm, env, TASK, goal, act, rng, N_DROP):
        pth, r = slide_path(pp, vv, ww, yaw, 1 + op.SIGMA_MU * rng.standard_normal())
        paths.append(pth)
        ends.append(pth[-1])
    ends = np.array(ends)
    dlt = ends[:, :2] - stop
    du, dn = dlt @ vh, dlt @ np.array([-vh[1], vh[0]])

    W, H = 1500, 1000
    rnd = mujoco.Renderer(m, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    mid = .5 * (p[:2] + goal)
    cam.lookat[:] = [mid[0], mid[1], .01]
    cam.distance, cam.azimuth, cam.elevation = .40, -125, -48
    rnd.update_scene(d, camera=cam)
    scn = rnd.scene

    def ball(pos, size, rgba):
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                                np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
            scn.ngeom += 1
    RED, TEAL = [.80, .08, .08, 1], [.12, .45, .55, .8]
    for pth in paths:
        for q in pth[::max(1, len(pth) // 25)]:
            ball([q[0], q[1], z + .012], .0016, TEAL)
    for q in ends:
        ball([q[0], q[1], z + .012], .0042, TEAL)
    for q in line:
        ball([q[0], q[1], z + .018], .0022, RED)
    ball([stop[0], stop[1], z + .018], .0065, RED)
    im = rnd.render().copy()
    rnd.close()
    FIG.mkdir(exist_ok=True)
    Image.fromarray(im).save(FIG / "method_2_slides_alpha.png")
    info = dict(twin=TWIN, seed=SEED, act=act, robot_success=bool(res["success"]),
                analytic_stop=stop.tolist(), goal=goal.tolist(),
                analytic_to_goal_cm=float(100 * np.linalg.norm(stop - goal)),
                delta_along_cm=[float(100 * du.mean()), float(100 * du.std())],
                delta_side_cm=[float(100 * dn.mean()), float(100 * dn.std())],
                slides_within_goal=int((np.linalg.norm(ends[:, :2] - goal, axis=1) <= op.SUCCESS["alpha_radius"]).sum()),
                n=N_DROP)
    (FIG / "method_fig_alpha.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()
