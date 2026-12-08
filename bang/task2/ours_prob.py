"""방성진 메서드 (해석식 + 확률적 접촉) — 방성진·석찬희 트윈 (task2 장면).

kim_cross/kim_env_ours.py (김선태 환경), kim_cross/baek_drop.py·baek_slide.py (백승렬 환경) 와 같은 4단계:
  1) 놓는 상태 (calib, 트윈·작업당 한 번): 로봇 실행 몇 번으로 물체가 손가락에서 떨어지는 순간의 상태를 행동
     좌표계로 잰다. 행동이 가까운 보정 실행 K개의 가중 평균 + 흩어짐 σ (kNN).
  2) 해석식: α 블록 미끄럼 D = |v|²/(2μg) (μ = 트윈 probe 보정값), β 공 포물선 → 바닥 첫 충돌점.
  3) 확률 (library): 로봇 없이 물체만, 놓는 상태 잡음 (+ α 는 μ ± 2 %) 으로 N번 → '해석식 → 실제' 편차 Δ 분포
     (α: 멈춘 점, β: 한 번 튄 뒤 바구니 벽 높이를 내려오며 지나는 점). 충돌 속력이 가까운 표본에서 뽑는다.
  4) 계획: 행동 격자를 해석식 + Δ 로 순위 → 상위 후보를 물체만 시뮬레이션(바구니 포함, env.result 판정)으로 확인
     → P 최대 행동. 시행마다 로봇 실행 1번. 시험 seed 0–9 (evaluate_kim.py 와 같은 목표·시작 자세).
예) python ours_prob.py --twins bang_pla seok --workers 12     → runs/ours_prob/, ../results/ours_prob_task2.json
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import mujoco
import numpy as np

from env import SUCCESS
from kim_search import Sim, coefs_for
from policies import POLICIES, rot2
from twin import load_twin

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "ours_prob"
G = 9.81
SIGMA_MU = 0.02
CALIB_SEEDS = (2000, 2001)
LIB_N = 300
K_REL, K_LIB = 4, 12
FLOOR = np.array([.0005, .0005, .0003, .005, .005, .005, .05, .05, .05, np.deg2rad(.3)])

_SIM, _COEF = {}, {}


def sim(task, twin):
    if (task, twin) not in _SIM:
        _SIM[(task, twin)] = Sim.make(task, load_twin(twin))
    return _SIM[(task, twin)]


def coef(twin):
    if twin not in _COEF:
        _COEF[twin] = coefs_for(load_twin(twin))[0]["calibrated"]
    return _COEF[twin]


# ───────────────────────── 로봇 실행 (evaluate.run_episode 와 같은 루프 + 놓는 순간 상태 기록) ─────────────────────────
def obj_idx(env):
    return (env.block_q, env.block_d) if env.task == "alpha" else (env.ball_q, env.ball_d)


def robot_run(task, twin, act, seed):
    s = sim(task, twin)
    env, ctl = s.env, s.ctl
    policy = POLICIES[task](coef(twin), act)
    obs = env.reset(seed)
    policy.reset(env, obs)
    ctl.reset(env.q_arm())
    qa, da = obj_idx(env)
    rel, was = None, False
    robot, objm = env.robot_geoms, env._mask(env.g_block if task == "alpha" else env.g_ball)
    t_max = policy.plan.t_end + 3.0
    while env.t < t_max:
        p, v, R, grip = policy.command(env.t)
        u = ctl.step(p, v, R, env.dt)
        before = env.ev["release"]
        env.step(np.r_[u, grip])
        if task == "alpha":
            now = env._has(env._contact_pairs(), robot, objm)
            if was and not now:
                rel = (env.data.qpos[qa:qa + 7].copy(), env.data.qvel[da:da + 6].copy())
            was = now
        elif before is None and env.ev["release"] is not None:
            rel = (env.data.qpos[qa:qa + 7].copy(), env.data.qvel[da:da + 6].copy())
        if env.t > policy.plan.t_end and env.settled():
            break
    res = env.result()
    res["plan"] = policy.info
    return res, rel, dict(goal=env.goal.copy(), info=policy.info)


# ───────────────────────── 좌표계 ─────────────────────────
def frame(env, task, goal, act):
    L = env.info["layout"]
    if task == "alpha":
        b0 = np.array(L["block_xy"], float)
        u = rot2((goal - b0) / np.linalg.norm(goal - b0), act.get("dir", 0.0))
        return b0, u
    r = np.array([goal[0], act["y_rel"]])
    u = rot2((goal - r) / np.linalg.norm(goal - r), act.get("dir", 0.0))
    return r, u


def yaw_of(q):
    return np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def to_state(env, task, goal, act, rel):
    o, u = frame(env, task, goal, act)
    n = np.array([-u[1], u[0]])
    q, v = rel
    d = q[:2] - o
    w = v[3:]
    yaw = yaw_of(q[3:]) - np.arctan2(u[1], u[0]) if task == "alpha" else 0.0
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4          # 정사각 단면: 90° 대칭
    return np.array([d @ u, d @ n, q[2], v[:2] @ u, v[:2] @ n, v[2], w[:2] @ u, w[:2] @ n, w[2], yaw])


def from_state(env, task, goal, act, s):
    o, u = frame(env, task, goal, act)
    n = np.array([-u[1], u[0]])
    p = np.r_[o + s[0] * u + s[1] * n, s[2]]
    v = np.r_[s[3] * u + s[4] * n, s[5]]
    w = np.r_[s[6] * u + s[7] * n, s[8]]
    yaw = s[9] + np.arctan2(u[1], u[0])
    return p, v, w, yaw


def feats(task, act):
    if task == "alpha":
        return np.array([act["v"] / .5, act["stroke"] / .08])
    return np.array([act["H"] / .1, act["v"] / .5, act["open_dt"] / .03])


def knn(X, x, k, skip=None):
    d = np.linalg.norm(X - x, axis=1)
    if skip is not None:
        d[skip] = np.inf
    i = np.argsort(d)[:k]
    w = 1 / (d[i] + .05)
    return i, w / w.sum()


def fit_release(task, rows):
    X = np.array([feats(task, r["act"]) for r in rows])
    Y = np.array([r["s"] for r in rows])
    res = [Y[j] - knn(X, X[j], K_REL, j)[1] @ Y[knn(X, X[j], K_REL, j)[0]] for j in range(len(rows))]
    sig = np.maximum(np.sqrt((np.array(res) ** 2).mean(0)), FLOOR)
    return dict(X=X, Y=Y, sig=sig, lo=X.min(0), hi=X.max(0))


def rel_mean(rm, task, act):
    i, w = knn(rm["X"], feats(task, act), K_REL)
    return w @ rm["Y"][i]


def in_range(rm, task, act):
    f = feats(task, act)
    return bool(np.all(f >= rm["lo"] - 1e-9) and np.all(f <= rm["hi"] + 1e-9))


def sample_release(rm, env, task, goal, act, rng, k):
    mean = rel_mean(rm, task, act)
    return [from_state(env, task, goal, act, mean + rm["sig"] * rng.standard_normal(10)) for _ in range(k)]


# ───────────────────────── 해석식 ─────────────────────────
def analytic(env, task, p, v, mu):
    vh = v[:2] / max(np.linalg.norm(v[:2]), 1e-9)
    if task == "alpha":
        sp = np.linalg.norm(v[:2])
        return p[:2] + vh * sp ** 2 / (2 * mu * G), vh
    R = env.info["ball_radius"]
    t = (v[2] + np.sqrt(max(0.0, v[2] ** 2 + 2 * G * (p[2] - R)))) / G
    return p[:2] + v[:2] * t, vh


def impact_feat(env, task, p, v):
    if task == "alpha":
        return [float(np.linalg.norm(v[:2]))]
    R = env.info["ball_radius"]
    return [float(np.linalg.norm(v[:2])), float(np.sqrt(max(0.0, v[2] ** 2 + 2 * G * (p[2] - R))))]


# ───────────────────────── 물체만 실행 ─────────────────────────
def object_run(task, twin, seed, p, v, w, yaw=0.0, mu_scale=1.0, park_basket=False, t_max=3.0):
    """env.reset(seed) 장면(같은 목표·바구니·시작 자세)에서 로봇은 시작 자세로 멈춰 두고 물체만 놓는 상태에서 출발."""
    s = sim(task, twin)
    env = s.env
    m, d = env.model, env.data
    env.reset(seed)
    if park_basket:
        d.mocap_pos[env.basket_mid] = [*env.info["layout"]["basket_park"], 0]
    gids = [env.g_floor, env.g_block] if task == "alpha" else []
    f0 = m.geom_friction[gids, 0].copy()
    m.geom_friction[gids, 0] = f0 * mu_scale
    qa, da = obj_idx(env)
    quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)] if task == "alpha" else [1, 0, 0, 0]
    d.qpos[qa:qa + 7] = np.r_[p, quat]
    d.qvel[da:da + 6] = np.r_[v, w]
    mujoco.mj_forward(m, d)
    ev = env.ev
    if task == "alpha":
        ev.update(touched=True, last_contact_t=0.0, release_v=float(np.linalg.norm(v[:2])))
    else:
        ev.update(lifted=True, release=dict(t=0.0, tcp_v=[0, 0.5, 0], ball_v=list(v), ball_p=list(p), tcp_p=list(p)))
    ctrl = np.r_[env.q_start, 255 if task == "beta" else 0]
    Hm = env.info["basket_height"] + env.info["ball_radius"]
    cross, prev_z = None, p[2]
    try:
        while env.t < t_max:
            env.step(ctrl)
            if task == "beta":
                z = d.qpos[qa + 2]
                if cross is None and ev["floor_bounces"] == 1 and prev_z >= Hm > z and d.qvel[da + 2] < 0:
                    cross = d.qpos[qa:qa + 2].copy()
                prev_z = z
            if env.t > .05 and env.settled():
                break
        res = env.result()
    finally:
        m.geom_friction[gids, 0] = f0
    if task == "beta":
        res["cross"] = cross
    return res


# ───────────────────────── 계획 ─────────────────────────
def grid(task):
    if task == "alpha":
        return [dict(v=float(v), stroke=float(st), dir=float(o)) for v in np.arange(.30, 1.001, .025)
                for st in np.arange(0, .0901, .01) for o in (-.03, -.015, 0., .015, .03)]
    return [dict(H=float(h), v=float(v), y_rel=float(y), open_dt=float(dt), dir=float(o))
            for h in (.25, .30, .35, .40) for v in np.arange(.35, 1.101, .05) for y in np.arange(-.10, .2001, .01)
            for dt in (0., .015, .03) for o in (-.03, 0., .03)]


def success_geom(env, task, goal, pts, ok):
    if task == "alpha":
        return ok & (np.linalg.norm(pts - goal, axis=1) <= SUCCESS["alpha_radius"] - .006)
    clr = env.info["basket_inner"] / 2 - env.info["ball_radius"] - .006
    return ok & np.all(np.abs(pts - goal) <= clr, axis=1)


def plan(task, twin, seed, rm, lib, n_mc=40, top=12, n_verify=16):
    rng = np.random.default_rng(seed + 77)
    env = sim(task, twin).env
    env.reset(seed)
    goal = env.goal.copy()
    mu = coef(twin)["mu"]
    E = np.array([[*l["e"], 1] if l["ok"] else [0, 0, 0] for l in lib])
    C = np.array([l["c"] for l in lib])
    cs = C.std(0) + 1e-6
    scored = []
    for act in grid(task):
        if not in_range(rm, task, act):
            continue
        p, v, _, _ = from_state(env, task, goal, act, rel_mean(rm, task, act))
        pr, _ = analytic(env, task, p, v, mu)
        if np.linalg.norm(pr - goal) > (.06 if task == "alpha" else .25):
            continue
        pts, ok = [], []
        for (p, v, w, yaw) in sample_release(rm, env, task, goal, act, rng, n_mc):
            pr, vh = analytic(env, task, p, v, mu)
            near = np.argsort(np.linalg.norm((C - impact_feat(env, task, p, v)) / cs, axis=1))[:K_LIB]
            e = E[rng.choice(near)]
            pts.append(pr + e[0] * vh + e[1] * np.array([-vh[1], vh[0]]))
            # β: 첫 충돌은 바구니 밖 바닥이어야 한다 (벽·테두리에 먼저 맞으면 튕김 분포가 성립하지 않음)
            clear = True if task == "alpha" else bool(np.any(np.abs(pr - goal) > env.info["basket_inner"] / 2
                                                              + env.info["basket_wall"] + env.info["ball_radius"] + .005))
            ok.append(e[2] > 0 and clear)
        pts = np.array(pts)
        P = float(success_geom(env, task, goal, pts, np.array(ok)).mean())
        dist = float(np.linalg.norm(pts[np.array(ok)] - goal, axis=1).mean()) if any(ok) else 1.0
        scored.append((P, -dist, act))
    # 해석식 P 가 같으면(포화) 예측 점이 목표 중심에 가까운 순
    scored.sort(key=lambda t: (-t[0], -t[1]))
    scored = [(P, act) for P, _, act in scored]

    def verify(act, n):
        wins = 0
        for (p, v, w, yaw) in sample_release(rm, env, task, goal, act, rng, n):
            sc = 1 + SIGMA_MU * rng.standard_normal() if task == "alpha" else 1.0
            r = object_run(task, twin, seed, p, v, w, yaw, sc)
            wins += r["success"] if task == "alpha" else (r["in_basket"] and r["one_bounce"]
                                                         and not r["touched_after_release"])
        return wins / n

    wide = 40 if task == "beta" else top
    first = sorted(((verify(a, 6 if task == "beta" else 8), P0, a) for P0, a in scored[:wide]),
                   key=lambda t: (-t[0], -t[1]))
    first = sorted(((verify(a, n_verify), P0, a) for _, P0, a in first[:6]), key=lambda t: (-t[0], -t[1]))
    Pv, P0, act = first[0]
    return act, Pv, P0, len(scored)


# ───────────────────────── 작업 단위 ─────────────────────────
def calib_actions(task):
    if task == "alpha":
        return [dict(v=v, stroke=st, dir=0.0) for v in (.3, .45, .6, .75, .9, 1.0) for st in (0., .03, .06, .09)]
    return [dict(H=h, v=v, y_rel=0.0, open_dt=dt, dir=0.0)
            for h in (.25, .32, .40) for v in (.35, .55, .8, 1.1) for dt in (0., .03)]


def calib_job(twin, task, act, seed):
    res, rel, meta = robot_run(task, twin, act, seed)
    return dict(twin=twin, task=task, act=act, seed=seed, goal=meta["goal"].tolist(),
                rel=None if rel is None else [rel[0].tolist(), rel[1].tolist()],
                success=bool(res["success"]), horiz=res.get("horizontal_release"))


def library_job(twin, task, rm, acts, seed):
    rng = np.random.default_rng(seed)
    env = sim(task, twin).env
    mu = coef(twin)["mu"]
    out = []
    for i, act in enumerate(acts):
        s0 = 3000 + seed * 1000 + i
        env.reset(s0)
        goal = env.goal.copy()
        p, v, w, yaw = sample_release(rm, env, task, goal, act, rng, 1)[0]
        sc = 1 + SIGMA_MU * rng.standard_normal() if task == "alpha" else 1.0
        pr, vh = analytic(env, task, p, v, mu)
        r = object_run(task, twin, s0, p, v, w, yaw, sc, park_basket=task == "beta")
        actual = np.array(r["final"][:2]) if task == "alpha" else r["cross"]
        c = impact_feat(env, task, p, v)
        if actual is not None and (task == "beta" or r["at_rest"]):
            dd = np.asarray(actual) - pr
            out.append(dict(ok=True, c=c, e=[float(dd @ vh), float(dd @ np.array([-vh[1], vh[0]]))]))
        else:
            out.append(dict(ok=False, c=c))
    return out


def test_job(twin, task, seed, rm, lib):
    t0 = time.perf_counter()
    act, Pv, P0, n = plan(task, twin, seed, rm, lib)
    tp = time.perf_counter() - t0
    res, _, _ = robot_run(task, twin, act, seed)
    err = res["err"] if task == "alpha" else float(np.linalg.norm(np.array(res["final"][:2]) - res["goal"]))
    return dict(twin=twin, task=task, seed=seed, act=act, P_verify=Pv, P_analytic=P0, n_cand=n,
                success=bool(res["success"]), err=err, plan_s=tp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twins", nargs="+", default=["bang_pla", "seok"])
    ap.add_argument("--tasks", nargs="+", default=["alpha", "beta"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        for task in a.tasks:
            act = calib_actions(task)[5]
            t0 = time.perf_counter()
            res, rel, meta = robot_run(task, a.twins[0], act, 2000)
            print(task, "robot", res["success"], f"{time.perf_counter() - t0:.1f}s", "final", np.round(res["final"], 4))
            env = sim(task, a.twins[0]).env
            st = to_state(env, task, meta["goal"], act, rel)
            p, v, w, yaw = from_state(env, task, meta["goal"], act, st)
            t0 = time.perf_counter()
            r2 = object_run(task, a.twins[0], 2000, p, v, w, yaw)
            pr, _ = analytic(env, task, p, v, coef(a.twins[0])["mu"])
            print("  object-only", r2["success"], f"{time.perf_counter() - t0:.1f}s", "final", np.round(r2["final"], 4),
                  "analytic", np.round(pr, 4))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ex = ProcessPoolExecutor(a.workers)
    combos = [(tw, tk) for tw in a.twins for tk in a.tasks]
    jobs = [(tw, tk, act, s) for tw, tk in combos for act in calib_actions(tk) for s in CALIB_SEEDS]
    cal = list(ex.map(calib_job, *zip(*jobs)))
    (OUT / "calib.json").write_text(json.dumps(cal), encoding="utf-8")
    rms, libs = {}, {}
    for tw, tk in combos:
        env = sim(tk, tw).env
        rows = [dict(act=c["act"], s=to_state(env, tk, np.array(c["goal"]), c["act"],
                                              (np.array(c["rel"][0]), np.array(c["rel"][1]))))
                for c in cal if c["twin"] == tw and c["task"] == tk and c["rel"] is not None]
        rms[(tw, tk)] = fit_release(tk, rows)
        n = sum(c["twin"] == tw and c["task"] == tk for c in cal)
        print(f"[{time.time() - t0:6.0f}s] calib {tw} {tk}: 놓는 상태 {len(rows)}/{n}, "
              f"σ 위치 {100 * rms[(tw, tk)]['sig'][0]:.2f} cm, 속도 {rms[(tw, tk)]['sig'][3]:.3f} m/s", flush=True)
    futs = {}
    for tw, tk in combos:
        rng = np.random.default_rng(7)
        g = [x for x in grid(tk) if in_range(rms[(tw, tk)], tk, x)]
        acts = [g[i] for i in rng.choice(len(g), LIB_N, replace=False)]
        chunks = np.array_split(np.arange(LIB_N), a.workers)
        futs[(tw, tk)] = [ex.submit(library_job, tw, tk, rms[(tw, tk)], [acts[i] for i in c], k)
                          for k, c in enumerate(chunks)]
    for key, fs in futs.items():
        libs[key] = [x for f in fs for x in f.result()]
        ok = [l for l in libs[key] if l["ok"]]
        e = np.array([l["e"] for l in ok]) if ok else np.zeros((1, 2))
        print(f"[{time.time() - t0:6.0f}s] library {key}: 유효 {len(ok)}/{LIB_N}, Δ 진행 {100 * e[:, 0].mean():+.1f} ± "
              f"{100 * e[:, 0].std():.1f} cm, 옆 {100 * e[:, 1].mean():+.1f} ± {100 * e[:, 1].std():.1f} cm", flush=True)
    (OUT / "library.json").write_text(json.dumps({f"{k[0]}/{k[1]}": v for k, v in libs.items()}), encoding="utf-8")
    tf = [ex.submit(test_job, tw, tk, s, rms[(tw, tk)], libs[(tw, tk)]) for tw, tk in combos for s in range(a.seeds)]
    out = []
    for f in tf:
        r = f.result()
        out.append(r)
        print(f"  {r['twin']} {r['task']} seed {r['seed']}: {'성공' if r['success'] else '실패'}, 오차 {100 * r['err']:.1f} cm,"
              f" P {r['P_verify']:.2f} (해석 {r['P_analytic']:.2f}), 계획 {r['plan_s']:.0f}s", flush=True)
    (OUT / "test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    summ = {}
    for tw, tk in combos:
        rs = [r for r in out if r["twin"] == tw and r["task"] == tk]
        n_cal = sum(c["twin"] == tw and c["task"] == tk for c in cal)
        summ[f"{tw}/{tk}"] = dict(success=sum(r["success"] for r in rs), n=len(rs),
                                 mean_err_cm=float(np.mean([100 * r["err"] for r in rs])),
                                 robot_rollouts_per_trial=1, shared_calib_rollouts=n_cal, object_only_library=LIB_N,
                                 mean_plan_s=float(np.mean([r["plan_s"] for r in rs])))
        print(f"{tw} {tk}: {summ[f'{tw}/{tk}']['success']}/{len(rs)}", flush=True)
    (HERE.parent / "results" / "ours_prob_task2.json").write_text(json.dumps(dict(summary=summ, trials=out), indent=1),
                                                                  encoding="utf-8")
    print(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
