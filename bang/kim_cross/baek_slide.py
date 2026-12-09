"""해석식 + 확률적 마찰 모델로 상자 밀기 계획 (백승렬 환경 α, 경사 0°/10°). baek_drop.py (원기둥) 의 마찰 버전.

1) 놓는 상태 (calib): 로봇으로 몇 번 밀어, 손가락이 떨어지는 순간의 상자 상태를 잰다.
   밀기 좌표(진행 방향 u, 옆 방향) 로 표현하고 (속도, 밀기 거리, 방향 오프셋) 의 1차식으로 맞춘다.
2) 미끄럼 (해석식): 경사면 좌표의 중력 g_s 로, 진행 방향 감속 a = μ·N − g_s·û  (N = 면 수직 중력)
   → 미끄럼 거리 D = v² / (2a), 멈춘 점 = 놓은 점 + D·û.  (백승렬 ABC 는 경사 중력 항이 없다)
3) 확률: 로봇 없이 상자만, 놓는 상태 잡음 + 마찰 μ 잡음(σ = 2 %, Task 1 반복 측정의 흩어짐 수준) 으로
   N번 미끄러뜨려 '해석식 멈춤점 → 실제 멈춤점' 편차 Δ (진행·옆 방향) 분포를 모은다. 설정·물체당 한 번.
4) 계획: (속도, 밀기 거리, 방향 오프셋) 격자에서 해석식 멈춤점 + Δ 표본이 목표 안에 드는 비율로 순위,
   상위 후보만 상자 장면에서 다시 떨궈(미끄러뜨려) 판정 규칙 그대로 P 최대를 고른다. 로봇 실행은 시행당 1번.
예) python baek_slide.py calib --workers 8 ; python baek_slide.py library ; python baek_slide.py test --workers 8
"""
import argparse
import copy
import json
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

import baek_drop                                   # noqa: F401  (경로 설정)
from baek_drop import quat_to_mat
import baek_dt                                     # noqa: E402
import runtime                                     # noqa: E402
from cem import CandidateTrajectory, SPACES        # noqa: E402
from episode import episode                        # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / ("baek_slide" + baek_dt.SUFFIX)
BAEK = HERE / "external" / "baek_abc_cem"
CASES = ("alpha_0", "alpha_10")
NAMES, LO, HI, _ = SPACES["alpha"]
B = dict(zip(NAMES, zip(LO, HI)))
SIGMA_MU = 0.02
SIGMA_FLOOR = dict(p=0.0005, ang=np.deg2rad(0.3), v=0.005, w=0.05)
HALF = np.array([.06, .055])
CALIB_N = 16


def frame(env):
    """slope 좌표 ↔ world: to_world(p) = origin + F p."""
    return np.asarray(env.F), np.asarray(env.origin)


def push_axes(obs, hoff):
    d = np.asarray(obs["goal"]) - np.asarray(obs["block_pos"][:2])
    h = np.arctan2(d[1], d[0]) + hoff
    u = np.array([np.cos(h), np.sin(h)])
    return u, np.array([-u[1], u[0]])


def default_height(obs):
    from policies import FINGER_BELOW
    return max(0.5 * obs["block_size"][2], FINGER_BELOW + 0.006)


# ───────────── 1) 로봇으로 밀어 놓는 상태 재기 ─────────────
def robot_push(case, params, goal_offset, pose_seed, tag, out_dir):
    env = runtime.make_env(case, goal_offset)
    coef = copy.deepcopy(runtime.protocol()["coefficients"])
    coef["mu"] = float(env.model.pair_friction[env.model.pair("box_slope").id, 0])
    orig = env.track
    rel = {}

    prev = {"c": False}

    def track():
        """상자가 움직이는 중 손가락에서 마지막으로 떨어지는 순간의 상태 (정지 후 재접촉은 무시)."""
        orig()
        c = env.contacts()[0]
        v = env.data.qvel[env.block_d:env.block_d + 3]
        if prev["c"] and not c and np.linalg.norm(v) > .05:          # 움직이는 중 마지막 분리 (밀기 중 튕김은 덮어씀)
            rel["n_sep"] = rel.get("n_sep", 0) + 1
            rel["qpos"] = env.data.qpos[env.block_q:env.block_q + 7].tolist()
            rel["qvel"] = env.data.qvel[env.block_d:env.block_d + 6].tolist()
        prev["c"] = c
    env.track = track
    env.dt = .002
    obs0 = env.reset(pose_seed)
    cand = CandidateTrajectory("alpha", params)
    out = Path(out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    r = episode("alpha", "SLIDE", coef, pose_seed, out, env=env, policy_factory=lambda _: cand)
    F, O = frame(env)
    return dict(tag=tag, case=case, params=params, goal_offset=list(goal_offset), pose_seed=pose_seed,
                block0=np.asarray(obs0["block_pos"]).tolist(), goal=r["goal_policy_frame"], success=bool(r["success"]),
                failures=r["failures"], final=r["final_policy_frame"], release=rel or None, F=F.tolist(), O=O.tolist(),
                center_error_m=r["center_error_m"], wall_s=time.perf_counter() - t0)


def to_push_frame(row):
    """놓는 상태 → 밀기 좌표 [Δp_par, Δp_perp, z, v_par, v_perp, v_n, w(3, world), quat(4)]."""
    F, O = np.asarray(row["F"]), np.asarray(row["O"])
    q = np.asarray(row["release"]["qpos"])
    v = np.asarray(row["release"]["qvel"])
    p = F.T @ (q[:3] - O)
    vs = F.T @ v[:3]
    obs = dict(goal=row["goal"], block_pos=row["block0"])
    u, n = push_axes(obs, row["params"]["heading"])
    dp = p[:2] - np.asarray(row["block0"][:2])
    return np.r_[dp @ u, dp @ n, p[2], vs[:2] @ u, vs[:2] @ n, vs[2], v[3:6], q[3:7]]


def feats(params):
    return np.array([1.0, params["speed"], params["stroke"], params["heading"]])


def is_clean(row):
    """깨끗한 밀기: 마지막으로 떨어질 때 진행 속도가 명령 속도의 절반 이상 (아니면 손가락에 걸린 jam)."""
    return bool(row["release"]) and to_push_frame(row)[3] > .5 * row["params"]["speed"]


def knn_clean(rows, params, k=5):
    """P(깨끗한 밀기 | 파라미터): 보정 밀기 중 가까운 k 개의 비율 (속도·밀기 거리·방향을 범위로 정규화)."""
    sc = np.array([1 / .65, 1 / .1, 1 / .2])
    X = np.array([[r["params"]["speed"], r["params"]["stroke"], r["params"]["heading"]] for r in rows]) * sc
    y = np.array([is_clean(r) for r in rows], float)
    q = np.array([params["speed"], params["stroke"], params["heading"]]) * sc
    idx = np.argsort(np.linalg.norm(X - q, axis=1))[:k]
    return float(y[idx].mean())


def release_model(rows):
    rows = [r for r in rows if is_clean(r)]
    S = np.array([to_push_frame(r) for r in rows])
    X = np.array([feats(r["params"]) for r in rows])
    beta = np.linalg.lstsq(X, S, rcond=None)[0]
    res = S - X @ beta
    sd = res.std(0, ddof=X.shape[1]) if len(S) > X.shape[1] else np.zeros(S.shape[1])
    return dict(n=len(S), beta=beta.tolist(), sd=sd.tolist(),
                sigma_p=float(max(SIGMA_FLOOR["p"], np.linalg.norm(sd[:2]) / np.sqrt(2))),
                sigma_v=float(max(SIGMA_FLOOR["v"], np.linalg.norm(sd[3:5]) / np.sqrt(2))),
                sigma_w=float(max(SIGMA_FLOOR["w"], np.linalg.norm(sd[6:9]) / np.sqrt(3))),
                sigma_ang=float(SIGMA_FLOOR["ang"]))


def predict(rm, params):
    s = feats(params) @ np.asarray(rm["beta"])
    s[9:13] /= np.linalg.norm(s[9:13])
    return s


# ───────────── 2) 미끄럼 해석식 ─────────────
def analytic_rest(p_xy, v_xy, g_s, mu):
    """경사면 위 미끄럼: 감속 a = μN − g_s·û, D = v²/2a."""
    v_xy = np.asarray(v_xy, float)
    sp = float(np.linalg.norm(v_xy))
    if sp < 1e-6:
        return np.asarray(p_xy), 0.0
    uh = v_xy / sp
    a = mu * (-g_s[2]) - g_s[:2] @ uh
    D = sp * sp / (2 * a) if a > 1e-6 else 1.0
    return np.asarray(p_xy) + uh * D, D


# ───────────── 3) 상자만 미끄러뜨리기 ─────────────
def open_scene_xml(case, goal_offset):
    src = BAEK / "environments" / case / "scene.xml"
    tree = ET.parse(src)
    root = tree.getroot()
    wb = root.find("worldbody")
    for b in list(wb):
        if b.get("name") in ("link0", "cylinder", "beta_basket"):
            wb.remove(b)
    for tag in ("tendon", "equality", "actuator", "keyframe"):
        for n in root.findall(tag):
            root.remove(n)
    con = root.find("contact")
    for n in list(con):
        g = n.get("geom1", "") + n.get("geom2", "")
        if n.tag == "exclude" or "cylinder" in g or "basket" in g:
            con.remove(n)
    asset = root.find("asset")
    for n in list(asset):
        if n.tag == "mesh" and n.get("file"):
            asset.remove(n)
    for n in root.iter():
        if n.get("file"):
            n.set("file", str((src.parent / n.get("file")).resolve()))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "obj.xml"
        tree.write(p, encoding="unicode")
        return mujoco.MjModel.from_xml_path(str(p))


class Slider:
    def __init__(self, case):
        self.m = open_scene_xml(case, (0, 0))
        self.d = mujoco.MjData(self.m)
        env = runtime.make_env(case)
        self.F, self.O = frame(env)
        self.g_s = self.F.T @ np.array([0, 0, -9.81])
        self.q = self.m.joint("box_free").qposadr[0]
        self.dv = self.m.joint("box_free").dofadr[0]
        self.pair = self.m.pair("box_slope").id
        self.mu0 = float(self.m.pair_friction[self.pair, 0])
        self.size = self.m.geom("box").size.copy()

    def state_world(self, s, u, n, block0, rng=None, rm=None):
        """밀기 좌표 상태 → world qpos, qvel (rng 가 있으면 잡음)."""
        s = s.copy()
        if rng is not None:
            s[0:2] += rng.normal(0, rm["sigma_p"], 2)
            s[3:5] += rng.normal(0, rm["sigma_v"], 2)
            s[6:9] += rng.normal(0, rm["sigma_w"], 3)
        p_s = np.r_[np.asarray(block0[:2]) + s[0] * u + s[1] * n, s[2]]
        v_s = np.r_[s[3] * u + s[4] * n, s[5]]
        q = s[9:13].copy()
        if rng is not None:
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, ax, rng.normal(0, rm["sigma_ang"]))
            q2 = np.zeros(4)
            mujoco.mju_mulQuat(q2, dq, q)
            q = q2
        return np.r_[self.O + self.F @ p_s, q], np.r_[self.F @ v_s, s[6:9]]

    def run(self, qpos, qvel, mu_scale=1.0, t_max=4.0):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        m.pair_friction[self.pair, :2] = self.mu0 * mu_scale
        d.qpos[self.q:self.q + 7] = qpos
        d.qvel[self.dv:self.dv + 6] = qvel
        mujoco.mj_forward(m, d)
        k = max(1, round(1e-3 / m.opt.timestep))           # 판정 ≈ 1 ms 마다 (25 µs 에서 40 스텝)
        while d.time < t_max:
            mujoco.mj_step(m, d, nstep=k)
            if d.time > .1 and np.linalg.norm(d.qvel[self.dv:self.dv + 6]) < .005:
                break
        m.pair_friction[self.pair, :2] = self.mu0
        p = self.F.T @ (d.qpos[self.q:self.q + 3] - self.O)
        R = self.F.T @ quat_to_mat(d.qpos[self.q + 3:self.q + 7])
        ext = np.abs(R[:2]) @ self.size
        return p, ext

    def inside(self, p, ext, goal):
        on = np.all(np.abs(p[:2] - [0., .2975]) + ext <= [.1625, .2975])
        return bool(on and np.all(np.abs(p[:2] - goal) + ext < HALF))


def library_job(case, rm, n, seed):
    """기준 밀기 몇 개에서 상자만 n 번 → '해석식 멈춤점 → 실제 멈춤점' 편차 Δ (밀기 좌표)."""
    sl = Slider(case)
    rng = np.random.default_rng(seed)
    block0, goal = np.array([0., .18, .028]), np.array([0., .38])
    out, t0 = [], time.perf_counter()
    for sp in (0.5, 0.7, 0.9):
        prm = dict(speed=sp, stroke=0.0, acceleration=4.0, heading=0.0, height=0.028)
        s = predict(rm, prm)
        u, nrm = push_axes(dict(goal=goal, block_pos=block0), 0.0)
        p_rel = block0[:2] + s[0] * u + s[1] * nrm
        rest_a, D = analytic_rest(p_rel, s[3] * u + s[4] * nrm, sl.g_s, sl.mu0)
        for _ in range(n):
            qp, qv = sl.state_world(s, u, nrm, block0, rng, rm)
            p, _ = sl.run(qp, qv, mu_scale=1 + rng.normal(0, SIGMA_MU))
            dlt = p[:2] - rest_a
            out.append(dict(speed=sp, D=D, d_par=float(dlt @ u), d_perp=float(dlt @ nrm)))
    return dict(case=case, samples=out, wall_s=time.perf_counter() - t0, mu=sl.mu0, g_s=sl.g_s.tolist())


# ───────────── 4) 계획 ─────────────
def plan(case, rm, lib, obs, goal_offset, calib_rows, top=8, n_mc=30, seed=11, stable_w=0.0):
    """stable_w > 0: 안정적으로 미끄러지는 밀기 우선. 놓는 순간 예측 회전 속도 |ω_z| [rad/s] 당 감점
    (회전하며 미끄러지면 멈춤 위치가 흩어진다)."""
    sl = Slider(case)
    goal, block0 = np.asarray(obs["goal"]), np.asarray(obs["block_pos"])
    dpar = np.array([s["d_par"] for s in lib["samples"]])
    dperp = np.array([s["d_perp"] for s in lib["samples"]])
    D_lib = np.array([s["D"] for s in lib["samples"]])
    cands = []
    for sp in np.linspace(0.2, B["speed"][1], 25):
        for st in (0.0, 0.03, 0.06, 0.1):
            for ho in np.linspace(-.1, .1, 11):
                prm = dict(speed=float(sp), stroke=st, acceleration=4.0, heading=float(ho), height=default_height(obs))
                s = predict(rm, prm)
                u, nrm = push_axes(obs, ho)
                p_rel = block0[:2] + s[0] * u + s[1] * nrm
                rest, D = analytic_rest(p_rel, s[3] * u + s[4] * nrm, sl.g_s, sl.mu0)
                # 편차는 미끄럼 거리에 비례한다고 보고 크기를 맞춘다 (가까운 거리 표본 위주)
                w = np.abs(D_lib - D) < .06
                k = D / np.maximum(D_lib, 1e-3)
                pts = rest + np.outer(dpar[w] * k[w], u) + np.outer(dperp[w] * k[w], nrm) if w.any() else rest[None]
                pc = knn_clean(calib_rows, prm)
                P = pc * float(np.mean(np.all(np.abs(pts - goal) + 0.0283 < HALF, axis=1)))
                wz = float(abs(s[8]))
                cands.append(dict(P=P, P_clean=pc, prm=prm, err=float(np.linalg.norm(rest - goal)), wz=wz,
                                  score=P - stable_w * wz))
    cands.sort(key=lambda c: (-c["score"], c["err"]))
    rng = np.random.default_rng(seed)
    for c in cands[:top]:
        s = predict(rm, c["prm"])
        u, nrm = push_axes(obs, c["prm"]["heading"])
        ok = 0
        for _ in range(n_mc):
            qp, qv = sl.state_world(s, u, nrm, block0, rng, rm)
            p, ext = sl.run(qp, qv, mu_scale=1 + rng.normal(0, SIGMA_MU))
            ok += sl.inside(p, ext, goal)
        c["P_mc"] = c["P_clean"] * ok / n_mc
    best = max(cands[:top], key=lambda c: (c["P_mc"] - stable_w * c["wz"], c["P"]))
    return best


# ───────────── 실행 ─────────────
def cmd_calib(a):
    rng = np.random.default_rng(5151 + (1 if a.extend else 0))
    jobs = []
    for case in CASES:
        for i in range(CALIB_N):
            prm = dict(speed=float(rng.uniform(.35, 1.0)), stroke=float(rng.choice([0, .03, .06, .1])),
                       acceleration=4.0, heading=float(rng.uniform(-.1, .1)), height=0.028)
            off = (float(rng.uniform(-.04, .04)), float(rng.uniform(-.05, .05)))
            jobs.append((case, prm, off, int(rng.integers(1, 10 ** 6)), f"{case}_c{i + (CALIB_N if a.extend else 0):02}"))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(robot_push, *zip(*jobs), [str(OUT / "calib")] * len(jobs)))
    if a.extend:
        rows = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))["rows"] + rows
    models = {}
    for case in CASES:
        sub = [r for r in rows if r["case"] == case]
        models[case] = release_model(sub)
        rm = models[case]
        print(f"{case}: 깨끗한 밀기 {rm['n']}/{len(sub)}, 잔차 σ 위치 {rm['sigma_p'] * 1000:.1f} mm, 속도 {rm['sigma_v']:.3f} m/s, "
              f"각속도 {rm['sigma_w']:.2f} rad/s, 로봇 성공 {sum(r['success'] for r in sub)}/{len(sub)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calib.json").write_text(json.dumps(dict(rows=rows, models=models), default=float), encoding="utf-8")
    print(f"{time.perf_counter() - t0:.0f}s")


def cmd_library(a):
    cal = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(2) as pool:
        libs = list(pool.map(library_job, CASES, [cal["models"][c] for c in CASES], [a.n] * 2, [1, 2]))
    for lib in libs:
        S = lib["samples"]
        for sp in (0.5, 0.7, 0.9):
            sub = [s for s in S if s["speed"] == sp]
            dp, dn = np.array([s["d_par"] for s in sub]), np.array([s["d_perp"] for s in sub])
            print(f"{lib['case']} v {sp}: 해석식 거리 {100 * sub[0]['D']:.1f} cm, Δ진행 {100 * dp.mean():+.1f} ± {100 * dp.std():.1f} cm, "
                  f"Δ옆 {100 * dn.mean():+.1f} ± {100 * dn.std():.1f} cm ({lib['wall_s']:.0f}s)")
    (OUT / "library.json").write_text(json.dumps(libs, default=float), encoding="utf-8")


def test_job(case, name, trial, rm, lib, calib_rows, probe=False, stable_w=0.0):
    env = runtime.make_env(case, trial["goal_offset_m"])
    obs = env.reset(trial["pose_seed"])
    t0 = time.perf_counter()
    best = plan(case, rm, lib, obs, trial["goal_offset_m"], calib_rows, stable_w=stable_w)
    t_plan = time.perf_counter() - t0
    extra = {}
    if probe:
        # 시험 밀기 1번 (트윈): 이 시작 자세에서의 놓는 상태 잔차를 재서 해석식 계획을 한 번 고친다
        pr = robot_push(case, best["prm"], trial["goal_offset_m"], trial["pose_seed"], f"{case}_{name}_probe", str(OUT / "probe"))
        extra = dict(probe_success=pr["success"], probe_err=pr["center_error_m"], probe_prm=best["prm"])
        if pr["center_error_m"] > .015 and pr["release"]:
            rm2 = copy.deepcopy(rm)
            beta = np.asarray(rm2["beta"])
            beta[0] += to_push_frame(pr) - predict(rm, best["prm"])
            rm2["beta"] = beta.tolist()
            pc_rows = calib_rows + [pr] * 3          # 이 자세의 모드(깨끗/걸림)에 무게
            t1 = time.perf_counter()
            best = plan(case, rm2, lib, obs, trial["goal_offset_m"], pc_rows)
            t_plan += time.perf_counter() - t1
    r = robot_push(case, best["prm"], trial["goal_offset_m"], trial["pose_seed"], f"{case}_{name}", str(OUT / ("test_probe" if probe else ("test_stable" if stable_w else "test"))))
    return dict(case=case, trial=name, wz=best["wz"], P=best["P"], P_mc=best["P_mc"], P_clean=best["P_clean"], params=best["prm"], success=r["success"],
                failures=r["failures"], center_error_m=r["center_error_m"], plan_s=t_plan, robot_s=r["wall_s"], **extra)


def cmd_test(a):
    cal = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))
    libs = {l["case"]: l for l in json.loads((OUT / "library.json").read_text(encoding="utf-8"))}
    trials = runtime.protocol()["trials"]
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(test_job, c, n, t, cal["models"][c], libs[c], [r for r in cal["rows"] if r["case"] == c], a.probe, a.stable)
                for c in CASES for n, t in trials.items()]
        for f in futs:
            r = f.result()
            rows.append(r)
            print(f"[{time.perf_counter() - t0:5.0f}s] {r['case']} {r['trial']}: {'성공' if r['success'] else '실패'} "
                  f"{100 * r['center_error_m']:.1f} cm P {r['P']:.2f}/{r['P_mc']:.2f} v {r['params']['speed']:.2f} "
                  f"stroke {r['params']['stroke']:.2f} h {r['params']['heading']:+.3f} {r['failures']}", flush=True)
    for c in CASES:
        sub = [r for r in rows if r["case"] == c]
        print(f"{c}: {sum(r['success'] for r in sub)}/{len(sub)}, 오차 {100 * np.mean([r['center_error_m'] for r in sub]):.1f} cm")
    (OUT / ("test_probe.json" if a.probe else ("test_stable.json" if a.stable else "test.json"))).write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["calib", "library", "test"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--extend", action="store_true")
    ap.add_argument("--probe", action="store_true", help="test: 트윈 시험 밀기 1번으로 놓는 상태 잔차 보정")
    ap.add_argument("--stable", type=float, default=0.0, help="test: 안정 미끄럼 항 가중치 (예측 |ω_z| 1 rad/s 당 감점)")
    a = ap.parse_args()
    {"calib": cmd_calib, "library": cmd_library, "test": cmd_test}[a.stage](a)


if __name__ == "__main__":
    main()
