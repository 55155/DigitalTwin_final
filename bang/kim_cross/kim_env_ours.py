"""방성진 메서드 (해석식 + 확률적 접촉) 를 김선태 환경(external/kim_dtwin, 합성 샘플)에 적용.

baek_drop.py / baek_slide.py 와 같은 4단계:
  1) 놓는 상태 (calib, 환경당 한 번): 로봇으로 몇 번 실행해 물체가 손가락에서 떨어지는 순간의 상태
     (위치·속도·각속도)를 행동 좌표계로 재고, 행동 파라미터의 1차식 + 흩어짐 σ 로 요약.
  2) 해석식: 블록 = 미끄럼 D = |v|²/(2μg) (μ = 김선태 보정 floor_friction),
            공   = 포물선 → 바닥(z = r) 첫 충돌점.
  3) 확률 (library, 환경당 한 번): 로봇 없이 물체만, 놓는 상태 잡음 (+ 블록은 μ ± 2 %) 으로 N번 실행 →
     '해석식 예측 → 실제' 편차 Δ 분포 (블록: 멈춘 점, 공: 한 번 튄 뒤 바구니 입구 높이를 지나는 점).
  4) 계획: 행동 격자에서 해석식 + Δ 표본으로 성공 확률을 매겨 상위 후보만 물체만 시뮬레이션(바구니 포함, 판정 규칙
     그대로)으로 다시 확인 → P 최대 행동. 시행마다 로봇 실행은 1번 (판정은 김선태 원본 execute 와 같은 코드).
시험: 김선태 원본 ablation 과 같은 10개 시행 × 블록·공 (seed 111).

예) python kim_env_ours.py all --workers 8      → runs/kim_env_ours/, ../results/kim_env_ours.json
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
KIM = HERE / "external" / "kim_dtwin"
sys.path.insert(0, str(KIM / "src"))

from dtwin.config import load_dataset                                     # noqa: E402
from dtwin.evaluation import scenarios                                    # noqa: E402
from dtwin.manipulation import (Launch, MotionResult, Monitor, Push, Scenario, direction,  # noqa: E402
                                estimate_restitution, execute_launch, execute_push, finish_ball,
                                finish_block, seed_action)
from dtwin.panda import HOME, Controller, MotionFailure, Panda, robot_xml   # noqa: E402
from dtwin.physics import load_physics                                    # noqa: E402

OUT = HERE / "runs" / "kim_env_ours"
G = 9.81
SIGMA_MU = 0.02
CALIB_GOALS = 2
CALIB_SEED = 9001
LIB_N = 400
FAR_GOAL = (0.20, 0.33)          # 라이브러리용: 바구니를 궤적 밖으로 치운다

_DS = None


def ds():
    global _DS
    if _DS is None:
        _DS = load_dataset(KIM / "configs" / "sample.yaml")
    return _DS


def phys():
    return load_physics(ds(), KIM / "runs" / "sample" / "demo")


_PANDA = {}


def panda(task, goal):
    key = (task, tuple(np.round(goal, 6)))
    if key not in _PANDA:
        if len(_PANDA) > 40:
            _PANDA.clear()
        _PANDA[key] = Panda(robot_xml(ds(), task, goal, phys()), task)
    return _PANDA[key]


def cfg():
    return ds().settings


def frame(task, goal, off):
    origin = np.array(cfg()["robot"][f"{task}_xy_m"], float)
    u = direction(origin, goal, off)
    return origin, u, np.array([-u[1], u[0]])


# ───────────────────────── 로봇 실행 (원본 execute 와 같은 판정 + 놓는 순간 전체 상태 기록) ─────────────────────────
class RecMonitor(Monitor):
    rel = None

    def observe(self, data, fingers, floor_contact):
        before = self.result.release_xyz is None
        super().observe(data, fingers, floor_contact)
        if before and self.result.release_xyz is not None:
            r = self.panda
            self.rel = (data.qpos[r.object_q:r.object_q + 7].copy(), data.qvel[r.object_dof:r.object_dof + 6].copy())


def robot_run(trial, action):
    robot = panda(trial.task, trial.goal_xy)
    is_ball = trial.task == "ball"
    data = robot.start(trial.start_pose, gripper_open=is_ball)
    mon = RecMonitor(ds(), robot, trial)
    ctl = Controller(robot, data, mon.observe)
    res = mon.result
    try:
        robot.inspect(data, False)
        ctl.wait(.05)
        if is_ball:
            execute_launch(ctl, mon, action)
            finish_ball(ctl, mon)
        else:
            execute_push(ctl, mon, action)
            finish_block(ctl, mon)
    except MotionFailure as e:
        res.reason = str(e)
    xy = data.qpos[robot.object_q:robot.object_q + 2]
    if res.final_error_m is None:
        res.final_error_m = float(np.linalg.norm(xy - trial.goal_xy))
    return res, mon.rel


# ───────────────────────── 1) 놓는 상태 모델 ─────────────────────────
def feats(task, a):
    """kNN 거리용 (범위로 나눈) 행동 특징. range_m·direction_offset 은 놓는 상태를 그 기준점·좌표계로 옮길 뿐이라 뺀다."""
    if task == "block":
        return np.array([a.speed / .75, a.distance / .16])
    return np.array([a.height / .08, a.speed / .45, a.open_fraction / .2])


def ref_point(task, goal, a, origin, u):
    """놓는 상태를 재는 기준점: 블록 = 시작 위치, 공 = 원본 launch_waypoints 의 놓는 점 (goal − u·range)."""
    return origin if task == "block" else np.asarray(goal) - u * a.range_m


def to_state(task, goal, a, rel):
    origin, u, n = frame(task, goal, a.direction_offset)
    q, v = rel
    d = q[:2] - ref_point(task, goal, a, origin, u)
    w = v[3:]
    return np.array([d @ u, d @ n, q[2], v[:2] @ u, v[:2] @ n, v[2], w[:2] @ u, w[:2] @ n, w[2]])


def from_state(task, goal, a, s):
    origin, u, n = frame(task, goal, a.direction_offset)
    p = ref_point(task, goal, a, origin, u) + s[0] * u + s[1] * n
    v = s[3] * u + s[4] * n
    w = s[6] * u + s[7] * n
    return np.r_[p, s[2]], np.r_[v, s[5]], np.r_[w, s[8]]


FLOOR = np.array([.0005, .0005, .0003, .005, .005, .005, .05, .05, .05])


K_REL = 4


def knn(X, x, k, skip=None):
    d = np.linalg.norm(X - x, axis=1)
    if skip is not None:
        d[skip] = np.inf
    i = np.argsort(d)[:k]
    w = 1 / (d[i] + .05)
    return i, w / w.sum()


def fit_release(task, rows):
    """놓는 상태 = 보정 실행 중 행동이 가까운 K개의 가중 평균 (속도·거리에 비선형: 느리면 손가락 끝까지 붙어 가고
    빠르면 일찍 떨어진다). σ = 자기 자신을 뺀 kNN 예측의 잔차 (같은 행동·다른 목표·다른 시작 자세 흩어짐 포함)."""
    X = np.array([feats(task, r["a"]) for r in rows])
    Y = np.array([r["s"] for r in rows])
    res = []
    for j in range(len(rows)):
        i, w = knn(X, X[j], K_REL, skip=j)
        res.append(Y[j] - w @ Y[i])
    sig = np.maximum(np.sqrt((np.array(res) ** 2).mean(0)), FLOOR)
    return dict(X=X, Y=Y, sig=sig, lo=X.min(0), hi=X.max(0))


def rel_mean(rm, task, a):
    i, w = knn(rm["X"], feats(task, a), K_REL)
    return w @ rm["Y"][i]


def in_range(rm, task, a):
    f = feats(task, a)
    return bool(np.all(f >= rm["lo"] - 1e-9) and np.all(f <= rm["hi"] + 1e-9))


# ───────────────────────── 2) 해석식 ─────────────────────────
def analytic(task, p, v, mu):
    if task == "block":
        sp = np.linalg.norm(v[:2])
        vh = v[:2] / max(sp, 1e-9)
        return p[:2] + vh * sp ** 2 / (2 * mu * G), vh
    r = cfg()["objects"]["ball"]["radius_m"]
    t = (v[2] + math.sqrt(max(0.0, v[2] ** 2 + 2 * G * (p[2] - r)))) / G
    vh = v[:2] / max(np.linalg.norm(v[:2]), 1e-9)
    return p[:2] + v[:2] * t, vh


# ───────────────────────── 3) 물체만 실행 ─────────────────────────
def object_run(task, goal, p, v, w, mu_scale=1.0):
    robot = panda(task, goal)
    m = robot.model
    pid = None
    if task == "block":
        pid = [i for i in range(m.npair) if robot.object in (m.pair_geom1[i], m.pair_geom2[i])][0]
        mu0 = m.pair_friction[pid, :2].copy()
        m.pair_friction[pid, :2] = mu0 * mu_scale
    try:
        data = robot.start(HOME, gripper_open=True)
        quat = np.array([1., 0, 0, 0])
        data.qpos[robot.object_q:robot.object_q + 7] = np.r_[p, quat]
        data.qvel[robot.object_dof:robot.object_dof + 6] = np.r_[v, w]
        mujoco.mj_forward(m, data)
        trial = Scenario(task, "obj", 0, tuple(goal), tuple(HOME))
        mon = Monitor(ds(), robot, trial)
        mon.release_enabled = mon.was_holding = True
        mon.result.release_xyz = list(p)
        ctl = Controller(robot, data, mon.observe)
        ctl.observe_each_step = task == "ball"    # 로봇 실행도 그리퍼를 연 뒤엔 매 스텝 관찰
        try:
            (finish_block if task == "block" else finish_ball)(ctl, mon)
        except MotionFailure as e:
            mon.result.reason = str(e)
        return mon.result, data.qpos[robot.object_q:robot.object_q + 2].copy()
    finally:
        if pid is not None:
            m.pair_friction[pid, :2] = mu0


def sample_release(rm, task, goal, a, rng, k=1):
    mean = rel_mean(rm, task, a)
    out = []
    for _ in range(k):
        out.append(from_state(task, goal, a, mean + rm["sig"] * rng.standard_normal(9)))
    return out


def library_job(task, rm, acts, idx, seed):
    rng = np.random.default_rng(seed)
    mu = phys().floor_friction
    out = []
    for i in idx:
        a = acts[i % len(acts)]
        goal = FAR_GOAL if task == "ball" else lib_goal()
        p, v, w = sample_release(rm, task, goal, a, rng)[0]
        sc = 1 + SIGMA_MU * rng.standard_normal() if task == "block" else 1.0
        pred, vh = analytic(task, p, v, mu)
        res, xy = object_run(task, goal, p, v, w, sc)
        if task == "block":
            actual = xy
            ok = res.reason not in ("block_did_not_settle",)
        else:
            actual = None if res.first_mouth_cross_xy is None else np.array(res.first_mouth_cross_xy)
            ok = actual is not None
        c = impact_feat(task, p, v)
        if ok:
            d = actual - pred
            out.append(dict(ok=True, c=c, e=[float(d @ vh), float(d @ np.array([-vh[1], vh[0]]))]))
        else:
            out.append(dict(ok=False, c=c, reason=res.reason, bounces=res.bounce_count))
    return out


def impact_feat(task, p, v):
    """튐·미끄럼 편차 Δ 를 조건으로 거는 값: 블록 = 놓는 속력, 공 = 바닥 충돌 순간 수평·수직 속력."""
    if task == "block":
        return [float(np.linalg.norm(v[:2]))]
    r = cfg()["objects"]["ball"]["radius_m"]
    vz = math.sqrt(max(0.0, v[2] ** 2 + 2 * G * (p[2] - r)))
    return [float(np.linalg.norm(v[:2])), float(vz)]


def lib_goal():
    b = np.array(cfg()["robot"]["block_goal_xy_bounds_m"])
    return tuple(b.mean(1))


# ───────────────────────── 4) 계획 ─────────────────────────
def grid(task):
    if task == "block":
        return [Push(speed=s, distance=d, direction_offset=o, contact_height=.021)
                for s in np.arange(.30, 1.051, .05) for d in np.arange(.04, .201, .01)
                for o in (-.04, -.02, 0., .02, .04)]
    return [Launch(height=h, speed=s, range_m=r, open_fraction=f, direction_offset=o)
            for h in (.22, .26, .30) for s in np.arange(.40, .851, .05) for r in np.arange(.14, .341, .01)
            for f in (.2, .3, .4) for o in (-.03, 0., .03)]


def success_geom(task, goal, pts, ok):
    goal = np.asarray(goal)
    if task == "block":
        tol = cfg()["robot"]["goal_tolerance_m"] - .006
        return ok & (np.linalg.norm(pts - goal, axis=1) <= tol)
    o = cfg()["objects"]
    clr = np.array(o["basket"]["inner_size_m"][:2]) / 2 - o["ball"]["radius_m"] - .008
    return ok & np.all(np.abs(pts - goal) <= clr, axis=1)


K_LIB = 12


def plan(task, trial, rm, lib, n_mc=40, top=12, n_verify=16, seed=0):
    rng = np.random.default_rng(seed)
    mu = phys().floor_friction
    goal = np.asarray(trial.goal_xy)
    E = np.array([[*l["e"], 1] if l["ok"] else [0, 0, 0] for l in lib])
    C = np.array([l["c"] for l in lib])
    cs = C.std(0) + 1e-6
    scored = []
    for a in grid(task):
        if not in_range(rm, task, a):
            continue
        mean = rel_mean(rm, task, a)
        if task == "block":
            # 해석식 기대 멈춤점이 목표에서 6 cm 이상이면 건너뛴다 (빠른 거르기)
            p, v, _ = from_state(task, goal, a, mean)
            pr, _ = analytic(task, p, v, mu)
            if np.linalg.norm(pr - goal) > .06:
                continue
        else:
            p, v, _ = from_state(task, goal, a, mean)
            pr, _ = analytic(task, p, v, mu)
            if np.linalg.norm(pr - goal) > .25:
                continue
        pts, ok = [], []
        for (p, v, w) in sample_release(rm, task, goal, a, rng, n_mc):
            pr, vh = analytic(task, p, v, mu)
            near = np.argsort(np.linalg.norm((C - impact_feat(task, p, v)) / cs, axis=1))[:K_LIB]
            e = E[rng.choice(near)]
            pts.append(pr + e[0] * vh + e[1] * np.array([-vh[1], vh[0]]))
            ok.append(e[2] > 0)
        P = success_geom(task, goal, np.array(pts), np.array(ok)).mean()
        scored.append((P, a))
    scored.sort(key=lambda t: -t[0])

    def verify(a, n):
        wins = 0
        for (p, v, w) in sample_release(rm, task, goal, a, rng, n):
            sc = 1 + SIGMA_MU * rng.standard_normal() if task == "block" else 1.0
            res, _ = object_run(task, tuple(goal), p, v, w, sc)
            wins += res.success
        return wins / n

    # 물체만 시뮬레이션으로 단계별 확인: 해석식 상위 top·wide 개를 짧게 → 상위 top 개를 n_verify 번
    wide = 80 if task == "ball" else top
    first = [(verify(a, 6 if task == "ball" else n_verify), P0, a) for P0, a in scored[:wide]]
    first.sort(key=lambda t: (-t[0], -t[1]))
    if task == "ball":
        first = [(verify(a, n_verify + 8), P0, a) for _, P0, a in first[:8]]
        first.sort(key=lambda t: (-t[0], -t[1]))
    Pv, P0, a = first[0]
    return a, Pv, P0, len(scored)


# ───────────────────────── 명령 ─────────────────────────
def calib_trials():
    rng = np.random.default_rng(CALIB_SEED)
    out = []
    for task in ("block", "ball"):
        b = np.array(cfg()["robot"]["block_goal_xy_bounds_m" if task == "block" else "basket_goal_xy_bounds_m"])
        for g in range(CALIB_GOALS):
            goal = tuple(rng.uniform(b[:, 0], b[:, 1]).tolist())
            pose = tuple((HOME + rng.uniform(-.09, .09, 7)).tolist())
            out.append(Scenario(task, f"calib_{task}_{g}", int(rng.integers(1 << 30)), goal, pose))
    return out


def calib_actions(task):
    """계획 격자 범위 전체를 덮는 보정 격자 (계획은 이 범위 밖으로 나가지 않는다)."""
    if task == "block":
        return [Push(speed=s, distance=d, contact_height=.021)
                for s in (.3, .45, .6, .75, .9, 1.05) for d in (.04, .08, .12, .16, .20)]
    return [Launch(height=h, speed=s, range_m=.23, open_fraction=f)
            for h in (.22, .26, .30) for s in (.4, .55, .7, .85) for f in (.2, .3, .4)]


def calib_job(trial, a):
    res, rel = robot_run(trial, a)
    return dict(task=trial.task, goal=trial.goal_xy, a=asdict(a), rel=None if rel is None else
                [rel[0].tolist(), rel[1].tolist()], success=bool(res.success), reason=res.reason)


def mk(task, d):
    return Push(**d) if task == "block" else Launch(**d)


def load_rows(task):
    rows = []
    for r in json.loads((OUT / "calib.json").read_text(encoding="utf-8")):
        if r["task"] != task or r["rel"] is None:
            continue
        a = mk(task, r["a"])
        rows.append(dict(a=a, s=to_state(task, r["goal"], a, (np.array(r["rel"][0]), np.array(r["rel"][1])))))
    return rows


def test_job(task, trial, rm, lib):
    t0 = time.perf_counter()
    a, Pv, P0, n = plan(task, trial, rm, lib, seed=trial.seed % 10000)
    tp = time.perf_counter() - t0
    res, _ = robot_run(trial, a)
    return dict(task=task, trial=trial.trial_id, action=asdict(a), P_verify=Pv, P_analytic=P0, n_cand=n,
                success=bool(res.success), reason=res.reason, err=res.final_error_m, plan_s=tp)


def cmd_all(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ex = ProcessPoolExecutor(a.workers)
    # 1) calib
    jobs = [(t, act) for t in calib_trials() for act in calib_actions(t.task)]
    cal = list(ex.map(calib_job, *zip(*jobs)))
    (OUT / "calib.json").write_text(json.dumps(cal), encoding="utf-8")
    for task in ("block", "ball"):
        n_ok = sum(r["rel"] is not None for r in cal if r["task"] == task)
        n = sum(r["task"] == task for r in cal)
        print(f"[{time.time() - t0:6.0f}s] calib {task}: 놓는 상태 {n_ok}/{n}", flush=True)
    rms, libs = {}, {}
    for task in ("block", "ball"):
        rows = load_rows(task)
        rms[task] = fit_release(task, rows)
        print(f"  {task} σ = {np.round(rms[task]['sig'], 4).tolist()}", flush=True)
    # 2–3) library
    for task in ("block", "ball"):
        rng = np.random.default_rng(7)
        g = [x for x in grid(task) if in_range(rms[task], task, x)]
        acts = [g[i] for i in rng.choice(len(g), LIB_N, replace=False)]
        chunks = np.array_split(np.arange(LIB_N), a.workers)
        res = ex.map(library_job, [task] * len(chunks), [rms[task]] * len(chunks), [acts] * len(chunks),
                     [list(c) for c in chunks], [100 + i for i in range(len(chunks))])
        libs[task] = [x for r in res for x in r]
        ok = [l for l in libs[task] if l["ok"]]
        e = np.array([l["e"] for l in ok]) if ok else np.zeros((1, 2))
        print(f"[{time.time() - t0:6.0f}s] library {task}: 유효 {len(ok)}/{LIB_N}, Δ 진행 {100 * e[:, 0].mean():+.1f}"
              f" ± {100 * e[:, 0].std():.1f} cm, 옆 {100 * e[:, 1].mean():+.1f} ± {100 * e[:, 1].std():.1f} cm", flush=True)
    (OUT / "library.json").write_text(json.dumps(libs), encoding="utf-8")
    json.dump({k: {n: np.asarray(x).tolist() for n, x in v.items()} for k, v in rms.items()},
              open(OUT / "release_models.json", "w"), indent=1)
    # 4) test (김선태 ablation 과 같은 시행)
    trials = scenarios(ds(), cfg()["seed"], cfg()["robot"]["trials_per_task"])
    futs = [ex.submit(test_job, t.task, t, rms[t.task], libs[t.task]) for t in trials]
    out = []
    for f in futs:
        r = f.result()
        out.append(r)
        print(f"  {r['trial']}: {'성공' if r['success'] else '실패 ' + r['reason']}, 오차 {100 * r['err']:.1f} cm, "
              f"P {r['P_verify']:.2f} (해석 {r['P_analytic']:.2f}), 계획 {r['plan_s']:.0f}s", flush=True)
    (OUT / "test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    summ = {}
    for task in ("block", "ball"):
        rs = [r for r in out if r["task"] == task]
        n_cal = sum(c["task"] == task for c in cal)
        summ[task] = dict(success=sum(r["success"] for r in rs), n=len(rs),
                          mean_err_cm=float(np.mean([100 * r["err"] for r in rs])),
                          robot_rollouts_per_trial=1, shared_calib_rollouts=n_cal,
                          object_only_library=LIB_N, mean_plan_s=float(np.mean([r["plan_s"] for r in rs])))
        print(f"{task}: {summ[task]['success']}/{len(rs)}, 오차 {summ[task]['mean_err_cm']:.1f} cm", flush=True)
    (HERE.parent / "results" / "kim_env_ours.json").write_text(json.dumps(dict(summary=summ, trials=out), indent=1),
                                                               encoding="utf-8")
    print(f"끝 ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "smoke"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "smoke":
        t = calib_trials()
        for tr in (t[0], t[-1]):
            act = calib_actions(tr.task)[1]
            t0 = time.perf_counter()
            res, rel = robot_run(tr, act)
            print(tr.task, res.success, res.reason, rel is not None, f"{time.perf_counter() - t0:.2f}s")
            if rel is not None:
                s = to_state(tr.task, tr.goal_xy, act, rel)
                p, v, w = from_state(tr.task, tr.goal_xy, act, s)
                t0 = time.perf_counter()
                r2, xy = object_run(tr.task, tr.goal_xy, p, v, w)
                pr, _ = analytic(tr.task, p, v, phys().floor_friction)
                print("  object-only:", r2.success, r2.reason, "final", xy, "analytic", pr,
                      "mouth", r2.first_mouth_cross_xy, f"{time.perf_counter() - t0:.2f}s")
        return
    cmd_all(a)


if __name__ == "__main__":
    main()
