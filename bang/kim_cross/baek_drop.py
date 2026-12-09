"""해석식 + 확률적 접촉 모델로 원기둥 던지기 계획 (백승렬 환경 β).

아이디어 (방성진): 놓는 순간부터 첫 충돌까지는 강체 해석식, 그 뒤 튀는 결과는 물체만 여러 번 떨궈 얻은 분포.
  1) 놓는 상태 (calib): 로봇으로 실제 몇 번 던져 놓는 순간의 원기둥 상태(위치·자세·속도·각속도)를 잰다.
     파지 패턴이 같으면 "목표 놓는 점 기준" 상태는 거의 같다 → 평균 + 흩어짐(σ) 으로 요약.
     손가락이 벌어질 때 생기는 모멘트(각속도)도 여기서 나온다.
  2) 첫 충돌 (해석식): 무게중심 포물선 + 일정 각속도 회전 → 원기둥의 가장 낮은 점이 beige(z=0)에 닿는 시각,
     그때 중심 위치와 닿는 부위(바닥면 / 모서리 / 옆면).
  3) 튐 (확률): 로봇 없이 원기둥만, 놓는 상태에 σ 잡음을 넣어 N번 떨군다 (같은 25 µs 물리·접촉).
     첫 충돌점 → 두 번째 접촉점의 변위 Δ 분포를 모은다. 바닥이 평평하므로 Δ 는 놓는 위치와 무관 → 물체·설정당 한 번.
  4) 계획: 두 번째 접촉점 = 해석식 첫 충돌점 + Δ 표본. 바구니 안(벽에서 margin 안쪽)에 들어가는 비율이
     가장 큰 (설정, 놓는 x·y) 를 고른다. 시행마다 로봇 롤아웃은 실행 1번뿐.
  5) 검증: 고른 계획을 바구니가 있는 물체만 시뮬레이션으로 다시 N번 → 예측 성공 확률, 그리고 실제 로봇 실행.

예) python baek_drop.py calib  --workers 8          (설정당 로봇 던지기 몇 번)
    python baek_drop.py library --drops 100
    python baek_drop.py test   --workers 8          (protocol 15회)
"""
import argparse
import copy
import json
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
BAEK = HERE / "external" / "baek_abc_cem"
sys.path.insert(0, str(BAEK / "src"))

import runtime                                    # noqa: E402
from cem import CandidateTrajectory, SPACES       # noqa: E402
from environment import ORIGIN                    # noqa: E402
from episode import episode                       # noqa: E402
import baek_dt                                    # noqa: E402  ($env:BAEK_DT 가 있으면 timestep 변경)
baek_dt.install()

OUT = HERE / "runs" / ("baek_drop" + baek_dt.SUFFIX)
SCENE = BAEK / "environments" / "beta" / "scene.xml"
R_CYL, H_CYL = 0.016, 0.027           # 반지름, 반높이
SETTINGS = [dict(speed=v, release_height=h) for h in (0.35, 0.25) for v in (0.45, 0.65, 0.85)]
CALIB_PER_SETTING = 4
CALIB_RNG = 4242
SIGMA_FLOOR = dict(p=0.0005, ang=np.deg2rad(0.2), v=0.005, w=0.02)   # 놓는 상태 잡음 하한 (측정 흩어짐 수준)
MARGIN = 0.010                        # 바구니 벽에서 안쪽 여유 [m]
NAMES, LO, HI, _ = SPACES["beta"]
BOUNDS = dict(zip(NAMES, zip(LO, HI)))


# ───────────────────────── 1) 로봇으로 놓는 상태 재기 ─────────────────────────
def robot_throw(params, goal_offset, pose_seed, tag, out_dir):
    """CandidateTrajectory 로 한 번 던지고, 놓는 순간의 원기둥 전체 상태를 같이 기록."""
    env = runtime.make_env("beta", goal_offset)
    coef = copy.deepcopy(runtime.protocol()["coefficients"])
    orig = env.track

    def track():
        orig()
        rel = env.ev["release"]
        if rel is not None and "qpos" not in rel:
            rel["qpos"] = env.data.qpos[env.ball_q:env.ball_q + 7].tolist()
            rel["qvel"] = env.data.qvel[env.ball_d:env.ball_d + 6].tolist()
    env.track = track
    cand = CandidateTrajectory("beta", params)
    out = Path(out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    r = episode("beta", "DROP", coef, pose_seed, out, env=env, policy_factory=lambda _: cand)
    target = np.array([r["goal_policy_frame"][0] + params["release_x_offset"], params["release_y"], params["release_height"]])
    return dict(tag=tag, params=params, goal_offset=list(goal_offset), pose_seed=pose_seed, target=target.tolist(),
                goal=r["goal_policy_frame"], success=bool(r["success"]), failures=r["failures"],
                release=r["events"]["release"], impacts=r["events"]["impacts"], wall_s=time.perf_counter() - t0)


def release_model(rows):
    """놓는 상태(목표 놓는 점 기준)를 놓는 위치 (x, y) 의 1차식으로: 팔을 어디까지 뻗느냐에 따라
    놓는 속도·회전(모멘트)이 달라진다. σ 는 회귀 잔차 (잡음 하한 포함)."""
    S, X = [], []
    for r in rows:
        rel = r["release"]
        if rel is None or "qpos" not in rel:
            continue
        q = np.asarray(rel["qpos"])
        dp = q[:3] - ORIGIN - np.asarray(r["target"])
        S.append(np.r_[dp, q[3:7], rel["qvel"]])
        X.append([1.0, r["target"][0], r["target"][1]])
    S, X = np.array(S), np.array(X)
    beta = np.linalg.lstsq(X, S, rcond=None)[0] if len(S) >= 6 else np.r_[[S.mean(0)], np.zeros((2, S.shape[1]))]
    res = S - X @ beta
    mean = S.mean(0)
    mean[3:7] /= np.linalg.norm(mean[3:7])
    std = res.std(0, ddof=min(len(S) - 1, 3)) if len(S) > 1 else np.zeros(S.shape[1])
    fit = X @ beta
    ang = [2 * np.arccos(min(1.0, abs(float(np.dot(s[3:7], f[3:7] / np.linalg.norm(f[3:7])))))) for s, f in zip(S, fit)]
    return dict(n=len(S), mean=mean.tolist(), beta=beta.tolist(),
                sigma_p=float(max(SIGMA_FLOOR["p"], np.linalg.norm(std[:3]) / np.sqrt(3))),
                sigma_ang=float(max(SIGMA_FLOOR["ang"], np.sqrt(np.mean(np.square(ang))) if len(S) > 1 else 0)),
                sigma_v=float(max(SIGMA_FLOOR["v"], np.linalg.norm(std[7:10]) / np.sqrt(3))),
                sigma_w=float(max(SIGMA_FLOOR["w"], np.linalg.norm(std[10:13]) / np.sqrt(3))),
                raw=S.tolist())


# ───────────────────────── 2) 첫 충돌 해석식 ─────────────────────────
def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def rotvec_mat(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def first_impact(p0, quat, v0, w_local, g=9.81):
    """놓는 상태(정책 좌표 위치) → 첫 beige 충돌 (해석식: 포물선 + 일정 각속도 회전).
    반환: 시각, 그때 중심 xy, 축 기울기, 닿는 부위."""
    R0 = quat_to_mat(quat)
    w = R0 @ np.asarray(w_local)                       # free joint 각속도는 몸체 좌표
    p0, v0 = np.asarray(p0, float), np.asarray(v0, float)

    def low(t):
        a = (rotvec_mat(w * t) @ R0)[:, 2]
        z = p0[2] + v0[2] * t - .5 * g * t * t
        return z - H_CYL * abs(a[2]) - R_CYL * np.sqrt(max(0.0, 1 - a[2] ** 2)), a
    t, dt = 0.0, 1e-3
    while low(t + dt)[0] > 0 and t < 2:
        t += dt
    lo, hi = t, t + dt
    for _ in range(40):
        mid = .5 * (lo + hi)
        lo, hi = (mid, hi) if low(mid)[0] > 0 else (lo, mid)
    _, a = low(hi)
    tilt = float(np.degrees(np.arccos(min(1.0, abs(a[2])))))
    part = "face" if tilt < 3 else ("side" if tilt > 87 else "rim")
    return dict(t=hi, xy=(p0[:2] + v0[:2] * hi).tolist(), tilt_deg=tilt, part=part)


# ───────────────────────── 3) 물체만 떨구기 ─────────────────────────
def object_scene(basket_offset=None):
    """로봇·상자를 뺀 장면. basket_offset 이 None 이면 바구니도 뺀다 (평평한 beige 만)."""
    tree = ET.parse(SCENE)
    root = tree.getroot()
    wb = root.find("worldbody")
    for b in list(wb):
        if b.get("name") in ("link0", "box", "alpha_goal", "beta_bounce_hint") or \
                (basket_offset is None and b.get("name") in ("beta_basket", "beta_target")):
            wb.remove(b)
        elif basket_offset is not None and b.get("name") in ("beta_basket", "beta_target"):
            pos = np.fromstring(b.get("pos"), sep=" ")
            pos[:2] += basket_offset
            b.set("pos", " ".join(map(str, pos)))
    for tag in ("tendon", "equality", "actuator", "keyframe"):
        for n in root.findall(tag):
            root.remove(n)
    con = root.find("contact")
    for n in list(con):
        if n.tag == "exclude" or "box" in (n.get("geom2", "") + n.get("geom1", "")) or \
                (basket_offset is None and "basket" in n.get("geom1", "") + n.get("geom2", "")):
            con.remove(n)
    asset = root.find("asset")
    for n in list(asset):
        if n.tag == "mesh" and n.get("file"):
            asset.remove(n)                               # 로봇 메시 (물체 장면엔 불필요)
    for n in root.iter():
        if n.get("file"):
            n.set("file", str((SCENE.parent / n.get("file")).resolve()))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "obj.xml"
        tree.write(p, encoding="unicode")
        return mujoco.MjModel.from_xml_path(str(p))


class Dropper:
    def __init__(self, basket_offset=None):
        self.m = object_scene(basket_offset)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.q = m.joint("cylinder_free").qposadr[0]
        self.dv = m.joint("cylinder_free").dofadr[0]
        self.cyl = m.geom("cylinder").id
        self.beige = m.geom("beige_platform").id
        self.bfloor = m.geom("beta_basket_floor").id if basket_offset is not None else -1

    def run(self, qpos, qvel, t_max=1.5):
        """원기둥 상태 하나에서 떨군다. env.track 과 같은 규칙 (100 µs 표본, 10 ms 떨어진 뒤 새 충돌)."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.q:self.q + 7] = qpos
        d.qvel[self.dv:self.dv + 6] = qvel
        mujoco.mj_forward(m, d)
        impacts, prev, last = [], False, -1.0
        k = max(1, round(1e-4 / m.opt.timestep))           # 사건 표본 ≈ 100 µs (25 µs 에서 4 스텝)
        while d.time < t_max and len(impacts) < 2:
            mujoco.mj_step(m, d, nstep=k)
            pts, surf = [], None
            for c in d.contact[:d.ncon]:
                g = {int(c.geom1), int(c.geom2)}
                if self.cyl in g:
                    if self.beige in g:
                        surf = surf or "beige"
                        pts.append(np.asarray(c.pos) - ORIGIN)
                    elif self.bfloor in g:
                        surf = "basket_floor"
                        pts.append(np.asarray(c.pos) - ORIGIN)
            now = surf is not None
            if now and not prev and d.time - last > .01:
                p = d.qpos[self.q:self.q + 3] - ORIGIN
                a = quat_to_mat(d.qpos[self.q + 3:self.q + 7])[:, 2]
                loc = quat_to_mat(d.qpos[self.q + 3:self.q + 7]).T @ (np.mean(pts, 0) - p)
                rad, ax = np.hypot(loc[0], loc[1]), abs(loc[2])
                part = "face" if rad < R_CYL - .002 else ("side" if ax < H_CYL - .002 else "rim")
                impacts.append(dict(t=float(d.time), p=p.tolist(), c=np.mean(pts, 0).tolist(),
                                    pts=[q.tolist() for q in pts], surface=surf, part=part,
                                    tilt_deg=float(np.degrees(np.arccos(min(1, abs(a[2])))))))
            if now:
                last = float(d.time)
            prev = now
            if d.qpos[self.q + 2] - ORIGIN[2] < -.05:      # beige 밖으로 떨어짐
                break
        return impacts


def predict_state(rm, target):
    """놓는 위치에서의 평균 놓는 상태 (회귀)."""
    mu = np.array([1.0, target[0], target[1]]) @ np.asarray(rm["beta"])
    mu[3:7] /= np.linalg.norm(mu[3:7])
    return mu


def first_xy(mu, target, g=9.81):
    """빠른 해석식 첫 충돌 (기울기 몇 도라 바로 선 원기둥으로): 놓는 점 → 첫 충돌 중심 xy."""
    p = np.asarray(target) + mu[:3]
    v = mu[7:10]
    t = (v[2] + np.sqrt(v[2] ** 2 + 2 * g * (p[2] - H_CYL))) / g
    return p[:2] + v[:2] * t


def sample_state(rm, target, rng):
    """놓는 상태 분포에서 하나 (target: 정책 좌표 목표 놓는 점)."""
    mu = predict_state(rm, target)
    p = mu[:3] + np.asarray(target) + ORIGIN + rng.normal(0, rm["sigma_p"], 3)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    dq = np.zeros(4)
    mujoco.mju_axisAngle2Quat(dq, axis, rng.normal(0, rm["sigma_ang"]))
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, dq, mu[3:7])
    v = mu[7:10] + rng.normal(0, rm["sigma_v"], 3)
    w = mu[10:13] + rng.normal(0, rm["sigma_w"], 3)
    return np.r_[p, q], np.r_[v, w]


def library_job(k, rm, n, seed):
    """설정 k: 평평한 beige 에 n 번 떨궈 (첫 충돌, 두 번째 접촉) 기록. 놓는 점은 (0, 0, H) 기준."""
    dr = Dropper(None)
    rng = np.random.default_rng(seed)
    target = [-0.15, 0.10, SETTINGS[k]["release_height"]]
    rows, t0 = [], time.perf_counter()
    for _ in range(n):
        qp, qv = sample_state(rm, target, rng)
        imp = dr.run(qp, qv)
        rows.append(dict(impacts=imp))
    mu = predict_state(rm, target)
    nominal = first_impact(mu[:3] + target, mu[3:7], mu[7:10], mu[10:13])
    return dict(k=k, setting=SETTINGS[k], target=target, nominal_first=nominal, drops=rows,
                wall_s=time.perf_counter() - t0)


# ───────────────────────── 4) 계획 ─────────────────────────
def bounce_samples(lib):
    """첫 충돌 중심 → 두 번째 접촉점 변위 Δ (xy) 표본과, 해석식 첫 충돌의 맞춤 오차."""
    D, err = [], []
    for r in lib["drops"]:
        imp = r["impacts"]
        if len(imp) >= 1:
            err.append(np.asarray(imp[0]["p"][:2]) - lib["nominal_first"]["xy"])
        if len(imp) >= 2:
            D.append(np.asarray(imp[1]["c"][:2]) - imp[0]["p"][:2])
        else:
            D.append(np.array([np.nan, np.nan]))     # 두 번째 접촉 없음 (밖으로 떨어짐 등) = 실패 표본
    return np.array(D), np.array(err)


STABLE_W = 0.0      # >0: 해석식 안정성 항 (첫 충돌 기울기 [deg] 당 감점). test --stable 로 켠다.


def plan_for_goal(libs, goal, models=None, goal_offset=None, top=10, n_mc=40):
    """1단계: 각 설정·놓는 x 오프셋·y 격자에서 (해석식 첫 충돌 + 라이브러리 Δ) 로 P(바구니 안) 를 매긴다.
    2단계: 상위 후보만 바구니가 있는 물체 장면에서 n_mc 번 떨궈 (벽 넘기 포함) P 최대를 고른다."""
    half = np.array([0.065, 0.075]) - MARGIN
    cands = []
    for lib in libs:
        D, _ = bounce_samples(lib)
        rm = models[lib["k"]] if models else None
        H = SETTINGS[lib["k"]]["release_height"]
        for xo in np.linspace(*BOUNDS["release_x_offset"], 17):
            for y in np.linspace(*BOUNDS["release_y"], 29):
                tgt = np.array([goal[0] + xo, y, H])
                if rm is not None:
                    f = first_xy(predict_state(rm, tgt), tgt)
                else:
                    f = tgt[:2] + np.asarray(lib["nominal_first"]["xy"]) - np.asarray(lib["target"][:2])
                second = f + D
                p = float(np.mean(np.all(np.abs(second - goal) <= half, axis=1)))
                cands.append(dict(score=p - 1e-3 * (abs(xo) / .08), P=p, k=lib["k"], x_off=float(xo), y=float(y)))
    cands.sort(key=lambda c: -c["score"])
    if STABLE_W > 0 and models is not None:
        # 안정적으로 닿는 놓기: 상위 후보마다 해석식 첫 충돌(포물선 + 회전)의 축 기울기를 구해 감점.
        # 기울기가 작을수록 바닥면으로 평평하게 닿아 튐이 덜 흩어진다고 본다.
        pool = cands[:60]
        for c in pool:
            s_ = SETTINGS[c["k"]]
            tgt = np.array([goal[0] + c["x_off"], c["y"], s_["release_height"]])
            mu = predict_state(models[c["k"]], tgt)
            fi = first_impact(mu[:3] + tgt, mu[3:7], mu[7:10], mu[10:13])
            c["tilt"] = fi["tilt_deg"]
            c["score"] = c["P"] - STABLE_W * fi["tilt_deg"]
        pool.sort(key=lambda c: -c["score"])
        cands = pool
    best = cands[0]
    if models is not None and goal_offset is not None:
        for c in cands[:top]:
            s = SETTINGS[c["k"]]
            prm = dict(speed=s["speed"], release_y=c["y"], release_height=s["release_height"],
                       release_x_offset=c["x_off"], open_delay=0.0)
            c["P_mc"] = verify_job(prm, goal, goal_offset, models[c["k"]], n_mc, 11)
        best = max(cands[:top], key=lambda c: (c["P_mc"] - STABLE_W * c.get("tilt", 0.0), c["P"]))
    s = SETTINGS[best["k"]]
    params = dict(speed=s["speed"], release_y=best["y"], release_height=s["release_height"],
                  release_x_offset=best["x_off"], open_delay=0.0)
    return best, params


def verify_job(params, goal, goal_offset, rm, n, seed):
    """고른 계획을 바구니가 있는 물체 장면에서 n 번 → 예측 성공 확률 (원래 판정과 같은 규칙)."""
    dr = Dropper(np.asarray(goal_offset))
    rng = np.random.default_rng(seed)
    target = [goal[0] + params["release_x_offset"], params["release_y"], params["release_height"]]
    half = np.array([0.065, 0.075])
    ok = 0
    for _ in range(n):
        imp = dr.run(*sample_state(rm, target, rng))
        if len(imp) >= 2 and imp[0]["surface"] == "beige" and imp[1]["surface"] == "basket_floor" and \
                any(np.all(np.abs(np.asarray(q[:2]) - goal) <= half + 1e-9) for q in imp[1]["pts"]):
            ok += 1
    return ok / n


# ───────────────────────── 실행 단계 ─────────────────────────
def cmd_calib(a):
    """1차: 놓는 y 0~0.15 (설정당 4번). --extend: 2차로 놓는 y 0.10~0.20, x 오프셋 ±0.08 (설정당 4번 더)."""
    rng = np.random.default_rng(CALIB_RNG + (1 if a.extend else 0))
    jobs = []
    for k, s in enumerate(SETTINGS):
        for i in range(CALIB_PER_SETTING):
            off = (float(rng.uniform(-.04, .04)), float(rng.uniform(-.05, .03)))
            ylo, yhi, xr = (0.10, 0.20, .08) if a.extend else (0.0, 0.15, .06)
            params = dict(speed=s["speed"], release_y=float(rng.uniform(ylo, yhi)), release_height=s["release_height"],
                          release_x_offset=float(rng.uniform(-xr, xr)), open_delay=0.0)
            jobs.append((params, off, int(rng.integers(1, 10 ** 6)), f"s{k}_{i + (CALIB_PER_SETTING if a.extend else 0)}"))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(robot_throw, *zip(*jobs), [str(OUT / "calib")] * len(jobs)))
    if a.extend:
        rows = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))["rows"] + rows
    models = {}
    for k in range(len(SETTINGS)):
        sub = [r for r in rows if r["tag"].startswith(f"s{k}_")]
        models[k] = release_model(sub)
        rm = models[k]
        print(f"설정 {k} {SETTINGS[k]}: 놓는 상태 {rm['n']}개, σ 위치 {rm['sigma_p'] * 1000:.1f} mm, 자세 "
              f"{np.degrees(rm['sigma_ang']):.1f}°, 속도 {rm['sigma_v']:.3f} m/s, 각속도 {rm['sigma_w']:.2f} rad/s, "
              f"평균 각속도 {np.round(rm['mean'][10:13], 2).tolist()}, 로봇 성공 {sum(r['success'] for r in sub)}/{len(sub)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calib.json").write_text(json.dumps(dict(rows=rows, models=models), indent=1, default=float), encoding="utf-8")
    print(f"저장 {OUT / 'calib.json'} ({time.perf_counter() - t0:.0f}s, 로봇 롤아웃 {len(rows)})")


def cmd_library(a):
    cal = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))
    models = {k: release_model([r for r in cal["rows"] if r["tag"].startswith(f"s{k}_")]) for k in range(len(SETTINGS))}
    cal["models"] = models                                 # 잡음 하한을 바꾸면 다시 계산
    (OUT / "calib.json").write_text(json.dumps(cal, indent=1, default=float), encoding="utf-8")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        libs = list(pool.map(library_job, list(models), [models[k] for k in models], [a.drops] * len(models),
                             [100 + k for k in models]))
    for lib in libs:
        D, err = bounce_samples(lib)
        parts = [r["impacts"][0]["part"] for r in lib["drops"] if r["impacts"]]
        okD = D[~np.isnan(D[:, 0])]
        print(f"설정 {lib['k']} {lib['setting']}: {a.drops}번 {lib['wall_s']:.0f}s, 해석식 첫 충돌 오차 "
              f"{100 * np.mean(np.linalg.norm(err, axis=1)):.2f} cm (예측 부위 {lib['nominal_first']['part']}, "
              f"기울기 {lib['nominal_first']['tilt_deg']:.1f}°), 실제 부위 "
              f"{ {p: parts.count(p) for p in set(parts)} }, Δ 평균 {np.round(100 * okD.mean(0), 1).tolist()} cm, "
              f"σ {np.round(100 * okD.std(0), 1).tolist()} cm, 두 번째 접촉 없음 {int(np.isnan(D[:, 0]).sum())}")
    (OUT / "library.json").write_text(json.dumps(libs, default=float), encoding="utf-8")
    print(f"저장 {OUT / 'library.json'} ({time.perf_counter() - t0:.0f}s)")


def test_job(name, trial, libs, models, n_verify, stable_w=0.0):
    global STABLE_W
    STABLE_W = stable_w
    env = runtime.make_env("beta", trial["goal_offset_m"])
    goal = np.asarray(env.meta["regions"]["beta_target"]["center_m"][:2]) - ORIGIN[:2]
    t0 = time.perf_counter()
    best, params = plan_for_goal(libs, goal, models, trial["goal_offset_m"])
    t_plan = time.perf_counter() - t0
    p_ver = verify_job(params, goal, trial["goal_offset_m"], models[best["k"]], n_verify, 7)    # 독립 표본으로 다시
    r = robot_throw(params, trial["goal_offset_m"], trial["pose_seed"], name, str(OUT / ("test_stable" if stable_w else "test")))
    err = None
    if len(r["impacts"]) >= 2:
        err = float(np.linalg.norm(np.asarray(r["impacts"][1]["p"][:2]) - goal))
    return dict(trial=name, tilt_deg=best.get("tilt"), P_library=best["P"], P_mc=best.get("P_mc"), P_verify=p_ver, setting=best["k"], params=params,
                success=r["success"], failures=r["failures"], second_err_m=err, plan_s=t_plan, robot_s=r["wall_s"],
                impacts=r["impacts"], release=r["release"])


def cmd_test(a):
    cal = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))
    models = {int(k): v for k, v in cal["models"].items()}
    libs = json.loads((OUT / "library.json").read_text(encoding="utf-8"))
    trials = runtime.protocol()["trials"]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        futs = {name: pool.submit(test_job, name, t, libs, models, a.verify, a.stable) for name, t in trials.items()}
        rows = []
        for name, f in futs.items():
            r = f.result()
            rows.append(r)
            print(f"[{time.perf_counter() - t0:5.0f}s] {name}: {'성공' if r['success'] else '실패'} "
                  f"P_lib {r['P_library']:.2f} P_verify {r['P_verify']:.2f} 설정 {r['setting']} "
                  f"x_off {r['params']['release_x_offset']:+.3f} y {r['params']['release_y']:.3f} "
                  f"{r['failures']}", flush=True)
    k = sum(r["success"] for r in rows)
    print(f"β 확률 계획: {k}/{len(rows)}, 시행당 로봇 롤아웃 1 (+ 공용 보정 {len(cal['rows'])}회)")
    (OUT / ("test_stable.json" if a.stable else "test.json")).write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["calib", "library", "test", "time"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--drops", type=int, default=100)
    ap.add_argument("--verify", type=int, default=50)
    ap.add_argument("--extend", action="store_true", help="calib: 먼 놓는 위치로 보정 던지기 추가")
    ap.add_argument("--stable", type=float, default=0.0, help="test: 해석식 안정 착지 항 가중치 (기울기 1° 당 감점)")
    a = ap.parse_args()
    if a.stage == "time":
        dr = Dropper(None)
        q = np.r_[np.array([-0.07, 0.17, 0.35]) + ORIGIN, 1, 0, 0, 0]
        t0 = time.perf_counter()
        imp = dr.run(q, np.r_[0, .65, 0, 0, 0, 0])
        print(f"물체만 떨구기 1회 {time.perf_counter() - t0:.2f}s", [(i["surface"], i["part"], np.round(i["p"], 3).tolist()) for i in imp])
        print("해석식 첫 충돌", first_impact([-0.07, 0.17, 0.35], [1, 0, 0, 0], [0, .65, 0], [0, 0, 0]))
        return
    {"calib": cmd_calib, "library": cmd_library, "test": cmd_test}[a.stage](a)


if __name__ == "__main__":
    main()
