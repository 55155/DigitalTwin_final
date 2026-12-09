"""백승렬 환경 timestep 변경 (원본 25 µs → 기본 200 µs). 원본 파일은 건드리지 않는다.

기본 200 µs (접촉 시간상수 0.8 ms ≥ 2·dt 라 접촉 설정은 그대로).
바꾸기: $env:BAEK_DT = "0.0005"   원본 25 µs: $env:BAEK_DT = "0"
baek_drop.py / baek_slide.py 가 import 할 때 적용된다:
  1) 백승렬 장면(timestep 2.5e-5)으로 만든 모든 MjModel 의 timestep 을 BAEK_DT 로.
  2) 시간상수가 2·BAEK_DT 보다 짧은 접촉쌍(원기둥·상자 ↔ beige 받침대·바구니, 0.8 ms)은 MuJoCo 가 어차피
     2·dt 로 늘리므로 명시적으로 2·dt 로 두고, 감쇠비 ζ 를 다시 맞춘다: 평평한 beige 에 수직으로 떨군
     반발계수 e (튀어 오르는 속도 / 떨어지는 속도) 가 원본 25 µs 와 같도록 (brentq). 결과 runs/baek_dt_fit.json.
     (나머지 접촉: 경사면 10 ms, 로봇 20 ms → 그대로.)
  3) 백승렬 env 의 사건 기록(100 µs 마다)을 timestep 이 커지면 매 스텝으로.
맞추기: python baek_dt.py fit      확인: python baek_dt.py check
"""
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
FIT = HERE / "runs" / "baek_dt_fit.json"
SRC_DT = 2.5e-5
DT = float(os.environ.get("BAEK_DT", "0.0002") or 0)
SUFFIX = f"_{round(DT * 1e6)}us" if DT else ""     # 결과 폴더 구분 (runs/baek_drop_500us …)
_load = mujoco.MjModel.from_xml_path
_ZETA = None
_TC = None          # 맞추기용 덮어쓰기


def _zeta():
    global _ZETA
    if _ZETA is None:
        _ZETA = json.loads(FIT.read_text())["zeta"] if FIT.exists() else {}
    return _ZETA


def retime(m, dt, zeta=None, tc=None):
    """백승렬 장면 모델 m 을 timestep dt 로. zeta: {'cylinder': ζ, 'box': ζ} (없으면 원래 ζ), tc: 새 시간상수."""
    if abs(m.opt.timestep - SRC_DT) > 1e-12:
        return m
    m.opt.timestep = dt
    if zeta is None:
        zeta = _zeta()
        tc = tc or _TC or (json.loads(FIT.read_text())["tc"] if FIT.exists() else None)
    tc = tc or 2 * dt
    for i in range(m.npair):
        tc0, dr = m.pair_solref[i]
        if 0 < tc0 < 2 * dt:
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, i) or ""
            kind = "cylinder" if "cylinder" in name else "box"
            m.pair_solref[i] = [tc, zeta.get(kind, dr)]
    return m


def _patched_load(path, *a, **k):
    return retime(_load(path, *a, **k), DT)


def install():
    """BAEK_DT 가 켜져 있으면 모델 로드·env 사건 기록을 바꾼다 (import 후 한 번)."""
    if not DT:
        return
    mujoco.MjModel.from_xml_path = staticmethod(_patched_load)
    import environment

    def advance(self, ctrl):
        self.data.ctrl[:] = ctrl
        k = max(1, round(1e-4 / self.model.opt.timestep))          # 사건 기록 간격 ≈ 100 µs (최소 매 스텝)
        for _ in range(round(self.dt / (k * self.model.opt.timestep))):
            mujoco.mj_step(self.model, self.data, nstep=k)
            self.track()
    environment.CalibratedTaskEnv.advance = advance


# ───────────────────────── 맞추기 ─────────────────────────
def _scene(kind):
    """평평한 beige 위 물체 하나만 있는 장면 (원본 timestep)."""
    import baek_drop
    import baek_slide
    m = baek_drop.object_scene(None) if kind == "cylinder" else baek_slide.open_scene_xml("beta", (0, 0))
    m.opt.timestep = SRC_DT                    # install() 이 켜져 있어도 원본에서 출발
    return m


TC = 3e-3          # 새 시간상수: 500 µs 에서 1 ms(=2·dt) 는 반발이 불안정, 4 ms 는 침투가 커서 3 ms
GAPS = np.linspace(0.002, 0.0035, 8)      # 충돌 순간이 스텝 사이 어디에 걸리는지(위상) 평균용
SPEEDS = (1.0, 2.0, 3.0)


def restitution(kind, dt, zeta=None, v0=2.0, tc=None, gap=0.002):
    """원기둥은 바닥면, 상자는 아랫면으로 beige 에 속도 v0 로 수직 충돌 → e = 튀어 오른 속도 / v0."""
    m = _scene(kind)
    if dt != SRC_DT:
        retime(m, dt, zeta or {}, tc)
    d = mujoco.MjData(m)
    j = m.joint("cylinder_free" if kind == "cylinder" else "box_free")
    q, dv = j.qposadr[0], j.dofadr[0]
    half = m.geom(kind).size[1] if kind == "cylinder" else m.geom(kind).size[2]
    d.qpos[q:q + 7] = [-0.30, -0.03, 0.047 + half + gap, 1, 0, 0, 0]
    d.qvel[dv:dv + 6] = [0, 0, -v0, 0, 0, 0]
    mujoco.mj_forward(m, d)
    hit, pen = False, 0.0
    while d.time < 0.2:
        mujoco.mj_step(m, d)
        if d.ncon:
            hit = True
            pen = max(pen, -min(c.dist for c in d.contact[:d.ncon]))
        elif hit:
            return float(d.qvel[dv + 2] / v0), pen
    return float("nan"), pen


def e_stats(kind, dt, zeta=None, tc=None):
    r = np.array([restitution(kind, dt, zeta, v, tc, g) for v in SPEEDS for g in GAPS])
    return float(r[:, 0].mean()), float(r[:, 0].std()), float(r[:, 1].max())


def fit():
    from scipy.optimize import brentq
    dt = DT or 5e-4
    out = dict(src_dt=SRC_DT, dt=dt, tc=TC, zeta={}, zeta_src={}, src={}, new={})
    for kind in ("cylinder", "box"):
        m = _scene(kind)
        out["zeta_src"][kind] = float(m.pair_solref[m.pair(f"{kind}_beige_drop").id, 1])
        out["src"][kind] = e_stats(kind, SRC_DT)
        z = brentq(lambda z: e_stats(kind, dt, {kind: z}, TC)[0] - out["src"][kind][0], 0.25, 0.6, xtol=2e-4)
        out["zeta"][kind] = float(z)
        out["new"][kind] = e_stats(kind, dt, {kind: z}, TC)
        (e0, s0, p0), (e1, s1, p1) = out["src"][kind], out["new"][kind]
        print(f"{kind}: 25 µs ζ {out['zeta_src'][kind]:.3f} e {e0:.3f} ± {s0:.3f}, 최대 침투 {1e3 * p0:.2f} mm  →  "
              f"{1e6 * dt:.0f} µs (τ {1e3 * TC:.0f} ms) ζ {z:.3f} e {e1:.3f} ± {s1:.3f}, 최대 침투 {1e3 * p1:.2f} mm")
    FIT.parent.mkdir(exist_ok=True)
    FIT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    if sys.argv[1:] == ["fit"]:
        t0 = time.time()
        fit()
        print(f"{time.time() - t0:.0f}s")
