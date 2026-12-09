"""15.2° 검증 오차 원인 분석: 마찰이 속도에 따라 변하는가 (Stribeck 경향: 느리면 마찰 큼).

1) 원래 트윈(마찰 상수)으로 4개 높이의 예측 vs 실측 + 경사판 끝 속도
2) 마찰 μ(v) = μ0 · (1 − a · v) 를 경사판·바닥에 같이 (a 하나 추가: 빠를수록 마찰 작음)
   보정 = 17.4°·20.0° (원래와 같음) + a 는 22.7° 로, 검증 = 15.2°
결과 → ramp_speed.json
"""
import json

import mujoco
import numpy as np
from scipy.optimize import minimize

import twin

OBS = {210: 0.0447, 239: 0.16616, 274: 0.2793, 309: 0.57937}
V_S = 0.3


def sim(book, mr, mf, a=0.0):
    m = mujoco.MjModel.from_xml_string(twin.block_xml(twin.ramp_angle(book), mr, mf))
    d = mujoco.MjData(m)
    ramp, floor = m.geom("ramp").id, m.geom("floor").id
    still, vmax, vend = 0, 0.0, None
    for k in range(int(6.0 / twin.DT)):
        v = float(np.linalg.norm(d.qvel[:3]))
        f = max(1 - a * v, 0.2)
        m.geom_friction[ramp, 0], m.geom_friction[floor, 0] = mr * f, mf * f
        mujoco.mj_step(m, d)
        vmax = max(vmax, v)
        if vend is None and d.qpos[0] < 0:
            vend = v
        still = still + 1 if v < 1e-3 else 0
        if still > int(0.2 / twin.DT):
            break
    return -d.qpos[0], vmax


def main():
    r = json.load(open("results.json", encoding="utf-8"))["block"]["two"]
    mr, mf = r["mu_ramp"], r["mu_floor"]
    out = {"const": {}, "speed": {}}
    for b in OBS:
        D, v = sim(b, mr, mf)
        out["const"][b] = dict(real=OBS[b], twin=D, vmax=v)
        print(f"상수 μ  {b} mm: 실측 {100 * OBS[b]:.1f} cm, 트윈 {100 * D:.1f} cm, 최고 속도 {v:.2f} m/s")

    def loss(p):
        mr_, mf_, a = p
        if a < 0 or mr_ <= 0 or mf_ <= 0 or mr_ >= np.tan(twin.ramp_angle(239)):
            return 1e3
        return sum((sim(b, mr_, mf_, a)[0] - OBS[b]) ** 2 for b in (239, 274, 309))

    best = minimize(loss, [mr * 1.05, mf * 1.05, 0.1], method="Nelder-Mead",
                    options=dict(xatol=1e-4, fatol=1e-8, maxiter=200))
    mr2, mf2, a = best.x
    out["fit"] = dict(mu_ramp0=mr2, mu_floor0=mf2, a=a, v_s=V_S)
    print(f"속도 의존 μ: μ_ramp0 {mr2:.3f}, μ_floor0 {mf2:.3f}, a {a:.3f} /(m/s) (1 m/s 에서 {100 * a:.0f} % 작음)")
    for b in OBS:
        D, v = sim(b, mr2, mf2, a)
        out["speed"][b] = dict(real=OBS[b], twin=D, vmax=v)
        print(f"속도 μ  {b} mm: 실측 {100 * OBS[b]:.1f} cm, 트윈 {100 * D:.1f} cm")
    json.dump(out, open("ramp_speed.json", "w"), indent=1)


if __name__ == "__main__":
    main()
