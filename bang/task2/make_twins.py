"""Task 1 보정값 → Task 2 트윈 json (twins/bang_pla.json, twins/seok.json).

두 트윈 모두 Task 1 과 같은 timestep 0.5 ms 를 쓴다 (README 3절 (b)).
- 방성진 (PLA 블록·공, task1_pla/results.json): 블록 μ = 바닥 마찰(마찰 둘 보정), 공은 반발계수 e 를 맞춘다.
  Task 1 공 보정은 양수 solref(시간상수 1 ms, timestep 0.01 ms)라 0.5 ms 에서 그대로 못 쓴다
  → 음수 solref(강성 k 고정)로 바꾸고 감쇠 b 를 β 놓는 높이 낙하에서 e 가 같아지도록 다시 맞춘다.
- 석찬희 (Digital_Twin_Final_SCH Task 1 보정): μ = 0.2241, 공 solref (−20000, −8.27). timestep 이 같아 그대로 쓴다.
사용: python make_twins.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from env import Task2Env
from policies import BetaThrow
from probe import drop_ball
from twin import TWIN_DIR, load_twin

HERE = Path(__file__).resolve().parent
TASK1 = HERE.parent / "task1_pla"
DT = 0.0005
K_BALL = 20000.0     # 음수 solref 강성. 석찬희 트윈과 같은 값 (영상으로는 강성이 안 정해진다: 석찬희 Task 1/README)


def bang():
    res = json.loads((TASK1 / "results.json").read_text(encoding="utf-8"))
    mu = res["block"]["two"]["mu_floor"]
    e_target = res["ball"]["e"]
    twin = {
        "_note": "방성진 Task 1 (12-08 재촬영). 블록 50x50x30 mm PLA 89.6 g, 공 지름 50 mm PLA 78.2 g (속 찬 공으로 둠). "
                 "블록 μ = mu_floor (마찰 둘 보정), 공 b 는 make_twins.py 가 e 에 맞춤.",
        "name": "bang_pla",
        "timestep": DT,
        "block": {"size": [0.050, 0.050, 0.030], "mass": 0.089566, "friction": round(mu, 4), "solref": [0.004, 1.0]},
        "ball": {"radius": 0.025, "mass": 0.078191, "hollow": False, "friction": 1.0, "solref": [-K_BALL, None]},
        "_task1": {"mu_floor": mu, "mu_ramp": res["block"]["two"]["mu_ramp"], "e": e_target},
    }

    def e_of(b):
        tw = load_twin_dict(twin)
        tw["ball"]["solref"] = [-K_BALL, -b]
        env = Task2Env("beta", tw)
        h = BetaThrow.H_REL - env.info["ball_radius"]
        apex, _, _ = drop_ball(env, h)
        env.close()
        return float(np.sqrt(apex / h))

    b = brentq(lambda b: e_of(b) - e_target, 1.0, 80.0, xtol=1e-3)
    twin["ball"]["solref"] = [-K_BALL, -round(b, 3)]
    print(f"bang_pla: μ {mu:.4f}, e 목표 {e_target:.3f} → b {b:.3f} (e {e_of(b):.3f})")
    return twin


def seok():
    return {
        "_note": "석찬희 Task 1 (Digital_Twin_Final_SCH 보정값). 블록 43x18x12 mm 13 g, 공 지름 40 mm 2.7 g (속 빈 공).",
        "name": "seok",
        "timestep": DT,
        "block": {"size": [0.043, 0.018, 0.012], "mass": 0.013, "friction": 0.2241, "solref": [0.005, 1.0]},
        "ball": {"radius": 0.020, "mass": 0.0027, "hollow": True, "friction": 0.3, "solref": [-20000, -8.27]},
    }


def load_twin_dict(over):
    from twin import DEFAULT, _merge
    import copy
    return _merge(copy.deepcopy(DEFAULT), {k: v for k, v in over.items() if not k.startswith("_")})


def main():
    for twin in (bang(), seok()):
        path = TWIN_DIR / f"{twin['name']}.json"
        path.write_text(json.dumps(twin, indent=1, ensure_ascii=False), encoding="utf-8")
        load_twin(twin["name"])     # 읽기 확인
        print(f"저장: {path}")


if __name__ == "__main__":
    main()
