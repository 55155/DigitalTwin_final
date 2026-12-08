"""김선태 방법(데이터 기반 휴리스틱 탐색)을 우리 트윈·물체에 그대로 적용한다.

원본: digital-twin-suntaekim/src/dtwin/evaluation.py (`plan`, `random_action`, `score`, METHODS).
1. 해석식으로 초기 행동(seed action)을 만든다. 여기서는 우리 policies.py 의 해석식 플래너 값.
2. 플래너 트윈에서 롤아웃을 반복한다. 앞 절반은 초기 행동 주변을 넓게(거친 탐색),
   뒤 절반은 지금까지 가장 좋은 행동 주변을 0.38 배 폭으로(세밀한 탐색) 무작위로 뽑는다.
3. 점수(성공이면 목표 오차, 실패면 실패 종류별 벌점 + 오차)가 가장 낮은 행동을 고른다.
   12번째 이후 롤아웃이 성공하고 점수 ≤ 1.2 cm 면 일찍 멈춘다 (원본과 같음, 최대 80회).
4. 고른 행동을 평가 트윈에서 한 번 실행해 성공 여부를 잰다.

원본과 다른 점 (물체·로봇 스크립트가 달라서 바꾼 것):
- 행동 파라미터: 원본 Push(speed, distance, direction_offset) → α (v, stroke, dir).
  원본 Launch(height, speed, range, open_fraction, direction_offset) → β (H, v, y_rel, open_dt, dir).
  탐색 폭·범위는 원본 숫자를 쓰고, 단위가 다른 항목(stroke, y_rel, open_dt)만 우리 장면에 맞췄다.
- 점수의 실패 항목은 우리 env.result() 필드로 옮겼다.
"""
import copy
from dataclasses import dataclass

import numpy as np

from control import IKController
from env import Task2Env
from policies import NOMINAL, POLICIES

# ablation 축: (플래너 물리가 보정값인가, 롤아웃 탐색을 하는가) — 원본 METHODS 와 같은 4개
METHODS = {
    "baseline": (False, False),     # 보정 안 한 물리 + 해석식 그대로
    "variant_a": (True, False),     # 보정 물리 + 해석식 그대로 (= 우리 해석적 방법 ABC)
    "variant_b": (False, True),     # 보정 안 한 물리 트윈에서 탐색
    "ours": (True, True),           # 보정 물리 트윈에서 탐색 (김선태 방법)
}

# (키, 탐색 폭, 하한, 상한). None 상한은 초기값에 따라 정한다.
SPACE = {
    "alpha": [("v", .28, .20, 1.10), ("stroke", .07, 0.0, None), ("dir", .23, -.40, .40)],
    "beta": [("H", .085, .16, .41), ("v", .24, .28, 1.16), ("y_rel", .07, -.10, .20),
             ("open_dt", .03, -.05, .08), ("dir", .24, -.42, .42)],
}
FINE_SCALE = .38
EARLY_STOP = dict(min_index=11, max_score=.012)


def default_twin(twin):
    """보정 안 한 물리: MuJoCo 기본 접촉 (마찰 1, solref 0.02 1). 기하·질량은 같다."""
    tw = copy.deepcopy(twin)
    tw["name"] = twin["name"] + "_default"
    for k in ("block", "ball"):
        tw[k]["friction"] = 1.0
        tw[k]["solref"] = [0.02, 1.0]
    return tw


def random_action(task, center, seed_act, rng, fine):
    scale = FINE_SCALE if fine else 1.0
    out = dict(center)
    for key, spread, lo, hi in SPACE[task]:
        if hi is None:                      # stroke 상한: 원본 distance 상한 max(.25, 1.8 × 초기값) 과 같은 규칙
            hi = max(.25, seed_act[key] * 1.8)
        out[key] = float(np.clip(center[key] + scale * spread * rng.uniform(-1, 1), lo, hi))
    return out


def score(task, r):
    """낮을수록 좋다. 성공 = 목표 오차 [m]. 실패는 1 이상 (원본 score 의 구조)."""
    if task == "alpha":
        if r["success"]:
            return r["err"]
        if not r["released"]:
            return 4.0 + min(2.0, r["err"])
        return 1.0 + r["err"]
    final_err = float(np.linalg.norm(np.array(r["final"][:2]) - r["goal"]))
    if r["success"]:
        return final_err
    if r["release"] is None:
        return 4.0 + min(2.0, final_err)
    if r["bounces_before_basket"] == 1 and r["second_impact_err"] is not None:
        return 1.0 + r["second_impact_err"] + .25 * min(.4, final_err)
    bounces = r["bounces_before_basket"] if r["bounces_before_basket"] is not None else len(r["bounce_pts"])
    return 2.0 + .15 * min(4, abs(bounces - 1)) + min(.7, final_err)


@dataclass
class Sim:
    """트윈 하나 × 작업 하나의 환경과 IK 제어기."""
    env: Task2Env
    ctl: IKController

    @classmethod
    def make(cls, task, twin, render=None):
        env = Task2Env(task, twin, render=render)
        return cls(env, IKController(env.model))

    def run(self, coef, act, seed, record=False):
        from evaluate import run_episode
        return run_episode(self.env, POLICIES[self.env.task](coef, act), self.ctl, seed, record=record)


def seed_action(sim, coef, seed):
    """해석식 플래너가 정하는 행동 (탐색 시작점). 정책 reset 만 돌려 값을 읽는다."""
    policy = POLICIES[sim.env.task](coef)
    obs = sim.env.reset(seed)
    policy.reset(sim.env, obs)
    return policy.seed_act


def plan(sim, coef, seed, budget, start=None):
    """원본 plan() 과 같은 순서: 0번 = 초기 행동, 앞 절반 거친 탐색, 뒤 절반 세밀한 탐색.
    start: 초기 행동을 바꿔 넣을 때 (잔차 플래너 행동에서 짧게 탐색). 없으면 해석식."""
    task = sim.env.task
    rng = np.random.default_rng(seed)
    start = {**seed_action(sim, coef, seed), **(start or {})}
    best, best_score, records = start, float("inf"), []
    for i in range(budget):
        fine = i >= max(1, budget // 2)
        act = start if i == 0 else random_action(task, best if fine else start, start, rng, fine)
        r = sim.run(coef, act, seed)
        s = score(task, r)
        records.append(dict(candidate=i, score=s, success=r["success"], act=act))
        if s < best_score:
            best, best_score = act, s
        if i >= EARLY_STOP["min_index"] and r["success"] and s <= EARLY_STOP["max_score"]:
            break
    return best, records


def coefs_for(twin):
    from probe import planner_coefs
    coefs, meas = planner_coefs(twin)
    return dict(default=dict(NOMINAL), calibrated=coefs["ABC"]), meas
