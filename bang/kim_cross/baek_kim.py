"""김선태 방법(롤아웃 무작위 탐색)을 백승렬 환경(DigitalTwin_ABC_CEM)에 적용한다.

백승렬 환경: 경사 0°/10° 위 빨간 상자 밀기(α), 원기둥 집어 던져 한 번 튀겨 2 cm 바구니(β). physics 25 µs.
원본 프로젝트는 한글 경로에서 MuJoCo 메시를 못 읽어 external/baek_abc_cem 에 복사해 쓴다 (코드 수정 없음).

그대로 쓰는 것 (백승렬): 장면·물성, 행동 파라미터화(cem.CandidateTrajectory), 후보 평가(clone_env + rollout),
  실행·판정(episode.episode, env.result), 초기 조건(experiments/protocol.json 15회 × 3 장면).
김선태 방법으로 바꾸는 것: 후보를 고르는 탐색. CEM(16 × 3 세대, elite 평균·분산 갱신) 대신
  초기 행동 → 앞 절반은 초기 행동 주변 넓게, 뒤 절반은 최고 행동 주변 0.38 배 폭으로 무작위, 점수 최소 선택,
  12번째 이후 성공·1.2 cm 이하면 조기 종료 (digital-twin-suntaekim/src/dtwin/evaluation.py plan()).
  롤아웃 예산은 CEM 과 같은 48회로 맞춰 탐색 방법만 비교한다 (원본 최대 80회는 25 µs 장면에서 너무 느림).

탐색 폭: 원본 숫자가 있는 항목은 그대로(속도 .28/.24, 거리 .07, 방향 .23, 높이 .085, 놓는 지점 .07),
  원본에 없는 항목(가속도, 밀기 높이, 놓는 x, 여는 시각)은 원본 폭이 범위의 약 1/3 인 것에 맞춰 범위의 1/3.
초기 행동: 백승렬 ABC 해석식 플래너의 값 (원본에서 해석식 seed_action 을 쓰는 것과 같게).
  α: speed = ABC v, stroke = ABC stroke, 가속도 4 (ABC A_ACC), 방향 0, 높이 = ABC 밀기 높이.
  β: speed = ABC v, 놓는 지점 y·높이 = ABC Y_REL·H_REL, x 오프셋 0, 여는 시각 0.

BANGKIM (방성진 + 김선태): 초기 행동만 방성진 방법(해석식 + Δ)이 고른 행동으로 바꾸고, 탐색은 그대로.
  예) python baek_kim.py --cases beta --methods BANGKIM --budget 24 --out runs/baek_bangkim
예) python baek_kim.py --cases alpha_0 alpha_10 beta --groups both --workers 10
"""
import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
BAEK = HERE / "external" / "baek_abc_cem"
sys.path.insert(0, str(BAEK / "src"))

import runtime                                                     # noqa: E402  (백승렬 코드)
from cem import SPACES, CandidateTrajectory, clone_env, rollout     # noqa: E402
from policies import FINGER_BELOW                                    # noqa: E402
from episode import episode                                         # noqa: E402

KIM_SPREAD = {
    "alpha": {"speed": .28, "stroke": .07, "acceleration": None, "heading": .23, "height": None},
    "beta": {"speed": .24, "release_y": .07, "release_height": .085, "release_x_offset": None, "open_delay": None},
}
FINE_SCALE = .38
EARLY_STOP = dict(min_index=11, max_score=.012)


def space(task):
    names, lo, hi, init = SPACES[task]
    spread = [KIM_SPREAD[task][n] if KIM_SPREAD[task][n] is not None else (h - l) / 3 for n, l, h in zip(names, lo, hi)]
    return names, np.array(lo, float), np.array(hi, float), np.array(init, float), np.array(spread)


def kim_score(task, r):
    """원본 score(): 성공 = 목표 오차, 실패 = 실패 종류별 1/2/4 + 오차. 수치 불안정 후보는 고르지 않는다 (백승렬 규칙)."""
    if any(r["warnings"]) or not np.isfinite(r["final_policy_frame"]).all():
        return float("inf")
    ev = r["events"]
    err = float(np.linalg.norm(np.asarray(r["final_policy_frame"][:2]) - r["goal_policy_frame"]))
    if r["success"]:
        return err
    if task == "alpha":
        if not ev["touched"] or "box_not_released" in r["failures"]:
            return 4.0 + min(2.0, err)
        return 1.0 + err
    if ev["release"] is None:
        return 4.0 + min(2.0, err)
    impacts = ev["impacts"]
    if len(impacts) >= 2 and impacts[0]["surface"] == "beige":      # 한 번 튄 뒤 두 번째 접촉 = 원본 basket mouth 통과
        second = float(np.linalg.norm(np.asarray(impacts[1]["p"][:2]) - r["goal_policy_frame"]))
        return 1.0 + second + .25 * min(.4, err)
    return 2.0 + .15 * min(4, abs(len(impacts) - 2)) + min(.7, err)


def seed_from_abc(env, obs, coef):
    """ABC 해석식이 정하는 행동을 CandidateTrajectory 파라미터로 옮긴다."""
    names, lo, hi, _, _ = space(env.task)
    abc = runtime.POLICIES[env.task](coef)
    abc.reset(env, obs)
    if env.task == "alpha":
        x = dict(speed=abc.info["v_plan"], stroke=abc.info["stroke"], acceleration=abc.A_ACC, heading=0.0,
                 height=max(0.5 * obs["block_size"][2], FINGER_BELOW + 0.006))
    else:
        x = dict(speed=abc.info["v_plan"], release_y=abc.Y_REL, release_height=abc.H_REL,
                 release_x_offset=0.0, open_delay=0.0)
    return np.clip([x[n] for n in names], lo, hi)


class KimSearchPolicy:
    """CEMPolicy 와 같은 자리에 끼우는 정책: reset 에서 탐색하고 고른 궤적을 실행한다."""

    def __init__(self, budget, seed, coef, init=None):
        self.budget, self.seed, self.coef, self.init = budget, seed, coef, init

    def reset(self, env, obs):
        t0 = time.monotonic()
        task = env.task
        names, lo, hi, _, spread = space(task)
        if self.init is None:
            init = seed_from_abc(env, obs, self.coef)
        else:                                                  # BANGKIM: 방성진 계획 행동에서 시작
            init = np.clip([self.init[n] for n in names], lo, hi)
        rng = np.random.default_rng(self.seed)

        def evaluate(x):
            cand = CandidateTrajectory(task, dict(zip(names, map(float, x))))
            cand.reset(env, obs)
            return rollout(clone_env(env), cand)

        best, best_score, best_result, records = init.copy(), float("inf"), None, []
        for i in range(self.budget):
            fine = i >= max(1, self.budget // 2)
            if i == 0:
                x = init.copy()
            else:
                center = best if fine else init
                x = np.clip(center + (FINE_SCALE if fine else 1.0) * spread * rng.uniform(-1, 1, len(names)), lo, hi)
            r = evaluate(x)
            s = kim_score(task, r)
            records.append(dict(candidate=i, score=s if np.isfinite(s) else None, success=r["success"],
                                parameters=dict(zip(names, map(float, x)))))
            if s < best_score:
                best, best_score, best_result = x.copy(), s, r
            if i >= EARLY_STOP["min_index"] and r["success"] and s <= EARLY_STOP["max_score"]:
                break
        self.selected = CandidateTrajectory(task, dict(zip(names, map(float, best))))
        self.selected.reset(env, obs)
        self.plan = self.selected.plan
        if task == "beta":
            self.release_t = self.selected.release_t
        self.records = records
        self.info = dict(optimizer="kim_random_search", parameters=self.selected.parameters,
                         predicted_success=bool(best_result and best_result["success"]),
                         predicted_score=best_score, evaluations=len(records), planning_wall_s=time.monotonic() - t0)

    def command(self, t):
        return self.selected.command(t)


def bang_action(case, trial_name):
    """방성진 방법(해석식 + Δ)이 같은 시행에서 고른 행동 (runs/baek_drop|baek_slide/test.json, 25 µs)."""
    if case == "beta":
        rows = json.loads((HERE / "runs" / "baek_drop" / "test.json").read_text(encoding="utf-8"))
        r = next(r for r in rows if r["trial"] == trial_name)
    else:
        rows = json.loads((HERE / "runs" / "baek_slide" / "test.json").read_text(encoding="utf-8"))
        r = next(r for r in rows if r["trial"] == trial_name and r["case"] == case)
    return r["params"]


def run_trial(case, method, trial_name, trial, out_dir, budget):
    """method: ABC (백승렬 해석식, 탐색 없음), KIM (김선태 탐색), BANGKIM (방성진 행동에서 시작하는 김선태 탐색)."""
    out = Path(out_dir) / f"{case}_{trial_name}_{method}"
    done = out / "summary.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    env = runtime.make_env(case, trial["goal_offset_m"])
    coef = copy.deepcopy(runtime.protocol()["coefficients"])
    if env.task == "alpha":
        coef["mu"] = float(env.model.pair_friction[env.model.pair("box_slope").id, 0])
    init = bang_action(case, trial_name) if method == "BANGKIM" else None
    policy = KimSearchPolicy(budget, seed=0, coef=coef, init=init) if method in ("KIM", "BANGKIM") else None
    factory = (lambda _: policy) if policy else runtime.POLICIES[env.task]
    r = episode(env.task, method, coef, trial["pose_seed"], out, env=env, policy_factory=factory)
    row = dict(case=case, method=method, trial=trial_name, group=trial["group"], success=bool(r["success"]),
               failures=r["failures"], center_error_m=float(np.linalg.norm(np.asarray(r["final_policy_frame"][:2])
                                                                           - r["goal_policy_frame"])),
               rollouts=len(policy.records) if policy else 0,
               planning_wall_s=policy.info["planning_wall_s"] if policy else 0.0,
               predicted_success=policy.info["predicted_success"] if policy else None,
               parameters=policy.info["parameters"] if policy else None)
    if policy:
        (out / "candidates.json").write_text(json.dumps(policy.records, indent=1), encoding="utf-8")
    done.write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(runtime.CASES))
    ap.add_argument("--methods", nargs="+", default=["ABC", "KIM"])
    ap.add_argument("--groups", nargs="+", default=["goal_only", "pose_only", "both"])
    ap.add_argument("--budget", type=int, default=48, help="롤아웃 예산 (백승렬 CEM 16x3 = 48 과 같게)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, default=HERE / "runs" / "baek")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    trials = {k: v for k, v in runtime.protocol()["trials"].items() if v["group"] in a.groups}
    # 비싼 KIM 을 먼저, 'both' 그룹부터 (중간에 끊어도 쓸 수 있게)
    order = {"both": 0, "goal_only": 1, "pose_only": 2}
    jobs = sorted(((c, m, k, t) for c in a.cases for m in a.methods for k, t in trials.items()),
                  key=lambda j: (j[1] not in ("KIM", "BANGKIM"), order[j[3]["group"]], j[2], j[0]))
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_trial, c, m, k, t, str(a.out), a.budget) for c, m, k, t in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            print(f"[{i}/{len(jobs)} {time.perf_counter() - t0:6.0f}s] {r['case']} {r['method']} {r['trial']}: "
                  f"{'성공' if r['success'] else '실패'} {r['center_error_m'] * 100:.1f} cm, 롤아웃 {r['rollouts']}", flush=True)
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
