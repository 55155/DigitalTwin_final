"""방성진 방법 컴포넌트 어블레이션 (백승렬 환경 β 원기둥, 원본 25 µs, protocol 15회).

Full = baek_drop.py test 와 같은 계획. 한 번에 한 컴포넌트만 뺀다 (나머지는 그대로):
  no_release : ① 이탈 상태 모델 제거 — 로봇 보정 던지기로 잰 놓는 상태(위치 오차·자세·속도·각속도 + 흩어짐) 대신
               명령값 그대로: 목표 놓는 점, 직립 자세, 속도 (0, speed, 0), 각속도 0, 잡음은 하한만.
               Δ 라이브러리·검증도 이 상태로 다시 만든다 (같은 100번, 같은 seed).
  mean_delta : ② 확률 분포 대신 평균 잔차 — 해석식 첫 충돌 + Δ 평균 한 점이 목표에 가장 가까운 후보 순.
               (③ 검증은 그대로: 상위 10개를 바구니 장면에서 다시 떨궈 고른다.)
  no_verify  : ③ 바구니 포함 검증 제거 — ② 의 P(바구니) 최고 후보를 바로 실행.
로봇 실행은 모두 같은 trial·pose_seed 로 1번. 결과 → runs/baek_drop_ablation/summary.json
사용: python baek_drop_ablation.py --workers 10 [--variants full no_release mean_delta no_verify]
"""
import os
os.environ["BAEK_DT"] = "0"                      # 덱의 12/15 와 같은 원본 25 µs

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import baek_drop as B

HERE = Path(__file__).resolve().parent
SRC = HERE / "runs" / "baek_drop"
OUT = HERE / "runs" / "baek_drop_ablation"
HALF = np.array([0.065, 0.075]) - B.MARGIN


def naive_model(k):
    """명령값 놓는 상태: 위치 오차 0, 직립, 속도 (0, speed, 0), 각속도 0. 흩어짐은 하한만."""
    mean = np.r_[0, 0, 0, 1, 0, 0, 0, 0, B.SETTINGS[k]["speed"], 0, 0, 0, 0]
    beta = np.vstack([mean, np.zeros((2, 13))])
    f = B.SIGMA_FLOOR
    return dict(n=0, mean=mean.tolist(), beta=beta.tolist(), sigma_p=f["p"], sigma_ang=float(f["ang"]),
                sigma_v=f["v"], sigma_w=f["w"], raw=[])


def plan(libs, goal, models, goal_offset, mode, top=10, n_mc=40):
    cands = []
    for lib in libs:
        D, _ = B.bounce_samples(lib)
        Dm = np.nanmean(D, 0)
        rm = models[lib["k"]]
        H = B.SETTINGS[lib["k"]]["release_height"]
        for xo in np.linspace(*B.BOUNDS["release_x_offset"], 17):
            for y in np.linspace(*B.BOUNDS["release_y"], 29):
                tgt = np.array([goal[0] + xo, y, H])
                f = B.first_xy(B.predict_state(rm, tgt), tgt)
                p = float(np.mean(np.all(np.abs(f + D - goal) <= HALF, axis=1)))
                e = float(np.linalg.norm(f + Dm - goal))
                score = (-e if mode == "mean_delta" else p) - 1e-3 * (abs(xo) / .08)
                cands.append(dict(score=score, P=p, err_mean=e, k=lib["k"], x_off=float(xo), y=float(y)))
    cands.sort(key=lambda c: -c["score"])
    best = cands[0]
    if mode != "no_verify":
        for c in cands[:top]:
            s = B.SETTINGS[c["k"]]
            prm = dict(speed=s["speed"], release_y=c["y"], release_height=s["release_height"],
                       release_x_offset=c["x_off"], open_delay=0.0)
            c["P_mc"] = B.verify_job(prm, goal, goal_offset, models[c["k"]], n_mc, 11)
        best = max(cands[:top], key=lambda c: (c["P_mc"], c["score"] if mode == "mean_delta" else c["P"]))   # full: baek_drop 과 같은 순서
    s = B.SETTINGS[best["k"]]
    return best, dict(speed=s["speed"], release_y=best["y"], release_height=s["release_height"],
                      release_x_offset=best["x_off"], open_delay=0.0)


def test_job(variant, name, trial, libs, models):
    env = B.runtime.make_env("beta", trial["goal_offset_m"])
    goal = np.asarray(env.meta["regions"]["beta_target"]["center_m"][:2]) - B.ORIGIN[:2]
    t0 = time.perf_counter()
    mode = {"no_release": "full"}.get(variant, variant)
    best, params = plan(libs, goal, models, trial["goal_offset_m"], mode)
    r = B.robot_throw(params, trial["goal_offset_m"], trial["pose_seed"], name, str(OUT / variant))
    return dict(variant=variant, trial=name, success=r["success"], failures=r["failures"], setting=best["k"],
                P_library=best["P"], P_mc=best.get("P_mc"), params=params, plan_s=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--variants", nargs="+", default=["full", "no_release", "mean_delta", "no_verify"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cal = json.loads((SRC / "calib.json").read_text(encoding="utf-8"))
    models = {int(k): v for k, v in cal["models"].items()}
    libs = json.loads((SRC / "library.json").read_text(encoding="utf-8"))
    trials = B.runtime.protocol()["trials"]
    summ_path = OUT / "summary.json"
    summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    with ProcessPoolExecutor(a.workers) as pool:
        for v in a.variants:
            t0 = time.perf_counter()
            m, l = models, libs
            if v == "no_release":
                m = {k: naive_model(k) for k in models}
                l = list(pool.map(B.library_job, list(m), [m[k] for k in m], [100] * len(m), [100 + k for k in m]))
            rows = list(pool.map(test_job, [v] * len(trials), list(trials), list(trials.values()),
                                 [l] * len(trials), [m] * len(trials)))
            k = sum(r["success"] for r in rows)
            print(f"{v}: {k}/{len(rows)}  ({time.perf_counter() - t0:.0f}s)", flush=True)
            for r in rows:
                print(f"  {r['trial']}: {'성공' if r['success'] else '실패'} 설정 {r['setting']} "
                      f"P_lib {r['P_library']:.2f} P_mc {r['P_mc']} {r['failures']}", flush=True)
            summ[v] = dict(success=k, n=len(rows), rows=rows)
            summ_path.write_text(json.dumps(summ, indent=1, default=float, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
