"""김선태 방법 ablation: 우리 트윈(방성진 PLA, 석찬희) × 작업(α, β) = 4개 환경에서 4개 방법의 SR.

예) python evaluate_kim.py --twins bang_pla seok --tasks alpha beta --seeds 10 --budget 80 --workers 12
빠른 확인: python evaluate_kim.py --seeds 1 --budget 4
seed 0..N-1 은 evaluate.py 와 같은 목표·시작 자세를 만든다. 평가는 항상 보정 트윈에서 한다.
결과: runs/kim_<시각>/ summary.csv, trials.csv, candidates.csv, summary.json (+ --video 면 seed 0 영상)
"""
import argparse
import csv
import datetime
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from kim_search import METHODS, Sim, coefs_for, default_twin, plan, score
from twin import load_twin

HERE = Path(__file__).resolve().parent
_CACHE = {}


def _sim(task, twin, render=None):
    key = (task, twin["name"], render)
    if key not in _CACHE:
        _CACHE[key] = Sim.make(task, twin, render)
    return _CACHE[key]


def job(twin_name, task, seed, budget, video_dir):
    """한 (트윈, 작업, seed) 에서 4개 방법. 워커 프로세스에서 돈다."""
    twin = load_twin(twin_name)
    coefs, _ = coefs_for(twin)
    physics = {True: twin, False: default_twin(twin)}
    evaluation = _sim(task, twin)
    rows, cands = [], []
    for method, (calibrated, search) in METHODS.items():
        coef = coefs["calibrated" if calibrated else "default"]
        t0 = time.perf_counter()
        if search:
            act, records = plan(_sim(task, physics[calibrated]), coef, seed, budget)
        else:
            from kim_search import seed_action
            act, records = seed_action(evaluation, coef, seed), []
        t_plan = time.perf_counter() - t0
        record = video_dir is not None and seed == 0
        sim = _sim(task, twin, render="overview") if record else evaluation
        r = sim.run(coef, act, seed, record=record)
        if record and sim.env.frames:
            from evaluate import save_strip, save_video
            stem = Path(video_dir) / f"{twin_name}_{task}_{method}_seed0"
            save_video(sim.env.frames, f"{stem}.mp4")
            save_strip(sim.env.frames, f"{stem}.png")
        err = r["err"] if task == "alpha" else float(np.linalg.norm(np.array(r["final"][:2]) - r["goal"]))
        rows.append(dict(twin=twin_name, task=task, seed=seed, method=method,
                         planner_physics="calibrated" if calibrated else "default",
                         search=search, success=r["success"], final_err_m=err, score=score(task, r),
                         rollouts=len(records), plan_time_s=t_plan, act=json.dumps(act),
                         detail=json.dumps({k: r.get(k) for k in ("err_along", "in_basket", "bounces_before_basket",
                                                                    "second_impact_err", "horizontal_release")})))
        cands += [dict(twin=twin_name, task=task, seed=seed, method=method, candidate=c["candidate"],
                       score=c["score"], success=c["success"], act=json.dumps(c["act"])) for c in records]
    return rows, cands


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    out = []
    for twin in dict.fromkeys(r["twin"] for r in rows):
        for task in dict.fromkeys(r["task"] for r in rows):
            for method in METHODS:
                sub = [r for r in rows if (r["twin"], r["task"], r["method"]) == (twin, task, method)]
                if not sub:
                    continue
                e = np.array([r["final_err_m"] for r in sub]) * 100
                out.append(dict(twin=twin, task=task, method=method, n=len(sub),
                                SR=float(np.mean([r["success"] for r in sub])),
                                err_cm_mean=float(e.mean()), err_cm_std=float(e.std()),
                                rollouts_mean=float(np.mean([r["rollouts"] for r in sub])),
                                plan_time_s_mean=float(np.mean([r["plan_time_s"] for r in sub]))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twins", nargs="+", default=["bang_pla", "seok"])
    ap.add_argument("--tasks", nargs="+", default=["alpha", "beta"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=80, help="롤아웃 최대 횟수 (원본 max_rollouts 80)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--video", action="store_true", help="seed 0 을 방법별로 영상 저장")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out) if args.out else HERE / "runs" / f"kim_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    probes = {}
    for name in args.twins:
        _, meas = coefs_for(load_twin(name))
        probes[name] = meas
        print(f"{name}: probe " + ", ".join(f"{k}={v:.3f}" for k, v in meas.items()), flush=True)

    jobs = [(n, t, s) for n in args.twins for t in args.tasks for s in range(args.seeds)]
    rows, cands = [], []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(job, n, t, s, args.budget, str(out) if args.video else None) for n, t, s in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r, c = f.result()
            rows += r
            cands += c
            ok = " ".join(f"{x['method']}={'O' if x['success'] else 'x'}" for x in r)
            print(f"[{i}/{len(jobs)} {time.perf_counter() - t0:5.0f}s] {r[0]['twin']} {r[0]['task']} seed {r[0]['seed']}: {ok}",
                  flush=True)
    key = lambda r: (r["twin"], r["task"], r["seed"], list(METHODS).index(r["method"]))
    rows.sort(key=key)
    cands.sort(key=lambda c: (*key(c), c["candidate"]))
    summary = summarize(rows)
    write_csv(out / "trials.csv", rows)
    if cands:
        write_csv(out / "candidates.csv", cands)
    write_csv(out / "summary.csv", summary)
    (out / "summary.json").write_text(json.dumps(dict(args=vars(args), probe=probes, summary=summary),
                                                 indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n트윈      작업   방법        SR     최종 오차 cm     롤아웃")
    for s in summary:
        print(f"{s['twin']:9s} {s['task']:5s}  {s['method']:10s} {s['SR']:4.0%}  {s['err_cm_mean']:5.1f} ± {s['err_cm_std']:4.1f}   "
              f"{s['rollouts_mean']:5.1f}")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
