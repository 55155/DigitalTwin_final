"""Bang + Kim (방성진·석찬희 트윈): 김선태 롤아웃 탐색(kim_search.plan)을 방성진 방법이 고른 행동에서 시작한다.

evaluate_kim.py 의 "ours" (보정 트윈 + 탐색) 와 같고, 시작 행동만 해석식 → 방성진 행동
(results/ours_prob_task2.json, 같은 seed 0–9). 예산 24 (백승렬·김선태 환경 Bang + Kim 과 같게).
결과 → ../results/bangkim_task2.json
사용: python bangkim_search.py --workers 10
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = Path(__file__).resolve().parent
BUDGET = 24


def job(args):
    twin_name, task, seed, start = args
    from kim_search import Sim, coefs_for, plan
    from twin import load_twin
    twin = load_twin(twin_name)
    coef = coefs_for(twin)[0]["calibrated"]
    sim = Sim.make(task, twin)
    act, records = plan(sim, coef, seed, BUDGET, start=start)
    r = sim.run(coef, act, seed)
    return dict(twin=twin_name, task=task, seed=seed, success=bool(r["success"]), rollouts=len(records), act=act)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    mine = json.loads((HERE.parent / "results" / "ours_prob_task2.json").read_text(encoding="utf-8"))["trials"]
    jobs = [(t["twin"], t["task"], t["seed"], t["act"]) for t in mine]
    jobs.sort(key=lambda j: j[1] != "beta")                   # 오래 걸리는 β 먼저
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, jobs))
    for tw in ("bang_pla", "seok"):
        for task in ("alpha", "beta"):
            s = [r for r in rows if r["twin"] == tw and r["task"] == task]
            print(tw, task, sum(r["success"] for r in s), "/", len(s), flush=True)
    (HERE.parent / "results" / "bangkim_task2.json").write_text(json.dumps(rows, indent=1, default=float),
                                                               encoding="utf-8")


if __name__ == "__main__":
    main()
