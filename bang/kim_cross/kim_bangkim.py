"""Bang + Kim (김선태 환경): 김선태 원본 롤아웃 탐색 plan() 을 방성진 방법이 고른 행동에서 시작한다.

원본 evaluate_robot() 의 "ours" (보정 트윈 + 탐색) 와 같고, 시작 행동만 seed_action → 방성진 행동
(results/kim_env_ours.json, 같은 시행 block_01.. / ball_01..). 예산 24 (백승렬 환경 Bang + Kim 과 같게).
결과 → results/kim_bangkim.json
사용: python kim_bangkim.py --workers 10
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = Path(__file__).resolve().parent
KIM = HERE / "external" / "kim_dtwin"
sys.path.insert(0, str(KIM / "src"))

from dtwin.config import load_dataset                                 # noqa: E402
from dtwin.evaluation import plan, scenarios                          # noqa: E402
from dtwin.manipulation import Launch, Push, execute                  # noqa: E402
from dtwin.panda import Panda, robot_xml                              # noqa: E402
from dtwin.physics import load_physics                                # noqa: E402

BUDGET = 24


def job(args):
    trial, action = args
    ds = load_dataset(KIM / "configs" / "sample.yaml")
    phys = load_physics(ds, KIM / "runs" / "sample" / "demo")
    robot = Panda(robot_xml(ds, trial.task, trial.goal_xy, phys), trial.task)
    t0 = time.perf_counter()
    best, records = plan(ds, robot, trial, action, BUDGET)
    res = execute(ds, robot, trial, best)
    return dict(task=trial.task, trial=trial.trial_id, success=bool(res.success), reason=res.reason,
                err=res.final_error_m, rollouts=len(records), plan_s=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    ds = load_dataset(KIM / "configs" / "sample.yaml")
    trials = scenarios(ds, ds.settings["seed"], ds.settings["robot"]["trials_per_task"])
    mine = {r["trial"]: r for r in json.loads((HERE.parent / "results" / "kim_env_ours.json")
                                               .read_text(encoding="utf-8"))["trials"]}
    jobs = [(t, (Push if t.task == "block" else Launch)(**mine[t.trial_id]["action"])) for t in trials]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, jobs))
    for r in rows:
        print(r["task"], r["trial"], "성공" if r["success"] else "실패", r["reason"], r["rollouts"], flush=True)
    for t in ("block", "ball"):
        s = [r for r in rows if r["task"] == t]
        print(t, sum(r["success"] for r in s), "/", len(s))
    (HERE.parent / "results" / "kim_bangkim.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False),
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
