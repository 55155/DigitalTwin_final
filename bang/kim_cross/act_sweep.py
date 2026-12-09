"""김선태 waypoint ACT 를 데모 수를 줄여 다시 학습·평가 (원본 act-v2 결과는 건드리지 않음).

  python act_sweep.py prep              # runs/policy/act-n{N}/ 에 앞 N개 데모만 쓰는 manifest
  $env:DTWIN_ACT_RUN=<act-nN>; python act_sweep.py train   # waypoints.learn (원본 코드 그대로)
  $env:DTWIN_ACT_RUN=<act-nN>; python act_sweep.py eval    # test-cases.json 10+10 → <run>/eval.json
데모 파일은 act-v2 의 것을 절대 경로로 가리킨다 (복사 안 함). 검증 데모는 8개.
"""
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

KIM = Path(__file__).resolve().parent / "external" / "kim_act"
SRC = KIM / "runs" / "policy" / "act-v2"
NS = (10, 25, 50)
N_VAL = 8


def prep():
    for n in NS:
        run = SRC.parent / f"act-n{n}"
        for split, k in (("train", n), ("validation", N_VAL)):
            for task in ("block", "ball"):
                rows = json.loads((SRC / split / task / "manifest.json").read_text())[:k]
                for r in rows:
                    r["file"] = str((SRC / r["file"]).resolve())
                d = run / split / task
                d.mkdir(parents=True, exist_ok=True)
                (d / "manifest.json").write_text(json.dumps(rows, indent=1))
        print(run)


def evaluate():
    sys.path[:0] = [str(KIM / "tools" / "act"), str(KIM / "src")]
    os.chdir(KIM)
    import numpy as np
    from camera import CameraBank
    from collect_achieved import demonstration_action
    from dtwin.manipulation import Scenario, push_waypoints
    from panda_task import RUN, make_robot, setup
    from waypoints import WaypointActor, follow_waypoints, stabilize_push
    dataset, physics = setup()
    camera = CameraBank()
    rows = []
    for task in ("block", "ball"):
        actor = WaypointActor(RUN / "models" / "waypoints" / task)
        for r in json.loads((KIM / "test-cases.json").read_text()):
            if r["task"] != task:
                continue
            case = Scenario(**r)
            robot = make_robot(dataset, physics, case)
            start = robot.start(case.start_pose, gripper_open=task == "ball")
            points = actor.predict(case, camera.frame(task, robot, start))
            action = demonstration_action(dataset, physics, case)
            if task == "block":
                action, points = stabilize_push(dataset, physics, case, points, action)
            res, _ = follow_waypoints(dataset, physics, case, robot, points, continue_ik=task == "block", action=action)
            rows.append(dict(task=task, trial_id=case.trial_id, success=bool(res.success), reason=res.reason,
                             final_error_m=res.final_error_m, points=np.asarray(points).tolist()))
            print(task, case.trial_id, res.success, res.reason, flush=True)
    (RUN / "eval.json").write_text(json.dumps(rows, indent=1))
    for task in ("block", "ball"):
        s = [r for r in rows if r["task"] == task]
        print(RUN.name, task, sum(r["success"] for r in s), "/", len(s))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep()
    elif cmd == "train":
        sys.path[:0] = [str(KIM / "tools" / "act"), str(KIM / "src")]
        os.chdir(KIM)
        import waypoints
        for t in ("block", "ball"):
            waypoints.learn(t)
    elif cmd == "eval":
        evaluate()
