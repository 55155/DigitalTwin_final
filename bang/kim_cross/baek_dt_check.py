"""timestep 변경 검증: 같은 초기 상태·같은 로봇 명령으로 원본(25 µs) 과 BAEK_DT 를 비교.
  python baek_dt_check.py run            (BAEK_DT 없이 한 번, $env:BAEK_DT="0.0005" 로 한 번)
  python baek_dt_check.py compare 500    → 두 결과 비교 표
(1) 원기둥만 떨구기: 6 설정 × N 번 (runs/baek_drop/calib.json 의 놓는 상태 모델)
(2) 상자만 미끄러뜨리기: 경사 0°·10° × 3 속도 × N 번
(3) 로봇 실행: 보정 때와 같은 명령·시작 자세 (원기둥 던지기 R 번, 상자 밀기 경사별 R 번) — 실행 시간 포함
"""
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import baek_drop as bd
import baek_slide as bs
import baek_dt

HERE = Path(__file__).resolve().parent
N, R = 40, 6


def robot_drop(row):
    with tempfile.TemporaryDirectory() as d:
        r = bd.robot_throw(row["params"], row["goal_offset"], row["pose_seed"], row["tag"], d)
    return dict(tag=row["tag"], success=r["success"], impacts=r["impacts"][:2], release=r["release"], wall_s=r["wall_s"])


def robot_slide(row):
    with tempfile.TemporaryDirectory() as d:
        r = bs.robot_push(row["case"], row["params"], row["goal_offset"], row["pose_seed"], row["tag"], d)
    return dict(tag=row["tag"], success=r["success"], final=r["final"], wall_s=r["wall_s"])


def run(workers=12):
    cd = json.loads((HERE / "runs/baek_drop/calib.json").read_text(encoding="utf-8"))
    cs = json.loads((HERE / "runs/baek_slide/calib.json").read_text(encoding="utf-8"))
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        f_cyl = [ex.submit(bd.library_job, int(k), cd["models"][k], N, 100 + int(k)) for k in cd["models"]]
        f_box = [ex.submit(bs.library_job, c, cs["models"][c], N // 3 + 1, 7) for c in ("alpha_0", "alpha_10")]
        rows_d = [cd["rows"][i] for i in range(0, len(cd["rows"]), len(cd["rows"]) // R)][:R]
        rows_s = [r for c in ("alpha_0", "alpha_10") for r in [x for x in cs["rows"] if x["case"] == c][:R]]
        f_rd = [ex.submit(robot_drop, r) for r in rows_d]
        f_rs = [ex.submit(robot_slide, r) for r in rows_s]
        out = dict(dt=baek_dt.DT or baek_dt.SRC_DT, cyl=[f.result() for f in f_cyl], box=[f.result() for f in f_box],
                   robot_drop=[f.result() for f in f_rd], robot_slide=[f.result() for f in f_rs])
    out["wall_s"] = time.time() - t0
    p = HERE / "runs" / f"baek_dt_check{baek_dt.SUFFIX or '_25us'}.json"
    p.write_text(json.dumps(out, default=float), encoding="utf-8")
    print(p, f"{out['wall_s']:.0f}s")


def compare(tag):
    a = json.loads((HERE / "runs/baek_dt_check_25us.json").read_text(encoding="utf-8"))
    b = json.loads((HERE / f"runs/baek_dt_check_{tag}us.json").read_text(encoding="utf-8"))
    print(f"\n(1) 원기둥만 떨구기 ({N}번씩, 같은 초기 상태)  첫 충돌 xy 차이 / 두 번째 접촉 Δ 평균·σ [cm] / 부위")
    for la, lb in zip(a["cyl"], b["cyl"]):
        d1 = [100 * np.linalg.norm(np.subtract(x["impacts"][0]["p"][:2], y["impacts"][0]["p"][:2]))
              for x, y in zip(la["drops"], lb["drops"]) if x["impacts"] and y["impacts"]]
        Da, Db = bd.bounce_samples(la)[0], bd.bounce_samples(lb)[0]
        fa, fb = Da[~np.isnan(Da[:, 0])], Db[~np.isnan(Db[:, 0])]
        pa = [x["impacts"][0]["part"] for x in la["drops"] if x["impacts"]]
        pb = [x["impacts"][0]["part"] for x in lb["drops"] if x["impacts"]]
        print(f"  설정 {la['k']} {la['setting']}: 첫 충돌 차이 {np.median(d1):.2f} cm (중앙) | "
              f"Δ 25µs {np.round(100 * fa.mean(0), 1)} ± {np.round(100 * fa.std(0), 1)}  vs  "
              f"{tag}µs {np.round(100 * fb.mean(0), 1)} ± {np.round(100 * fb.std(0), 1)} | "
              f"부위 {dict((p, pa.count(p)) for p in set(pa))} vs {dict((p, pb.count(p)) for p in set(pb))} | "
              f"시간 {la['wall_s']:.0f}s vs {lb['wall_s']:.0f}s")
    print("\n(2) 상자만 미끄러뜨리기  멈춘 점 편차 Δ (진행·옆) 평균 ± σ [cm]")
    for la, lb in zip(a["box"], b["box"]):
        for sp in sorted({s["speed"] for s in la["samples"]}):
            xa = np.array([[s["d_par"], s["d_perp"]] for s in la["samples"] if s["speed"] == sp])
            xb = np.array([[s["d_par"], s["d_perp"]] for s in lb["samples"] if s["speed"] == sp])
            print(f"  {la['case']} v {sp}: 25µs {np.round(100 * xa.mean(0), 2)} ± {np.round(100 * xa.std(0), 2)}  vs  "
                  f"{tag}µs {np.round(100 * xb.mean(0), 2)} ± {np.round(100 * xb.std(0), 2)}")
        print(f"  {la['case']} 시간 {la['wall_s']:.0f}s vs {lb['wall_s']:.0f}s")
    print("\n(3) 로봇 실행 (같은 명령·시작 자세)")
    for x, y in zip(a["robot_drop"], b["robot_drop"]):
        ia = x["impacts"][0]["p"][:2] if x["impacts"] else [np.nan] * 2
        ib = y["impacts"][0]["p"][:2] if y["impacts"] else [np.nan] * 2
        print(f"  원기둥 {x['tag']}: 성공 {x['success']} vs {y['success']}, 첫 충돌 차이 "
              f"{100 * np.linalg.norm(np.subtract(ia, ib)):.2f} cm, 시간 {x['wall_s']:.1f}s vs {y['wall_s']:.1f}s")
    for x, y in zip(a["robot_slide"], b["robot_slide"]):
        print(f"  상자 {x['tag']}: 성공 {x['success']} vs {y['success']}, 멈춘 점 차이 "
              f"{100 * np.linalg.norm(np.subtract(x['final'][:2], y['final'][:2])):.2f} cm, "
              f"시간 {x['wall_s']:.1f}s vs {y['wall_s']:.1f}s")
    print(f"\n전체 {a['wall_s']:.0f}s vs {b['wall_s']:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    else:
        compare(sys.argv[2])
