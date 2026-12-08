"""네 팀원 환경에서 김선태 방법(롤아웃 탐색) vs 각 환경의 기본 방법 → 한 표.

입력 (각 실행이 끝난 뒤):
  방성진·석찬희  ../task2/runs/kim_full/summary.csv           (task2/evaluate_kim.py)
  김선태        external/kim_dtwin/runs/sample/demo/ablation_summary.csv   (원본 `dtwin evaluate ablation`)
  백승렬        runs/baek/*/summary.json                       (baek_kim.py)
                external/baek_abc_cem/experiments/results.json (백승렬이 남긴 CEM 기록, 참고)
출력: runs/cross_summary.csv, runs/cross_summary.md
사용: python summarize.py
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OURS = HERE.parent / "task2" / "runs" / "kim_full" / "summary.csv"
KIM = HERE / "external" / "kim_dtwin" / "runs" / "sample" / "demo" / "ablation_summary.csv"
BAEK = HERE / "runs" / "baek"
BAEK_RECORD = HERE / "external" / "baek_abc_cem" / "experiments" / "results.json"

ENV_NAME = {"bang_pla": "방성진 (PLA 블록·공)", "seok": "석찬희 (지우개·탁구공)",
            "kim": "김선태 (블록·공, 합성 샘플)", "baek": "백승렬 (경사 상자·원기둥)"}
TASK = {"alpha": "α", "block": "α", "alpha_0": "α 0°", "alpha_10": "α 10°", "ball": "β", "beta": "β"}
# 방법 이름을 한 축으로: 보정 물리 + 해석식(탐색 없음) / 보정 물리 + 김선태 탐색
ROLE = {"variant_a": "해석식", "ABC": "해석식", "ours": "김선태 탐색", "KIM": "김선태 탐색",
        "baseline": "보정 없음·해석식", "variant_b": "보정 없음·탐색", "CEM": "CEM (백승렬 기록)"}


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def rows():
    out = []
    if OURS.exists():
        for r in read_csv(OURS):
            out.append(dict(env=r["twin"], task=r["task"], method=r["method"], n=int(r["n"]),
                            success=round(float(r["SR"]) * int(r["n"])), err_cm=float(r["err_cm_mean"]),
                            rollouts=float(r["rollouts_mean"])))
    if KIM.exists():
        for r in read_csv(KIM):
            out.append(dict(env="kim", task=r["task"], method=r["method"], n=int(r["total_n"]),
                            success=int(r["success_n"]), err_cm=float(r["mean_final_error_m"]) * 100,
                            rollouts=float(r["mean_rollouts"] or 0)))
    trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(BAEK.glob("*/summary.json"))]
    for case in ("alpha_0", "alpha_10", "beta"):
        for method in ("ABC", "KIM"):
            sub = [t for t in trials if t["case"] == case and t["method"] == method]
            if sub:
                out.append(dict(env="baek", task=case, method=method, n=len(sub),
                                success=sum(t["success"] for t in sub),
                                err_cm=100 * sum(t["center_error_m"] for t in sub) / len(sub),
                                rollouts=sum(t["rollouts"] for t in sub) / len(sub)))
        if BAEK_RECORD.exists():
            done = {t["trial"] for t in trials if t["case"] == case and t["method"] == "KIM"}
            rec = [r for r in json.loads(BAEK_RECORD.read_text()) if r["condition"] == case and r["method"] == "CEM"
                   and r.get("trial") in done]
            if rec:
                out.append(dict(env="baek", task=case, method="CEM", n=len(rec), success=sum(r["success"] for r in rec),
                                err_cm=None, rollouts=48.0))
    return out


def main():
    data = rows()
    (HERE / "runs").mkdir(exist_ok=True)
    with (HERE / "runs" / "cross_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    lines = ["| 환경 | 작업 | 방법 | 성공 | SR | 최종 오차 cm | 롤아웃 |", "|---|---|---|---:|---:|---:|---:|"]
    for r in data:
        err = f"{r['err_cm']:.1f}" if r["err_cm"] is not None else "—"
        lines.append(f"| {ENV_NAME[r['env']]} | {TASK[r['task']]} | {ROLE.get(r['method'], r['method'])} | "
                     f"{r['success']}/{r['n']} | {r['success'] / r['n']:.0%} | {err} | {r['rollouts']:.0f} |")
    text = "\n".join(lines)
    (HERE / "runs" / "cross_summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
