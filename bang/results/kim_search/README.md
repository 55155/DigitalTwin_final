# 김선태 탐색 결과 보관 (2026-12-08)

원본 실행 폴더(`task2/runs/`, `kim_cross/runs/`, `kim_cross/external/`)는 .gitignore 대상이라, 표와 시행별 기록만 여기에 복사해 둔다. 영상·궤적(npz)은 원본 폴더에만 있다.

| 폴더 | 환경 | 원본 | 내용 |
|---|---|---|---|
| `kim_own/` | 김선태 (블록·공, 합성 샘플) | `kim_cross/external/kim_dtwin/runs/sample/demo/` | 원본 파이프라인 ablation (baseline / variant_a / variant_b / ours) |
| `bang_seok/` | 방성진 (PLA 블록·공), 석찬희 (지우개·탁구공) | `task2/runs/kim_full/` (`task2/evaluate_kim.py`) | 4방법 × 2트윈 × α·β, 각 10회. `candidates.csv` = 탐색 후보 전체 |
| `baek/` | 백승렬 (경사 상자 0°/10°, 원기둥) | `kim_cross/runs/baek/*/summary.json` (`kim_cross/baek_kim.py`) | ABC(해석식) vs KIM(김선태 탐색, 예산 48), protocol 15회 |
| `cross_summary.{csv,md}` | 4개 환경 통합 표 | `kim_cross/summarize.py` | |

백승렬 환경 요약 (`baek/summary.csv`):

| case | ABC | 김선태 탐색 | 탐색 롤아웃/시행 | 계획 시간/시행 |
|---|---|---|---|---|
| α 0° | 8/15 | 13/15 (1.5 cm) | 40.9 | 약 18 분 |
| α 10° | 0/15 | 10/15 (2.0 cm) | 39.0 | 약 18 분 |
| β 원기둥 | 0/15 | 0/15 (10.9 cm) | 48.0 | 약 27 분 |

백승렬 본인 기록 (CEM 16×3): 9/15, 8/15, 8/15.
