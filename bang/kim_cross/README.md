# 김선태 방법을 네 팀원 환경에 적용 (2026-12-08)

## 왜 이렇게 하나
팀 미팅 결정. 해석적 방법(방성진·석찬희)은 구를 전제로 하고, 휴리스틱 방법(백승렬·김선태)은 원기둥 등 다른 물체에서 만들어져 하나의 ablation 으로 합치기 어려웠다. 그래서 **방법 하나(김선태의 롤아웃 탐색)를 네 사람의 환경에 각각 그대로 적용**하고, 환경마다 원래 쓰던 해석식과 비교한다. 환경이 다르므로 환경끼리 SR 을 직접 비교하지 않고, 같은 환경 안에서 "해석식 → 김선태 탐색"의 변화를 본다.

## 네 환경
| 환경 | 코드 | 물체 (α / β) | 물성 출처 | timestep |
|---|---|---|---|---|
| 방성진 | `task2/` + `twins/bang_pla.json` | PLA 블록 50×50×30 mm 89.6 g / PLA 공 지름 50 mm 78.2 g | Task 1 보정 (`task1_pla/results.json`) | 0.5 ms |
| 석찬희 | 같은 코드 (`Digital_Twin_Final_SCH/task2` 의 scene·env·control 과 파일이 같음) + `twins/seok.json` | 지우개 43×18×12 mm 13 g / 탁구공 2.7 g | Task 1 보정 (μ 0.2241, solref −20000 −8.27) | 0.5 ms |
| 김선태 | `external/kim_dtwin` (원본 `digital-twin-suntaekim` 복사) | 블록 50×50×30 mm 50 g / 공 지름 40 mm 30 g (`configs/sample.yaml`) | 원본 합성 샘플 영상 → 원본 보정 파이프라인 | 1 ms |
| 백승렬 | `external/baek_abc_cem` (원본 `DigitalTwin_ABC_CEM` 복사) | 경사 0°·10° 위 빨간 상자 / 원기둥, 2 cm 바구니 | 원본 보정 접촉값 | 25 µs |

원본 폴더(다운로드, 카카오톡 받은 파일)는 건드리지 않았다. 백승렬 프로젝트는 한글 경로에서 MuJoCo 가 메시를 못 읽어 `external/` 로 복사했다 (`external/` 은 git 제외).

## 김선태 방법 (원본 `src/dtwin/evaluation.py`)
1. 환경의 해석식이 정하는 행동을 초기값으로 둔다.
2. 보정 트윈에서 롤아웃을 반복한다. 앞 절반은 초기값 주변을 넓게, 뒤 절반은 지금까지 최고 행동 주변을 0.38 배 폭으로 무작위로 뽑는다.
3. 점수(성공 = 목표 오차, 실패 = 실패 종류별 벌점 1·2·4 + 오차)가 가장 낮은 행동을 고른다. 12번째 이후 성공·1.2 cm 이하이면 멈춘다.
4. 고른 행동을 한 번 실행해 판정한다.

환경마다 옮긴 방법:
| 환경 | 초기값 (원본 seed_action 자리) | 행동 파라미터 | 롤아웃 예산 |
|---|---|---|---|
| 방성진·석찬희 | 우리 해석식 플래너 (μ, e, kt 는 트윈 probe) | α (v, stroke, dir), β (H, v, y_rel, open_dt, dir) | 80 (원본) |
| 김선태 | 원본 그대로 | 원본 그대로 | 80 (원본) |
| 백승렬 | 백승렬 ABC 해석식의 값 | 백승렬 CEM 파라미터 (α 5개, β 5개) | 48 (= 백승렬 CEM 16×3, 25 µs 장면이라 롤아웃 1회 30~50 s) |

탐색 폭은 원본 숫자를 쓰고, 원본에 없는 파라미터만 범위의 1/3 (원본 폭이 범위의 약 1/3)으로 정했다. 자세한 대응은 `task2/kim_search.py`, `baek_kim.py` 머리말.

## 실행
```powershell
# 방성진·석찬희 (task2 폴더)
python make_twins.py
python evaluate_kim.py --seeds 10 --budget 80 --video --out runs/kim_full
# 김선태 (external/kim_dtwin, PYTHONPATH=src) — 원본 README 순서
python -m dtwin sample generate --config configs/sample.yaml
python -m dtwin scene build --config configs/sample.yaml --run-id demo
python -m dtwin track --config configs/sample.yaml --run-id demo
python -m dtwin calibrate --config configs/sample.yaml --run-id demo
python -m dtwin evaluate ablation --config configs/sample.yaml --run-id demo
# 백승렬 (이 폴더): 원본 protocol.json 15회 × 3 장면, ABC vs 김선태 탐색
python baek_kim.py --workers 8
# 네 환경 한 표
python summarize.py
```

## 결과
`runs/cross_summary.md` (summarize.py 출력).
