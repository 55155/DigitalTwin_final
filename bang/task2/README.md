# Task 2 베이스라인 환경 (MuJoCo + Menagerie Panda)

2026-12-02. 트윈 값은 `twins/placeholder.json` 가상 값이다. Task 1 보정 후 팀원별 파일로 바꾼다.

## 실행
```powershell
# Menagerie Panda 받기 (한 번만, third_party/ 는 git 에서 제외)
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda

# SR 측정 (seed 0~9, 앞 1개 seed 영상)
python evaluate.py --twin placeholder --seeds 10 --video 1
```
- 확인 환경: MuJoCo 3.8.1 (`anaconda3/envs/isaacsim`), Menagerie `79a68d4` (김선태 방법 적용은 `526cc49`).
- 결과는 `runs/<트윈>_<시각>/` 에 `summary.json`, mp4, 프레임 묶음 png.

## 파일
| 파일 | 내용 |
|---|---|
| `twin.py`, `twins/*.json` | 트윈 물성 (블록·공·바닥·바구니, timestep). 팀원마다 json 하나 |
| `scene.py` | Panda + 바닥 + 블록 + 공 받침대 + 바구니·목표 표시(mocap) + 카메라 |
| `env.py` | 무작위 초기화, 접촉 이벤트 기록, 성공 판정 |
| `control.py` | 미분 IK → 관절 위치 명령 (속도 피드포워드, Franka 관절 속도 한계) |
| `policies.py` | α 밀기, β 던지기 스크립트 + 해석식 플래너 |
| `probe.py` | 트윈 안에서 Task 1 과 같은 실험을 돌려 플래너 계수 μ, e, kt 측정 |
| `evaluate.py` | 트윈 × 작업 × 플래너별 SR |

## 과제 해석
- α: 집지 않고 닫은 손가락으로 블록 옆면을 민다. 손을 감속해 떼면 블록이 혼자 미끄러져 멈춘다.
- β: 공을 집어 높이 0.35 m 에서 +y 로 등속 이동 중에 손가락을 연다.
- 두 작업 모두 손을 뗀 뒤의 결과가 트윈 물리(α 마찰, β 반발·접선 손실)로 정해지게 했다.
- 관측은 정답 상태(목표 좌표, 물체 위치). 3DGS 기반 인지는 `obs` 를 바꿔 끼운다.

## 무작위화와 성공 조건
| | 무작위화 | 성공 조건 |
|---|---|---|
| α | 목표: 블록에서 0.12~0.26 m, 방향 70~110° | 블록이 멈춘 뒤 중심이 목표 3 cm 이내, 로봇과 떨어져 있음 |
| β | 바구니 중심: x 0.45~0.65, y 0.32~0.50 m | 놓는 순간 TCP 수직속도 < 0.05, 수평속도 ≥ 0.2 m/s. 바구니 전에 바닥 1회 튐. 최종 위치 바구니 안 |
| 공통 | 로봇 시작 자세: home + 관절별 ±0.2 rad (충돌이면 다시 뽑음) | |

- seed 가 같으면 목표와 시작 자세가 같다. 팀원 트윈끼리 같은 seed 목록으로 비교한다.
- 바구니는 안쪽 16 cm, 높이 6 cm. 바닥·벽은 임계 감쇠 접촉(천을 깐 바구니)으로 둬서 안에서 다시 튀어 나가지 않는다.

## 플래너 (ablation 축)
| 이름 | μ | e | kt | 의미 |
|---|---|---|---|---|
| nominal | 0.5 | 0.8 | 1.0 | 보정 안 한 기본값 |
| AB | probe | probe | 1.0 | 실험 A·B 만 반영 (수직 낙하) |
| ABC | probe | probe | probe | 실험 C(비스듬한 충돌)까지 반영 |

- α: D = v²/(2a) + v²/(2μg) 로 놓는 속도 v. v 가 1.0 m/s 를 넘으면 등속으로 더 밀고 놓는다.
- β: 놓는 지점 x = 바구니 x, y = 0. D = v·t1 + kt·v·t2 로 수평 속도 v.

## 결과 (placeholder 트윈, seed 10개)
probe 값: μ 0.352, e 0.744, kt 0.786.

| 작업 | 플래너 | SR | 오차 (진행방향 성분) |
|---|---|---|---|
| α | nominal | 0% | 5.1 ± 0.7 cm (+5.1) |
| α | AB / ABC | 90% | 1.7 ± 1.0 cm (+1.6) |
| β | nominal | 100% | 4.7 ± 1.4 cm (−4.5) |
| β | AB | 100% | 2.9 ± 0.6 cm (−2.3) |
| β | ABC | 100% | 4.3 ± 0.7 cm (+3.8) |

β 오차는 튄 뒤 두 번째 착지점(바구니 첫 접촉)과 바구니 중심의 거리.

![α](fig/01_alpha_ABC_seed0.jpg)
![β](fig/02_beta_ABC_seed0.jpg)

## 만들면서 확인한 것
- **관절 속도 한계:** 그리퍼가 아래를 향한 자세에서 TCP 최고속도는 로봇 바깥 방향 0.3~0.8 m/s, 옆 방향 0.7~1.6 m/s 다 (반경 0.35~0.65 m, 높이 0.025~0.5 m). 처음 배치(바깥으로 밀기)에서는 계획 속도를 못 내서 α 가 4~5 cm 덜 갔다. 그래서 밀기와 던지기를 옆(+y)으로 바꿨다.
- **α:** 플래너의 μ 오차가 그대로 미끄럼 거리 오차가 된다 (nominal 0.5 vs 실제 0.35 → +5 cm).
- **β:** 16 cm 바구니에서는 세 플래너 모두 100% 라 SR 로는 차이가 안 난다. 착지 오차로 비교하거나 바구니를 줄여야 한다.
- **β 놓는 순간:** 손가락이 열리는 동안 공이 늦게 떨어진다. 손이 떨어진 위치가 계획보다 1.1~2.4 cm 앞이고, 그때 이미 0.12~0.19 m/s 로 내려가고 있다. ABC 의 +3.8 cm 가 이것 때문인지는 아직 분리하지 않았다.
- 공 body 의 무게중심(`ipos`)을 MjSpec 에서 직접 0 으로 두지 않으면 엉뚱한 곳에 잡혀 공이 받침대에서 굴러 떨어진다.

## 김선태 방법 적용 (2026-12-08)
팀 미팅 결정: 해석적 방법(방성진·석찬희, 구 대상)과 휴리스틱 방법(백승렬·김선태, 원기둥 대상)은 물체가 달라 한 ablation 으로 합치기 어렵다. 그래서 김선태 방법을 **우리 물체 그대로** 4개 환경(방성진·석찬희 트윈 × α·β)에 적용한다.

```powershell
python make_twins.py                                   # Task 1 보정값 → twins/bang_pla.json, twins/seok.json
python evaluate_kim.py --seeds 10 --budget 80 --video  # 4개 환경 × 4개 방법, 12 프로세스
```

| 파일 | 내용 |
|---|---|
| `make_twins.py` | 방성진: `task1_pla/results.json` (μ_바닥, e). Task 1 공 보정은 양수 solref·0.01 ms 라 0.5 ms 에서 못 쓰므로 음수 solref(k=2e4)의 감쇠 b 를 e 에 다시 맞춤. 석찬희: Task 1 보정값 (μ 0.2241, solref −20000 −8.27). 두 트윈 모두 timestep 0.5 ms (Task 1 과 같음) |
| `kim_search.py` | 원본 `dtwin/evaluation.py` 의 `plan`·`random_action`·`score`·`METHODS` 이식 |
| `evaluate_kim.py` | 4개 환경 × 4개 방법 SR, 롤아웃 후보 기록 |
| `policies.py` | `act` 인자 추가: 해석식 값을 탐색한 행동으로 덮어쓴다 (없으면 기존과 같음) |

**원본 방법 (그대로 둔 것):** 해석식 초기 행동 → 플래너 트윈에서 롤아웃 반복. 앞 절반은 초기 행동 주변을 넓게, 뒤 절반은 최고 행동 주변을 0.38 배 폭으로 무작위 탐색. 점수 최소 행동 선택, 12번째 이후 성공·1.2 cm 이하면 조기 종료, 최대 80회. 탐색 폭·범위 숫자도 원본과 같다.

**바꾼 것 (물체·로봇 스크립트 차이):**
| 원본 | 여기 |
|---|---|
| 밀기 (speed, distance, direction_offset) | α (v, stroke, dir). stroke 범위는 원본 distance 규칙 max(.25, 1.8 × 초기값) |
| 던지기 (height, speed, range, open_fraction, direction_offset) | β (H, v, y_rel, open_dt, dir). range → 놓는 지점 y (폭 7 cm), open_fraction → 손가락 여는 시각 (폭 30 ms) |
| 초기 행동: 원본 `seed_action` 경험식 | 우리 해석식 플래너 (`policies.py`) |
| 보정 안 한 물리: 원본 `default_physics` | MuJoCo 기본 접촉 (마찰 1, solref 0.02 1), 계수는 nominal |

**ablation (원본 METHODS 와 같은 축):**
| 방법 | 플래너 물리 | 탐색 |
|---|---|---|
| baseline | 보정 안 함 | 없음 (해석식 그대로) |
| variant_a | 보정 | 없음 (= 우리 해석적 방법 ABC) |
| variant_b | 보정 안 함 | 80회 |
| ours | 보정 | 80회 (김선태 방법) |

평가는 항상 보정 트윈에서 한다. ours 는 플래너 트윈 = 평가 트윈이라 탐색에서 찾은 성공이 그대로 재현된다 (현실 오차는 반영되지 않음).

## 다음
- [x] 팀원 트윈 json (Task 1 보정값)으로 같은 seed 평가 (`bang_pla`, `seok`)
- [ ] β 바구니 크기 결정 (변별력)
- [ ] β 놓는 순간 지연 보정, kt 의 충돌 각도 의존성 확인
