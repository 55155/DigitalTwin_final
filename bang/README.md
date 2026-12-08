# Digital Twin 기말 프로젝트 — 방성진: Analytic Prediction with Stochastic Residuals

**하나의 방법으로 α(밀기)와 β(던지기)를 같이 푼다.** 물체가 로봇 손을 떠난 뒤의 결과(멈춘 점 / 튄 뒤 위치)를
강체 해석식으로 예측하고, 해석식이 놓치는 부분(마찰·충돌의 흩어짐)은 '해석식 예측 → 실제' 잔차의 확률 분포로 보탠다.
그 분포로 행동마다 성공 확률을 계산해 가장 높은 행동을 고른다. 잔차 분포는 Task 1 에서 보정한 트윈에서 로봇 없이
물체만 여러 번 시뮬레이션해 얻는다. 같은 4단계를 팀원 네 명의 환경(방성진·석찬희·김선태·백승렬)에 그대로 적용했다.

키워드: hybrid (grey-box) model, stochastic residual, Monte Carlo success probability, multi-fidelity planning,
release-state model, acoustic system identification (Task 1).

## Task 1 — PLA 블록·공 실측 보정 (`task1_pla/`)
- 물체: Fusion 360 설계 → PLA 3D 출력 (`print/`: STL·STEP, 10 mm 체커보드). 블록 50×50×30 mm 89.6 g, 공 Ø50 mm 78.2 g.
- 블록 경사 미끄럼 15.2°·17.4°·20.0°, 공 낙하 0.73·1.07·1.38 m. 휴대폰 영상(60 fps) + 오디오(48 kHz).
- 오디오: 충돌음 간격 Δt 로 h = gΔt²/8, e = √(h₁/h₀) (Aguiar & Laudares, Am. J. Phys. 71, 499, 2003).

| 파일 | 내용 |
|---|---|
| `ramp_measure.py`, `ball_measure.py` | 영상 → 블록 멈춘 거리, 공 궤적·충돌 시각 (`*_trials.csv`) |
| `audio_figs.py`, `resolution.py`, `vision_vs_audio.py` | 충돌음 분석, 오디오 vs 영상 시각 정밀도, 두 방법으로 만든 e 비교 |
| `twin.py`, `calibrate.py` | MuJoCo 트윈, μ·e 보정과 검증 → `results.json`, `fig/task1_results.png` |

## Task 2 — 방법 (4단계)
1. **놓는 상태**: 보정용 로봇 실행 몇 번으로 물체가 손가락을 떠나는 순간의 상태를 잰다 (kNN 평균 + 흩어짐 σ).
2. **해석식**: α 블록 미끄럼 D = |v|²/(2μg), β 공 포물선 → 첫 충돌점.
3. **확률**: 로봇 없이 물체만, 놓는 상태 잡음(+ μ ±2 %)으로 N번 → '해석식 → 실제' 편차 Δ 분포 (충돌 속력 조건부).
4. **계획**: 행동 격자를 해석식 + Δ 몬테카를로로 순위 → 상위 후보를 물체만 시뮬레이션으로 확인 → 성공 확률 최대 행동.
   시행당 로봇 실행 1번. β 는 첫 충돌이 바구니 밖(벽 + 반지름 + 5 mm)이어야 하고, 확률이 포화되면 목표 거리로 순위.

| 환경 | 코드 | α | β |
|---|---|---:|---:|
| 방성진 (PLA 블록·공) | `task2/ours_prob.py` + `twins/bang_pla.json` | 9/10 | 10/10 |
| 석찬희 (지우개·탁구공) | `task2/ours_prob.py` + `twins/seok.json` | 10/10 | 10/10 |
| 김선태 (블록·공, 합성 샘플) | `kim_cross/kim_env_ours.py` | 10/10 | 9/10 |
| 백승렬 (경사 상자·원기둥) | `kim_cross/baek_slide.py`, `baek_drop.py` | 0°: 10/15, 10°: 7/15 | 12/15 |

결과 json: `results/ours_prob_task2.json`, `results/kim_env_ours.json`, `results/baek_slide/test.json`, `results/baek_drop/test.json`.
비교 기준(해석식만, 같은 시행): `results/kim_search/cross_summary.md`.

## 폴더
| 경로 | 내용 |
|---|---|
| `task2/` | Panda 장면·제어·판정 (`scene.py`, `env.py`, `control.py`), 해석식 플래너 (`policies.py`, `probe.py`), 트윈 (`twin.py`, `make_twins.py`, `twins/`), **방법** `ours_prob.py`, 비교 기준 `evaluate.py`·`evaluate_kim.py`·`kim_search.py`. 자세한 내용은 `task2/README.md` |
| `kim_cross/` | 다른 팀원 환경에 적용: `kim_env_ours.py` (김선태), `baek_slide.py`·`baek_drop.py` (백승렬, 그림 `baek_drop_fig.py`), 해석식 기준 `baek_kim.py`, 표 `summarize.py` |
| `results/` | 위 실행들의 결과 json·csv |
| `print/` | 3D 출력 파일, 체커보드 |
| `fig/` | 발표 그림 |

## 다른 PC 에서 재현
확인 환경: Windows 11, Python 3.11.9, MuJoCo 3.8.1, numpy 2.4, scipy 1.17 (opencv·matplotlib·imageio-ffmpeg 는 Task 1 측정·그림용).
`runs/`, `external/`, `third_party/` 는 용량 때문에 git 에서 제외되어 있어 아래 0단계에서 받는다.

```powershell
# 0) 준비
git clone https://github.com/55155/DigitalTwin_final.git
cd DigitalTwin_final/bang
pip install mujoco==3.8.1 numpy scipy matplotlib opencv-python imageio-ffmpeg pyyaml pandas trimesh
git clone https://github.com/google-deepmind/mujoco_menagerie.git task2/third_party/mujoco_menagerie
git -C task2/third_party/mujoco_menagerie checkout 526cc49

# 1) Task 1 보정·검증 (측정 csv → results.json, 영상 원본은 필요 없음)
cd task1_pla; python calibrate.py; cd ..

# 2) Task 2, 방성진·석찬희 트윈 → results/ours_prob_task2.json   (8코어 약 6분)
cd task2; python make_twins.py; python ours_prob.py --twins bang_pla seok --workers 8; cd ..

# 3) 김선태 환경 → results/kim_env_ours.json
#    김선태 원본 프로젝트(digital-twin-suntaekim)를 kim_cross/external/kim_dtwin 에 복사한 뒤, 원본 파이프라인으로 보정
cd kim_cross/external/kim_dtwin; $env:PYTHONPATH = "src"
python -m dtwin sample generate --config configs/sample.yaml
python -m dtwin scene build --config configs/sample.yaml --run-id demo
python -m dtwin track --config configs/sample.yaml --run-id demo
python -m dtwin calibrate --config configs/sample.yaml --run-id demo
cd ../..; python kim_env_ours.py all --workers 8                         # (약 3분)

# 4) 백승렬 환경 → results/baek_slide/test.json, results/baek_drop/test.json
#    백승렬 원본 프로젝트(DigitalTwin_ABC_CEM)를 kim_cross/external/baek_abc_cem 에 복사 (한글 경로면 MuJoCo 가 메시를 못 읽음)
#    25 µs 물리라 오래 걸린다 (수 시간)
python baek_slide.py calib --workers 8; python baek_slide.py calib --extend --workers 8; python baek_slide.py library; python baek_slide.py test --workers 8
python baek_drop.py calib --workers 8; python baek_drop.py calib --extend --workers 8; python baek_drop.py library --drops 100; python baek_drop.py test --workers 8
```

위 2~4단계는 스크립트 하나로도 돌릴 수 있다 (팀원 원본 코드를 external/ 에 복사한 뒤):
`.\run_my_method.ps1 -Target bang_seok` (또는 `kim`, `baek`, `all`)

기대 결과: Task 1 공 검증 오차 0.70 / 0.88 / 0.69 cm (1.38 / 1.07 / 0.73 m), Task 2 성공 수는 위 표와 같다.
