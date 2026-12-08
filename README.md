# Task 2

| α: 블록 밀기 | β: 한 번 튀겨 바구니에 넣기 |
|---|---|
| ![alpha](task2/fig/05_alpha_ABC_seed0.gif) | ![beta](task2/fig/06_beta_ABC_seed0.gif) |
| 블록을 밀고 손을 떼면 초록 목표 위에 멈춘다 | 공을 집어 옆으로 움직이는 중에 놓고, 한 번 튀어 바구니에 들어간다 |

원본 mp4: [α](task2/fig/03_alpha_ABC_seed0.mp4), [β](task2/fig/04_beta_ABC_seed0.mp4)

## 실행
```bash
pip install -r requirements.txt
cd task2
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda
python evaluate.py --twin placeholder --seeds 10 --video 1
```
- 결과는 `task2/runs/` 에 저장된다.
- `twins/placeholder.json` 은 Task 1 보정 전 가상 값이다.

## 방성진 메서드 — Analytic Prediction with Stochastic Residuals (`bang/`)
α(밀기)와 β(던지기)를 같은 방법으로 푼다: 손을 떠난 뒤 결과를 해석식으로 예측하고, 해석식이 놓치는 마찰·충돌의
흩어짐은 '예측 → 실제' 잔차 분포로 보태 성공 확률이 가장 높은 행동을 고른다. 팀원 네 환경에 그대로 적용했다.

| 환경 | α | β |
|---|---:|---:|
| 방성진 (PLA 블록·공) | 9/10 | 10/10 |
| 석찬희 (지우개·탁구공) | 10/10 | 10/10 |
| 김선태 (블록·공) | 10/10 | 9/10 |
| 백승렬 (경사 상자·원기둥) | 0°: 10/15, 10°: 7/15 | 12/15 |

실행: `bang/run_my_method.ps1 -Target bang_seok` (또는 `kim`, `baek`, `all`). 준비와 자세한 내용은 [bang/README.md](bang/README.md).
