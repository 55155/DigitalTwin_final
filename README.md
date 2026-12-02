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
