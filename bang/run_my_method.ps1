# 방성진 메서드 (해석식 비행 + 확률적 접촉) 를 팀원 네 환경에 적용하는 스크립트 하나.
#
# 사용 (FinalProject 폴더에서):
#   .\run_my_method.ps1 -Target baek      # 백승렬 환경: 경사 상자 α (0°·10°) + 원기둥 β  → 원기둥 12/15
#   .\run_my_method.ps1 -Target kim       # 김선태 환경: 블록 10/10, 공 9/10
#   .\run_my_method.ps1 -Target bang_seok # 방성진·석찬희 트윈: α 9/10·10/10, β 10/10·10/10
#   .\run_my_method.ps1 -Target all
#
# 먼저 필요한 것 (README.md "다른 PC 에서 재현"):
#   pip install mujoco==3.8.1 numpy scipy pyyaml pandas trimesh opencv-python matplotlib imageio-ffmpeg
#   task2/third_party/mujoco_menagerie        (Menagerie, commit 526cc49)        — bang_seok
#   kim_cross/external/kim_dtwin              (김선태 원본 digital-twin-suntaekim) — kim
#   kim_cross/external/baek_abc_cem           (백승렬 원본 DigitalTwin_ABC_CEM)   — baek
param([ValidateSet("bang_seok", "kim", "baek", "all")][string]$Target = "all", [int]$Workers = 8)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$root = $PSScriptRoot

function Need($path, $what) {
    if (-not (Test-Path (Join-Path $root $path))) { throw "$path 가 없습니다: $what" }
}

if ($Target -in "bang_seok", "all") {
    Need "task2/third_party/mujoco_menagerie" "Menagerie 를 받아 주세요 (README.md 0단계)"
    Push-Location "$root/task2"
    python make_twins.py
    python ours_prob.py --twins bang_pla seok --workers $Workers      # → results/ours_prob_task2.json
    Pop-Location
}

if ($Target -in "kim", "all") {
    Need "kim_cross/external/kim_dtwin/src" "김선태 원본 프로젝트를 복사해 주세요"
    Push-Location "$root/kim_cross/external/kim_dtwin"
    $env:PYTHONPATH = "src"
    if (-not (Test-Path "runs/sample/demo/physics.json")) {          # 김선태 원본 파이프라인으로 보정 (한 번만)
        python -m dtwin sample generate --config configs/sample.yaml
        python -m dtwin scene build --config configs/sample.yaml --run-id demo
        python -m dtwin track --config configs/sample.yaml --run-id demo
        python -m dtwin calibrate --config configs/sample.yaml --run-id demo
    }
    Remove-Item Env:PYTHONPATH
    Pop-Location
    Push-Location "$root/kim_cross"
    python kim_env_ours.py all --workers $Workers                    # → results/kim_env_ours.json
    Pop-Location
}

if ($Target -in "baek", "all") {
    Need "kim_cross/external/baek_abc_cem/src" "백승렬 원본 프로젝트를 영문 경로에 복사해 주세요"
    Push-Location "$root/kim_cross"
    $env:BAEK_DT = "0"                                                # 원본 25 µs (발표 결과와 같은 조건; 비우면 baek_dt.py 기본 200 µs)
    # 상자 밀기 α (경사 0°·10°): 놓는 상태 보정 → 물체만 미끄럼 분포 → 시험 15회 × 2
    python baek_slide.py calib --workers $Workers
    python baek_slide.py calib --extend --workers $Workers           # 놓는 위치를 넓혀 보정 추가 (원래 결과와 같은 64회)
    python baek_slide.py library
    python baek_slide.py test --workers $Workers
    # 원기둥 β: 놓는 상태 보정 → 물체만 낙하 분포 → 시험 15회
    python baek_drop.py calib --workers $Workers
    python baek_drop.py calib --extend --workers $Workers            # 먼 놓는 위치 보정 추가 (원래 결과와 같은 48회)
    python baek_drop.py library --drops 100
    python baek_drop.py test --workers $Workers
    foreach ($t in "baek_slide", "baek_drop") {
        New-Item -ItemType Directory -Force "$root/results/$t" | Out-Null
        Copy-Item "runs/$t/*.json" "$root/results/$t/" -Force
    }
    python -c "import json; d=json.load(open('runs/baek_drop/test.json',encoding='utf-8')); s=json.load(open('runs/baek_slide/test.json',encoding='utf-8')); print('baek cylinder beta', sum(r['success'] for r in d), '/', len(d)); [print('baek box', c, sum(r['success'] for r in s if r['case']==c), '/', sum(r['case']==c for r in s)) for c in ('alpha_0','alpha_10')]"
    Remove-Item Env:BAEK_DT
    Pop-Location
}
