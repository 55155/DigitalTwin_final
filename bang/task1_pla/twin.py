"""Task 1 MuJoCo 트윈: 실측 기하·질량으로 장면을 만들고, 블록 미끄럼·공 낙하를 시뮬레이션한다.

좌표: 바닥 z=0. 경사판 아래 끝(바닥에 닿은 모서리)이 x=0, 경사판은 +x 쪽으로 올라간다.
블록은 -x 쪽 바닥으로 미끄러져 나가고, 정지 거리 = -(블록 중심 x) [m].
마찰: MuJoCo 는 두 geom 마찰 중 큰 값을 쓰므로 블록 마찰을 0 으로 두고 경사판(mu_ramp), 바닥(mu_floor)에 값을 준다.
"""
import mujoco
import numpy as np

RAMP_L, RAMP_T, RAMP_W = 0.800, 0.009, 0.30     # 골판지 2겹 두께 약 9 mm (영상 앞 모서리 두께)
BLOCK = (0.050, 0.050, 0.030); BLOCK_M = 0.089566
BALL_R, BALL_M = 0.025, 0.078191
START_S = 0.775                                 # 블록 중심의 출발 위치: 경사판 끝에서 경사 따라 775 mm (윗면이 경사판 위 끝과 맞닿게 놓음)
DT = 0.0005


def ramp_angle(book_mm):
    return np.arcsin(book_mm / 1000 / RAMP_L)


def block_xml(theta, mu_ramp, mu_floor, start_s=START_S):
    c, s = np.cos(theta), np.sin(theta)
    # 경사판 상자: 아래-왼쪽 모서리가 원점. 중심 = R @ (L/2, 0, T/2)
    ramp_c = (c * RAMP_L / 2 - s * RAMP_T / 2, 0, s * RAMP_L / 2 + c * RAMP_T / 2)
    # 블록 중심: 윗면 왼쪽 모서리 (−s T, 0, c T) 에서 경사 따라 start_s, 법선 방향 블록 반높이
    top0 = np.array([-s * RAMP_T, 0, c * RAMP_T])
    blk = top0 + start_s * np.array([c, 0, s]) + BLOCK[2] / 2 * np.array([-s, 0, c])
    ang = -np.degrees(theta)                     # MuJoCo euler y: +각은 x 를 -z 로 → 오르막은 음수
    hx, hy, hz = (v / 2 for v in BLOCK)
    return f"""<mujoco>
  <option timestep="{DT}" cone="elliptic" impratio="10"/>
  <default><geom solref="0.004 1" solimp="0.95 0.99 0.001" condim="3"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 .1" friction="{mu_floor} 0.005 0.0001"/>
    <geom name="ramp" type="box" size="{RAMP_L / 2} {RAMP_W / 2} {RAMP_T / 2}" pos="{ramp_c[0]} 0 {ramp_c[2]}"
          euler="0 {ang} 0" friction="{mu_ramp} 0.005 0.0001"/>
    <body name="block" pos="{blk[0]} 0 {blk[2]}" euler="0 {ang} 0"><freejoint/>
      <geom type="box" size="{hx} {hy} {hz}" mass="{BLOCK_M}" friction="0 0 0"/></body>
  </worldbody></mujoco>"""


def simulate_block(book_mm, mu_ramp, mu_floor, start_s=START_S, t_max=6.0, traj=False):
    m = mujoco.MjModel.from_xml_string(block_xml(ramp_angle(book_mm), mu_ramp, mu_floor, start_s))
    d = mujoco.MjData(m)
    still, out = 0, []
    for k in range(int(t_max / DT)):
        mujoco.mj_step(m, d)
        if traj and k % int(1 / 30 / DT) == 0:
            out.append((d.time, *d.qpos[:7]))
        v = np.linalg.norm(d.qvel[:3])
        still = still + 1 if v < 1e-3 else 0
        if still > int(0.2 / DT):
            break
    stop = -d.qpos[0]
    return (stop, np.array(out), m) if traj else stop


BALL_DT = 1e-5   # 0.1 ms 이면 첫 접촉 스텝의 파고듦이 매번 달라 e 가 ±10% 흔들린다 (0.01 ms 에서 ±0.2%)


def ball_xml(h0, timeconst, dampratio):
    return f"""<mujoco>
  <option timestep="{BALL_DT}"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1" solref="{timeconst} {dampratio}" solimp="0.99 0.99 0.001"/>
    <body name="ball" pos="0 0 {h0 + BALL_R}"><freejoint/>
      <geom type="sphere" size="{BALL_R}" mass="{BALL_M}" solref="{timeconst} {dampratio}" solimp="0.99 0.99 0.001"/></body>
  </worldbody></mujoco>"""


def simulate_ball(h0, dampratio, timeconst=0.002, traj=False, t_max=None):
    """놓은 높이 h0 (공 밑면) → 첫 튐 최고 높이 (공 밑면, m). traj=True 면 t_max 까지 30 fps 궤적도."""
    m = mujoco.MjModel.from_xml_string(ball_xml(h0, timeconst, dampratio))
    d = mujoco.MjData(m)
    hit, best, out, apex = False, 0.0, [], False
    while d.time < (t_max or 3.0):
        mujoco.mj_step(m, d)
        z = d.qpos[2] - BALL_R
        if traj and len(out) <= d.time * 30: out.append((d.time, z))
        if d.ncon > 0: hit = True
        if hit and d.ncon == 0 and not apex:
            best = max(best, z)
            apex = d.qvel[2] < 0
        if apex and not traj:
            break
    return (best, np.array(out)) if traj else best
