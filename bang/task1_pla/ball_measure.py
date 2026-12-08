"""IMG_1212 (공 떨어뜨리기): 소리로 충돌 시각, 영상으로 놓은 높이를 잰다.

- 충돌 시각: 오디오 에너지 봉우리. 첫 튐 높이 h1 = g*dt^2/8 (1·2번째 충돌 간격 dt).
- 놓은 높이: 공 아래 기둥에서 움직이는 어두운 덩어리를 찾고, 자유낙하 포물선(가속도 g 고정)에 맞춘다.
  속도가 0인 꼭짓점이 놓은 순간, 오디오 충돌 시각의 포물선 위치가 바닥 접촉 위치다.
- 축척: 벽 체커보드(10 mm) 0.650 px/mm. 공 지름(50 mm ≈ 33 px)으로 교차 확인.
- 12-08 추가 영상 IMG_1219–1221: 가로 1920×1080, 체커보드 0.671 px/mm (영상별 값은 VIDEOS).
사용: python ball_measure.py IMG_1212.mov IMG_1219.mov ...  → ball_trials.csv, fig/ball_track.jpg
"""
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

HERE = Path(__file__).resolve().parent
G = 9.81
PX_PER_M = 650.0          # 체커보드 세로·가로 평균 0.650 px/mm
FLOOR_Y_MIN = 1150        # 바닥 근처 (튄 직후 공을 찾는 영역)
END_S = 57.0              # 57 s 이후는 공을 주워 들고 나가는 소리 (영상으로 확인)
# 영상별 (px/m, 튄 직후 공을 찾는 y 하한, 이 시각 이후 충돌은 버림). 축척은 findChessboardCornersSB (17×26) 칸 평균.
VIDEOS = {"IMG_1212": (650.0, 1150, 57.0),
          "IMG_1219": (671.0, 850, 36.0), "IMG_1220": (671.0, 850, 33.0), "IMG_1221": (671.0, 850, 31.0)}


def impacts(video):
    """오디오 봉우리 (2 ms 창, 바닥 소음 +25 dB, ±50 ms 안 최대)."""
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-vn", "-ac", "1",
                          "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16) / 32768
    hop = 32
    e = 20 * np.log10(np.sqrt((x[: len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-9)
    floor = np.median(e)
    return np.array([i * hop / 16000 for i in range(25, len(e) - 25)
                     if e[i] > floor + 25 and e[i] >= e[i - 25:i + 25].max()])


def group_drops(t, end_s=END_S):
    """충돌 묶음: 앞 충돌과 1.5 s 이상 떨어지면 새 낙하."""
    drops, cur = [], [t[0]]
    for a in t[1:]:
        if a - cur[-1] > 1.5:
            drops.append(cur); cur = [a]
        else:
            cur.append(a)
    drops.append(cur)
    return [d for d in drops if len(d) >= 3 and d[0] < end_s]   # 3번 이상 튄 것만 낙하로 본다


def bounce_chain(d):
    """첫 충돌에서 시작해 간격 비가 0.35–0.65 로 이어지는 가장 긴 충돌 순서.
    공이 공중에 있을 때 난 다른 소리(영상으로 확인: IMG_1219 5.53 s, IMG_1220 24.71·24.80 s)를 걸러낸다."""
    best = [d[0]]
    def grow(ch, rest):
        nonlocal best
        if len(ch) > len(best): best = ch
        for k, t in enumerate(rest):
            if len(ch) < 2 or 0.35 < (t - ch[-1]) / (ch[-1] - ch[-2]) < 0.65:
                grow(ch + [t], rest[k + 1:])
    grow([d[0]], list(d[1:]))
    return best


def blobs(g, prev):
    m = ((g < 110) & (cv2.absdiff(g, prev) > 20)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    return [(cen[i][0], cen[i][1]) for i in range(1, n)
            if 60 < st[i][4] < 3000 and 8 < st[i][2] < 60 and st[i][3] < 140]


def track(cap, ti, rng, px_per_m=PX_PER_M, floor_y=FLOOR_Y_MIN):
    fps = cap.get(cv2.CAP_PROP_FPS)
    k0 = int(round((ti - 1.0) * fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
    fr = []
    for k in range(k0, int((ti + 0.25) * fps)):
        ok, f = cap.read()
        if not ok: break
        fr.append((k / fps, f))
    gs = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0) for _, f in fr]
    pts = np.array([(fr[k][0], *b) for k in range(2, len(fr)) for b in blobs(gs[k], gs[k - 2])])
    post = pts[(pts[:, 0] > ti) & (pts[:, 0] < ti + 0.12) & (pts[:, 2] > floor_y)]
    xb = np.median(post[:, 1]); y_post = post[:, 2].max()
    fall = pts[(np.abs(pts[:, 1] - xb) < 40) & (pts[:, 0] < ti)]
    a = G * px_per_m / 2
    best = None
    for _ in range(3000):                               # RANSAC: y = a t^2 + b t + c, a 고정
        s = fall[rng.choice(len(fall), 2, replace=False)]
        if s[0, 0] == s[1, 0]: continue
        r = s[:, 2] - a * s[:, 0] ** 2
        b = (r[1] - r[0]) / (s[1, 0] - s[0, 0]); c = r[0] - b * s[0, 0]
        res = np.abs(a * fall[:, 0] ** 2 + b * fall[:, 0] + c - fall[:, 2])
        if abs(a * ti ** 2 + b * ti + c - y_post) > 60: continue   # 충돌 시각에 바닥 근처여야 한다
        inl = fall[res < 8]
        if best is None or len(inl) > len(best): best = inl
    A = np.c_[best[:, 0], np.ones(len(best))]
    b, c = np.linalg.lstsq(A, best[:, 2] - a * best[:, 0] ** 2, rcond=None)[0]
    y = lambda t: a * t ** 2 + b * t + c
    t0 = -b / (2 * a)
    return dict(t_release=t0, y_release=y(t0), y_contact=y(ti), x=xb, n=len(best), pts=best,
                frame=min(fr, key=lambda q: abs(q[0] - best[:, 0].min()))[1])


def main(videos):
    rows, tiles = [], []
    for video in videos:
        name = video.stem; ppm, floor_y, end_s = VIDEOS[name]
        d_all = group_drops(impacts(video), end_s)
        cap = cv2.VideoCapture(str(video)); rng = np.random.default_rng(0)
        for d in d_all:
            tr = track(cap, d[0], rng, ppm, floor_y)
            h0 = (tr["y_contact"] - tr["y_release"]) / ppm            # 공 중심 낙하 거리 = 바닥에서 공 밑면 높이
            d = bounce_chain(d)
            dt = np.diff(d)
            h1 = G * dt[0] ** 2 / 8
            rows.append(dict(video=name, t_impact=round(d[0], 3), drop_h_m=round(h0, 4), fall_time_s=round(d[0] - tr["t_release"], 3),
                             bounce1_h_m=round(h1, 4), e_first=round(np.sqrt(h1 / h0), 3),
                             e_next=round(dt[1] / dt[0], 3), n_track=tr["n"]))
            img = tr["frame"].copy()
            for q in tr["pts"]: cv2.circle(img, (int(q[1]), int(q[2])), 6, (0, 0, 255), -1)
            for yy, col in ((tr["y_release"], (0, 255, 0)), (tr["y_contact"], (255, 0, 0))):
                cv2.line(img, (int(tr["x"]) - 90, int(yy)), (int(tr["x"]) + 90, int(yy)), col, 4)
            hh, ww = img.shape[:2]
            img = cv2.resize(img, (270, 480)) if hh > ww else cv2.resize(img[:, max(0, int(tr["x"]) - 300):int(tr["x"]) + 300], (270, 480))
            cv2.putText(img, f"{name[4:]} {d[0]:.1f}s h0={h0 * 100:.0f}cm", (5, 22), 0, 0.55, (0, 0, 255), 2)
            tiles.append(img)
    while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(HERE / "fig" / "ball_track.jpg"),
                np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
    with (HERE / "ball_trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]])
