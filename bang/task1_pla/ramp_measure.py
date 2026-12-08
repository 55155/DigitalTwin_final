"""IMG_1206–1210, IMG_1215–1218 (블록 미끄럼): 정지한 블록과 경사판 끝 사이 거리를 mm 로.

축척은 깊이마다 다르다. 바닥이 평평하고 카메라가 수평이면 바닥 위 점의 축척(px/mm)은 그 점의 화면 y 에
대해 1차식이다. 두 기준으로 그 직선을 정한다.
  - 벽 체커보드(10 mm 칸): 벽면 깊이의 축척, 벽-바닥 경계선 y
  - 경사판 앞 모서리(길이 800 mm): 앞 모서리 깊이의 축척, 앞쪽 끝이 바닥에 닿는 y
블록 위치는 바닥에 닿은 밑변 y 와 좌우 중심 x. 경사판 끝(바닥에 닿은 왼쪽 모서리)은 같은 y 행에서
경사판 색이 시작되는 x. 거리 = (경사판 끝 x - 블록 중심 x) / 축척.
12-08 영상 1215–1218: 책 높이는 화면 속 윗면 앞 모서리 기울기(프레임에서 직접 읽음)로 확인 (22.5·20.5·17.0·15.2° ↔ 309·274·239·210 mm 의 22.7·20.0·17.4·15.2°).
이 영상들의 t_start 는 블록이 바닥에 멈춘 것을 확인한 시각이다 (시도 구분용).
사용: python ramp_measure.py <영상 폴더>  → ramp_trials.csv, fig/ramp_rest.jpg
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RAMP_MM = 800.0
# IMG_1216 은 경사판 윗부분이 그늘져 마스크가 위 끝(x≈1890)까지 닿지 않는다 (x 1744 에서 끊김).
# 같은 카메라·같은 경사판 깊이(앞 모서리 바닥 y 1061–1070)인 1215·1217·1218 의 앞 모서리 축척 평균을 쓴다.
S_FRONT_OVERRIDE = {"IMG_1216": round((0.9357 + 0.9350 + 0.9291) / 3, 4)}
BOOK_H = {"IMG_1206": 309, "IMG_1207": 309, "IMG_1208": 274, "IMG_1209": 239, "IMG_1210": 210,
          "IMG_1215": 309, "IMG_1216": 274, "IMG_1217": 239, "IMG_1218": 210}
# (영상, 출발 시각 s, 정지 확인 시각 s, 메모)  출발은 영상에서 블록이 움직이기 시작한 프레임
TRIALS = [("IMG_1206", 7.5, 12.0, ""), ("IMG_1206", 20.6, 30.0, "경사판 위에서 멈춤"),
          ("IMG_1207", 5.233, 9.0, ""),
          ("IMG_1208", 5.0, 8.0, ""), ("IMG_1208", 15.0, 18.0, ""),
          ("IMG_1209", 4.6, 7.0, ""), ("IMG_1209", 16.8, 19.0, ""),
          ("IMG_1210", 3.8, 7.0, ""), ("IMG_1210", 16.3, 22.0, "경사판 끝에 기대어 멈춤"),
          ("IMG_1210", 32.7, 36.0, ""),
          ("IMG_1215", 8.3, 8.3, ""), ("IMG_1215", 19.3, 19.3, ""), ("IMG_1215", 30.7, 30.7, ""),
          ("IMG_1216", 7.5, 7.5, ""), ("IMG_1216", 16.0, 16.0, ""), ("IMG_1216", 25.0, 25.0, ""), ("IMG_1216", 32.5, 32.5, ""),
          ("IMG_1217", 8.5, 8.5, ""), ("IMG_1217", 16.5, 16.5, ""), ("IMG_1217", 24.0, 24.0, ""), ("IMG_1217", 32.5, 32.5, ""),
          ("IMG_1217", 39.7, 39.7, ""),
          ("IMG_1218", 8.3, 8.3, ""), ("IMG_1218", 16.5, 16.5, ""), ("IMG_1218", 28.0, 28.0, ""), ("IMG_1218", 37.3, 37.3, "")]


def frame(video, t):
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    return f


def ramp_mask(f):
    h = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    # 골판지: 색상 10–26, 채도 > 40, 밝기 > 170 (걸레받이 나무는 밝기 ~140 이라 빠진다)
    m = ((h[..., 0] >= 10) & (h[..., 0] <= 26) & (h[..., 1] > 40) & (h[..., 2] > 170)).astype(np.uint8)
    m[:650] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)


def references(f):
    """벽 체커보드 축척·위치, 벽-바닥 경계 y, 경사판 앞 모서리 축척·바닥 y, 경사판 끝 x(y)."""
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(g, (17, 26))
    if not ok:
        ok, c = cv2.findChessboardCornersSB(g, (26, 17))
    if not ok:
        ok, c = cv2.findChessboardCornersSB(g, (17, 26), flags=cv2.CALIB_CB_EXHAUSTIVE)
    c = c.reshape(-1, 2)
    d = np.linalg.norm(c[:, None] - c[None], axis=2); d[d == 0] = 1e9
    s_wall = np.median(d.min(1)) / 10.0                     # 이웃 코너 간격 / 10 mm
    # 벽-바닥 경계: 체커보드 아래 열에서 밝기가 크게 바뀌는 마지막 행 (걸레받이 아래 끝)
    x0 = int(c[:, 0].mean())
    col = g[700:1080, x0 - 20:x0 + 20].mean(1)
    y_wall = 700 + int(np.argmax(np.abs(np.diff(col)))) + 1
    m = ramp_mask(f)
    ys, xs = np.nonzero(m)
    # 앞 모서리 = 각 x 열에서 경사판 마스크의 가장 아래 행 → 직선 맞춤
    cols = np.unique(xs)
    bottom = np.array([(x, ys[xs == x].max()) for x in cols])
    keep = bottom[(bottom[:, 0] > cols.min() + 60) & (bottom[:, 0] < cols.max() - 60)]
    k, b = np.polyfit(keep[:, 0], keep[:, 1], 1)
    for _ in range(10):                                     # 아래 테두리만: 그림자로 마스크가 빈 열(선보다 위)은 뺀다
        keep = keep[keep[:, 1] > k * keep[:, 0] + b - 4]
        k, b = np.polyfit(keep[:, 0], keep[:, 1], 1)
    x_front = cols.min()                                    # 앞쪽 끝(바닥) 근처
    toe_rows = {int(y): xs[ys == y].min() for y in np.unique(ys)}
    return dict(s_wall=s_wall, y_wall=y_wall, slope=k, front_b=b, toe_rows=toe_rows, mask=m,
                x_front=x_front, y_front=k * x_front + b)


def block(f, x_hint, y_hint):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    x0, y0 = int(x_hint) - 90, int(y_hint) - 70
    roi = g[y0:y0 + 140, x0:x0 + 180]
    m = (roi < 60).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    i = 1 + np.argmax(st[1:, 4])
    x, y, w, h, a = st[i]
    ys, xs = np.nonzero(lab == i)
    return dict(xc=x0 + x + w / 2, y_bottom=y0 + ys.max(), x_left=x0 + x, x_right=x0 + x + w, w=w, h=h)


def main(vdir):
    vdir = Path(vdir)
    import json
    hints = json.loads((HERE / "ramp_hints.json").read_text()) if (HERE / "ramp_hints.json").exists() else {}
    rows, tiles = [], []
    refs = {}
    for v, t_start, t_rest, note in TRIALS:
        f = frame(vdir / f"{v}.mov", t_rest)
        if v not in refs:
            refs[v] = references(frame(vdir / f"{v}.mov", t_rest))
        r = refs[v]
        x_top = max(r["toe_rows"].values()) if False else None
        ys, xs = np.nonzero(r["mask"])
        x_end = xs.max()
        front_px = (x_end - r["x_front"]) * np.hypot(1, r["slope"])
        s_front = S_FRONT_OVERRIDE.get(v, front_px / RAMP_MM)
        hx, hy = hints.get(f"{v}@{t_rest}", (None, None))
        b = block(f, hx, hy)
        ky = (s_front - r["s_wall"]) / (r["y_front"] - r["y_wall"])
        s = r["s_wall"] + ky * (b["y_bottom"] - r["y_wall"])
        toe = r["toe_rows"].get(int(b["y_bottom"]), np.nan)
        d = (toe - b["xc"]) / s
        ang_img = np.degrees(np.arctan(-r["slope"]))
        rows.append(dict(video=v, book_mm=BOOK_H[v], t_start=t_start, angle_book_deg=round(np.degrees(np.arcsin(BOOK_H[v] / RAMP_MM)), 2),
                         angle_img_deg=round(ang_img, 2), s_wall=round(r["s_wall"], 4), s_front=round(s_front, 4),
                         s_block=round(s, 4), y_wall=r["y_wall"], y_front=round(r["y_front"], 1), toe_x=toe,
                         block_x=round(b["xc"], 1), block_y=b["y_bottom"], stop_mm=round(d, 1), note=note))
        img = f.copy()
        cv2.line(img, (int(r["x_front"]), int(r["y_front"])), (int(x_end), int(r["slope"] * x_end + r["front_b"])), (0, 255, 255), 2)
        cv2.circle(img, (int(b["xc"]), int(b["y_bottom"])), 6, (0, 0, 255), -1)
        cv2.circle(img, (int(toe), int(b["y_bottom"])), 6, (255, 0, 0), -1)
        cv2.line(img, (0, r["y_wall"]), (1920, r["y_wall"]), (0, 255, 0), 1)
        c = cv2.resize(img[760:1080, 300:1800], (750, 160))
        cv2.putText(c, f"{v} {t_start}s  {d:.0f} mm", (5, 20), 0, 0.55, (0, 0, 255), 2)
        tiles.append(c)
    cv2.imwrite(str(HERE / "fig" / "ramp_rest.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) if i + 1 < len(tiles) else np.hstack([tiles[i], np.zeros_like(tiles[i])]) for i in range(0, len(tiles), 2)]))
    with (HERE / "ramp_trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\simuser\Downloads")
