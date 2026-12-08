"""가설 확인: 오디오(48 kHz)가 영상(30 fps)보다 충돌 시각을 훨씬 촘촘하게 잡는가.

같은 공 낙하 9번에서 충돌 시각과 첫 튐 높이를 두 방법으로 따로 구해 비교한다.
- 오디오: 48 kHz 원신호에서 충돌음이 시작되는 샘플 (봉우리 ±5 ms 안, 고역 통과 후 최대값 30% 첫 도달).
- 영상: 공 중심을 프레임마다 찾고, 내려오는 포물선과 튀어 오르는 포물선(둘 다 g 고정)의 교점 = 충돌 시각.
  첫 튐 높이는 오르는 포물선 꼭짓점과 바닥 접촉 위치의 픽셀 차.
- 영상만 쓰는 단순한 방법: 공이 가장 낮게 찍힌 프레임 시각 (프레임 단위로만 알 수 있다).
사용: python resolution.py IMG_1212.mov → fig/resolution.png, resolution.csv
"""
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from ball_measure import G, PX_PER_M, blobs, group_drops, impacts, FLOOR_Y_MIN

HERE = Path(__file__).resolve().parent
SR = 48000
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})


def load48(video):
    """좌·우 채널 따로 (2, N). 1 kHz 고역 통과로 저주파 잡음 제거."""
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-vn", "-ac", "2",
                          "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = (np.frombuffer(raw, np.int16) / 32768).reshape(-1, 2).T
    return signal.sosfiltfilt(signal.butter(4, 1000, "hp", fs=SR, output="sos"), x, axis=1)


def onset(x, t):
    """봉우리 t 주변 ±5 ms 에서 |x| 가 최대값 30%에 처음 닿는 샘플. 10→90% 상승 시간도 돌려준다."""
    a = int((t - 0.005) * SR); seg = np.abs(x[a:a + int(0.010 * SR)])
    pk = seg.max()
    i30 = np.argmax(seg >= 0.3 * pk); i10 = np.argmax(seg >= 0.1 * pk); i90 = np.argmax(seg >= 0.9 * pk)
    return (a + i30) / SR, (i90 - i10) / SR


def fit_fixed_g(pts, rng, check=None):
    """y = a t^2 + b t + c (a = g/2 고정) RANSAC, 잔차 8 px."""
    a = G * PX_PER_M / 2
    best = None
    for _ in range(3000):
        s = pts[rng.choice(len(pts), 2, replace=False)]
        if s[0, 0] == s[1, 0]: continue
        r = s[:, 2] - a * s[:, 0] ** 2
        b = (r[1] - r[0]) / (s[1, 0] - s[0, 0]); c = r[0] - b * s[0, 0]
        if check and not check(b, c): continue
        inl = pts[np.abs(a * pts[:, 0] ** 2 + b * pts[:, 0] + c - pts[:, 2]) < 8]
        if best is None or len(inl) > len(best): best = inl
    b, c = np.linalg.lstsq(np.c_[best[:, 0], np.ones(len(best))], best[:, 2] - a * best[:, 0] ** 2, rcond=None)[0]
    return a, b, c, best


def video_track(cap, t_a, t_b, rng):
    """t_a 1 s 전부터 t_b 까지 공 후보점 (t, x, y)."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    k0 = int(round((t_a - 1.0) * fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
    fr = []
    for k in range(k0, int(t_b * fps) + 2):
        ok, f = cap.read()
        if not ok: break
        fr.append((k / fps, cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0)))
    return np.array([(fr[k][0], *b) for k in range(2, len(fr)) for b in blobs(fr[k][1], fr[k - 2][1])]), fps


def main(video):
    x = load48(video)
    drops = group_drops(impacts(video))
    drops = [d for d in drops if d[0] < 57.0]
    cap = cv2.VideoCapture(str(video)); rng = np.random.default_rng(0)
    rows = []
    for d in drops:
        t1a, rise1 = onset(x.mean(0), d[0]); t2a, _ = onset(x.mean(0), d[1])
        lr = onset(x[0], d[0])[0] - onset(x[1], d[0])[0]          # 좌·우 마이크 시각 차
        pts, fps = video_track(cap, d[0], d[1], rng)
        post = pts[(pts[:, 0] > d[0]) & (pts[:, 0] < d[0] + 0.12) & (pts[:, 2] > FLOOR_Y_MIN)]
        xb = np.median(post[:, 1])
        col = pts[np.abs(pts[:, 1] - xb) < 40]
        fall = col[col[:, 0] < d[0] + 0.5 / fps]
        up = col[(col[:, 0] > d[0] - 0.5 / fps) & (col[:, 0] < d[1] - 0.5 / fps)]
        af, bf, cf, inf_ = fit_fixed_g(fall, rng)
        au, bu, cu, inu = fit_fixed_g(up, rng, check=lambda b, c: -b / (2 * G * PX_PER_M / 2) > d[0])
        # 교점: (bf - bu) t + (cf - cu) = 0  (a 같음)
        t1v = -(cf - cu) / (bf - bu)
        y_contact = af * t1v ** 2 + bf * t1v + cf
        t_apex = -bu / (2 * au); y_apex = au * t_apex ** 2 + bu * t_apex + cu
        h1v = (y_contact - y_apex) / PX_PER_M
        # 오르는 포물선이 다시 바닥 높이에 오는 시각 = 영상 기준 2번째 충돌
        t2v = 2 * t_apex - t1v
        # 영상만: 가장 낮게 찍힌 프레임
        near = col[(col[:, 0] > d[0] - 0.1) & (col[:, 0] < d[0] + 0.1)]
        t1f = near[np.argmax(near[:, 2]), 0]
        h1a = G * (t2a - t1a) ** 2 / 8
        rows.append(dict(t1_audio=t1a, rise_ms=rise1 * 1e3, lr_ms=lr * 1e3, t1_video_fit=t1v, t1_video_frame=t1f,
                         dt_audio=t2a - t1a, dt_video=t2v - t1v, h1_audio_cm=h1a * 100, h1_video_cm=h1v * 100,
                         n_fall=len(inf_), n_up=len(inu)))
    with (HERE / "resolution.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader()
        w.writerows([{k: round(v, 5) for k, v in r.items()} for r in rows])

    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    off = (R["t1_video_fit"] - R["t1_audio"]) * 1e3
    ok = (R["n_up"] >= 8) & (np.abs(off) < 50)                     # 영상 추적이 성립한 낙하
    dh = R["h1_video_cm"] - R["h1_audio_cm"]
    sig_audio = R["lr_ms"].std()                                   # 같은 충돌을 두 마이크로: 흔들림 = 시각 정밀도
    sig_fit = np.median(np.abs(off[ok])) * 1.4826                  # 강건한 표준편차 (MAD)
    sig_frame = 1e3 / fps / np.sqrt(12)                            # 프레임 양자화
    print(f"오디오: 샘플 간격 {1e3 / SR:.3f} ms, 좌우 마이크 시각 차 {R['lr_ms'].mean():+.3f} ± {sig_audio:.3f} ms")
    print(f"영상 프레임 양자화: 간격 {1e3 / fps:.1f} ms → 표준편차 {sig_frame:.1f} ms")
    print(f"영상 포물선 맞춤 - 오디오 ({ok.sum()}/{len(ok)}번 성립): " + ", ".join(f"{v:+.1f}" for v in off[ok]) + f" ms, MAD 표준편차 {sig_fit:.1f} ms")
    print(f"첫 튐 높이 영상/오디오 비: " + ", ".join(f"{v:.3f}" for v in (R['h1_video_cm'] / R['h1_audio_cm'])[ok]))
    for r in rows:
        print(" ".join(f"{k}={v:.4f}" for k, v in r.items()))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    vals = [1e3 / SR, sig_audio, sig_fit, sig_frame]
    labs = ["오디오\n샘플 간격", "오디오\n충돌 시각", "영상\n포물선 맞춤", "영상\n프레임"]
    ax[0].bar(labs, vals, color=["C0", "C0", "C1", "C3"])
    ax[0].set_yscale("log"); ax[0].set_ylim(0.01, 30)
    ax[0].set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"]); ax[0].minorticks_off()
    for k, v in enumerate(vals): ax[0].text(k, v * 1.15, f"{v:.2g} ms", ha="center", fontsize=10)
    ax[0].set_ylabel("시각 오차 (ms, 로그축)")
    ax[0].set_title("충돌 시각을 얼마나 정확히 아는가", fontsize=11)
    dt = np.linspace(0.2, 0.6, 50)
    for sg, lab, c in [(sig_audio, "오디오", "C0"), (sig_fit, "영상 포물선 맞춤", "C1"), (sig_frame, "영상 프레임", "C3")]:
        ax[1].plot(dt, 100 * 2 * np.sqrt(2) * sg / 1e3 / dt, color=c, lw=2, label=lab)
    ax[1].plot(R["dt_audio"], np.zeros(len(rows)), "k|", ms=12, label="이번 실험의 튐 간격")
    ax[1].set_xlabel("1·2번째 충돌 간격 Δt (s)"); ax[1].set_ylabel("첫 튐 높이 오차 (%)")
    ax[1].set_title("시각 오차가 첫 튐 높이 오차로 (h = gΔt²/8)", fontsize=11); ax[1].legend(fontsize=9)
    ax[1].set_ylim(0, 15)
    ax[2].plot(R["h1_audio_cm"][ok], R["h1_video_cm"][ok], "o", color="C1", label="영상 추적 성립")
    m = [0, R["h1_audio_cm"].max() * 1.1]; ax[2].plot(m, m, "k--", lw=1, label="같음")
    ax[2].set_xlabel("첫 튐 높이, 오디오 (cm)"); ax[2].set_ylabel("첫 튐 높이, 영상 (cm)")
    ax[2].set_title(f"같은 튐을 두 방법으로 (영상이 평균 {np.mean(dh[ok]):+.1f} cm)", fontsize=11); ax[2].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(HERE / "fig" / "resolution.png", dpi=130)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
