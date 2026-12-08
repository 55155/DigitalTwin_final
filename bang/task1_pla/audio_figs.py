"""공 낙하·블록 미끄럼 한 번씩의 오디오 파형 (원본 / 잡음 제거 / 스펙트로그램).

잡음 제거: 같은 영상에서 가장 조용한 1.5 s 구간의 스펙트럼을 잡음으로 보고 빼낸다 (spectral subtraction).
에어컨 같은 저주파 웅웅거림과 시계 같은 고정 잡음이 빠지고, 충돌처럼 짧고 큰 소리는 남는다.
사용: python audio_figs.py <영상 폴더>  → fig/audio_ball.png, fig/audio_block.png
"""
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
SR = 48000
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})


def load(video):
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16) / 32768


def quietest(x, skip, win_s=1.5):
    """가장 조용한 구간. skip=(t0, t1) 그림 구간과 겹치는 창은 고르지 않는다."""
    hop = SR // 100
    e = (x[: len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1)
    w = int(win_s * 100)
    c = np.convolve(e, np.ones(w), "valid")
    s0, s1 = int(skip[0] * 100), int(skip[1] * 100)
    c[max(0, s0 - w):s1] = np.inf
    i = int(np.argmin(c))
    return i * hop, (i + w) * hop


def denoise(x, noise, alpha=2.0, floor=0.05):
    kw = dict(fs=SR, nperseg=1024, noverlap=768)
    _, _, N = signal.stft(noise, **kw)
    prof = np.abs(N).mean(1, keepdims=True)
    _, _, X = signal.stft(x, **kw)
    mag = np.maximum(np.abs(X) - alpha * prof, floor * np.abs(X))
    _, y = signal.istft(mag * np.exp(1j * np.angle(X)), **kw)
    return y[: len(x)]


def figure(video, t0, t1, events, title, out):
    x = load(video)
    q0, q1 = quietest(x, (t0, t1))
    y = denoise(x, x[q0:q1])
    a, b = int(t0 * SR), int(t1 * SR)
    t = np.arange(a, b) / SR
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1.2]))
    lim = np.abs(x[a:b]).max() * 1.05
    ax[0].plot(t, x[a:b], lw=0.4, color="0.4"); ax[0].set_ylabel("원본")
    ax[1].plot(t, y[a:b], lw=0.4, color="C0"); ax[1].set_ylabel("잡음 제거")
    for k in (0, 1): ax[k].set_ylim(-lim, lim)
    f, tt, S = signal.spectrogram(y[a:b], fs=SR, nperseg=512, noverlap=448)
    ax[2].pcolormesh(tt + t0, f / 1000, 10 * np.log10(S + 1e-14), shading="auto", cmap="magma", vmin=-130, vmax=-60)
    ax[2].set_ylabel("주파수 (kHz)"); ax[2].set_ylim(0, 16); ax[2].set_xlabel("영상 시각 (s)")
    for te, lab, col in events:
        for k in range(3): ax[k].axvline(te, color=col, lw=1, ls="--", alpha=0.8)
        ax[0].text(te, lim * 0.92, " " + lab, color=col, fontsize=9, va="top")
    snr_raw = 10 * np.log10((x[a:b] ** 2).max() / (x[q0:q1] ** 2).mean())
    resid = denoise(x[q0:q1], x[q0:q1])
    ax[0].set_title(f"{title}   (잡음 구간 {q0 / SR:.1f}–{q1 / SR:.1f} s, 잡음 세기 "
                    f"{10 * np.log10((x[q0:q1] ** 2).mean()):.0f} → {10 * np.log10((resid ** 2).mean()):.0f} dB)")
    fig.tight_layout(); fig.savefig(HERE / "fig" / out, dpi=130); plt.close(fig)
    print(out, f"peak/noise {snr_raw:.0f} dB")


def main(vdir):
    vdir = Path(vdir)
    # 공: 4.31 s 손을 놓음(영상 포물선 꼭짓점), 이후 충돌은 오디오 봉우리
    figure(vdir / "IMG_1212.mov", 4.1, 6.4,
           [(4.313, "손을 놓음 (영상)", "g"), (4.844, "1번째 충돌", "r"), (5.356, "2번째", "r"),
            (5.616, "3번째", "r"), (5.742, "4번째", "r")],
           "공 낙하 (IMG_1212, 놓은 높이 138 cm)", "audio_ball.png")
    # 블록: 309 mm (IMG_1207). 출발·경사판 끝·정지 시각은 영상 프레임
    figure(vdir / "IMG_1207.mov", 4.9, 7.4,
           [(5.233, "출발 (영상)", "g"), (6.00, "경사판 끝 통과 (영상)", "m"), (6.80, "정지 (영상)", "b")],
           "블록 미끄럼 (IMG_1207, 책 높이 309 mm)", "audio_block.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\simuser\Downloads")
