"""Task 1 공: 영상만 쓴 물성 vs 영상 + 오디오 물성.

같은 낙하 9번(IMG_1212)을 두 방법으로 잰 resolution.csv 와 ball_trials.csv 를 쓴다 (영상 원본 없이 다시 계산 가능).
  영상만     : 놓은 높이 h0 (영상 포물선) + 첫 튐 높이 h1 (영상 30 fps 공 추적, 오르는 포물선 꼭짓점)
  영상+오디오: 놓은 높이 h0 (영상) + h1 = g Δt²/8 (오디오 1·2번째 충돌 간격 Δt)
             + 같은 낙하의 2·3번째 충돌 간격으로 두 번째 반발계수 (낮은 충돌 속도의 e) → e(v)
비교: (1) 반발계수 e 의 시행별 값과 흩어짐, (2) 시각 정밀도가 e 오차로 번지는 양 σe/e = σΔt/Δt,
      (3) 각 e 로 만든 트윈이 12-08 검증 높이(1.07·0.73 m, 오디오로 잰 값)를 얼마나 맞추나 (MuJoCo 선형 접촉: h1 = e² h0).
블록은 오디오 사건 시각을 아직 뽑지 않아 여기서 비교하지 않는다 (원본 영상 필요).
사용: python vision_vs_audio.py → vision_vs_audio.json, fig/vision_vs_audio.png
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ppt_theme  # noqa: E402

G = 9.81
SIGMA_T = {"audio": 0.11e-3, "video_fit": 1.0e-3, "video_frame": 9.6e-3}   # fig/resolution.png 의 시각 오차


def load():
    res = list(csv.DictReader((HERE / "resolution.csv").open()))
    balls = list(csv.DictReader((HERE / "ball_trials.csv").open()))
    b1212 = [b for b in balls if b["video"] == "IMG_1212"]
    rows = []
    for r in res:
        t = float(r["t1_audio"])
        b = min(b1212, key=lambda b: abs(float(b["t_impact"]) - t))
        h0 = float(b["drop_h_m"])
        h1a, h1v = float(r["h1_audio_cm"]) / 100, float(r["h1_video_cm"]) / 100
        rows.append(dict(t=t, h0=h0, h1_audio=h1a, h1_video=h1v, dt_audio=float(r["dt_audio"]),
                         e_audio=np.sqrt(h1a / h0), e_video=np.sqrt(h1v / h0), e_next=float(b["e_next"])))
    val = [dict(h0=float(b["drop_h_m"]), h1=float(b["bounce1_h_m"]), video=b["video"])
           for b in balls if b["video"] in ("IMG_1220", "IMG_1221")]
    return rows, val


def main():
    rows, val = load()
    ok = [r for r in rows if r["e_video"] < 1.0]                # 영상 추적이 다른 물체를 잡은 시행(e > 1)은 뺀다
    bad = [r for r in rows if r["e_video"] >= 1.0]
    e_a = np.array([r["e_audio"] for r in ok])
    e_v = np.array([r["e_video"] for r in ok])
    out = dict(n_drops=len(rows), video_tracking_failures=len(bad),
               e_audio=dict(mean=e_a.mean(), std=e_a.std(ddof=1)), e_video=dict(mean=e_v.mean(), std=e_v.std(ddof=1)),
               e_diff_video_minus_audio=dict(mean=(e_v - e_a).mean(), std=(e_v - e_a).std(ddof=1)))
    dt = np.array([r["dt_audio"] for r in rows])
    out["timing_to_e_rel_error_pct"] = {k: float(100 * s / dt.mean()) for k, s in SIGMA_T.items()}

    # 트윈 검증: 각 센서의 평균 e 하나로 12-08 검증 낙하를 예측
    verr = {}
    for name, e in (("video", e_v.mean()), ("audio", e_a.mean())):
        err = np.array([e ** 2 * v["h0"] - v["h1"] for v in val]) * 100
        verr[name] = dict(e=float(e), abs_err_cm_mean=float(np.abs(err).mean()), abs_err_cm_std=float(np.abs(err).std()),
                          signed_cm_mean=float(err.mean()))
    out["validation_1208"] = verr
    # e(v): 첫 충돌과 두 번째 충돌의 반발계수 (오디오만 가능)
    v1 = np.array([np.sqrt(2 * G * r["h0"]) for r in rows])
    v2 = np.array([r["e_audio"] for r in rows]) * v1
    out["e_of_v"] = dict(first=dict(v_mean=float(v1.mean()), e_mean=float(e_a.mean())),
                         second=dict(v_mean=float(v2.mean()), e_mean=float(np.mean([r["e_next"] for r in rows]))))
    (HERE / "vision_vs_audio.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    import matplotlib.pyplot as plt
    ppt_theme.apply()
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axs[0]
    srt = sorted(rows, key=lambda r: -r["h0"])
    x = np.arange(len(srt))
    TOP = 0.62
    good = [i for i, r in enumerate(srt) if r["e_video"] < 1.0]
    ax.plot(x[good], [srt[i]["e_video"] for i in good], "o", color=ppt_theme.REF, label="Video only")
    ax.plot(x, [r["e_audio"] for r in srt], "D", color=ppt_theme.OURS, label="Video + audio")
    for i, r in enumerate(srt):
        if r["e_video"] >= 1.0:
            ax.plot(i, TOP - 0.01, "^", color=ppt_theme.REF, ms=9)
            ax.annotate(f"video tracking failed\n(e = {r['e_video']:.1f})", (i, TOP - 0.01), xytext=(-8, -30),
                        textcoords="offset points", ha="right", fontsize=9, color=ppt_theme.REF)
    ax.set_ylim(0.40, TOP)
    ax.set_xticks(x, [f"{r['h0'] * 100:.0f}" for r in srt])
    ax.set_xlabel("Drop height (cm)")
    ax.set_ylabel("Restitution e")
    ax.set_title("Restitution per drop (same 9 drops)", pad=10)
    ax.legend(loc="lower left", ncol=2)

    ax = axs[1]
    names = ["Video\nframe", "Video\nparabola fit", "Audio\nonset"]
    vals = [out["timing_to_e_rel_error_pct"][k] for k in ("video_frame", "video_fit", "audio")]
    bars = ax.bar(names, vals, color=[ppt_theme.BASE, ppt_theme.REF, ppt_theme.OURS], width=0.6)
    ppt_theme.bar_labels(ax, bars, fmt="{:.2f}")
    ax.set_yscale("log")
    ax.set_ylabel("Error in e from timing (%)")
    ax.set_title("Timing precision → restitution error", pad=10)

    ax = axs[2]
    ax.plot(v1, [r["e_audio"] for r in rows], "D", color=ppt_theme.OURS, label="1st impact (audio)")
    ax.plot(v2, [r["e_next"] for r in rows], "s", color=ppt_theme.OURS_LIGHT, mfc="white", label="2nd impact (audio only)")
    ax.plot(v1[[r["e_video"] < 1 for r in rows]], e_v, "o", color=ppt_theme.REF, label="1st impact (video)")
    ax.set_xlabel("Impact speed (m/s)")
    ax.set_ylabel("Restitution e")
    ax.set_ylim(0.38, 0.6)
    ax.set_title("Speed-dependent restitution e(v)", pad=10)
    ax.legend(loc="upper right", ncol=1)
    ppt_theme.save(fig, HERE / "fig" / "vision_vs_audio.png")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
