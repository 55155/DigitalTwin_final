"""팀 발표 PPT(261207_17H_디지털트윈_PPT) 테마에 맞춘 matplotlib 스타일.

PPT 에서 쓴 색: 제목 띠 진한 빨강 계열(#8D2525, #C00000), 비교 계열 청록(#2E6B7A), 기준선 회색(#BFBFBF),
본문 검정(#292D30), 연한 배경(#F0F3F3). 글꼴 Arial (한글은 맑은 고딕으로 대체).
그래프 관례 (석찬희·김선태 슬라이드): 흰 배경, 옅은 가로 격자, 위·오른쪽 축선 없음, 우리 방법 = 진한 빨강,
비교 대상 = 청록 또는 회색, 범례는 그래프 위쪽 가운데 테두리 없이.
사용: import ppt_theme; ppt_theme.apply(); ... ppt_theme.save(fig, path)
"""
import matplotlib
import matplotlib.pyplot as plt

OURS = "#8D2525"        # 우리 방법 (진한 빨강)
OURS_LIGHT = "#C03232"
REF = "#2E6B7A"         # 비교 대상 (청록)
BASE = "#BFBFBF"        # 기준선 (회색)
BASE_DARK = "#7F7F7F"
TEXT = "#292D30"
ACCENT = "#C00000"      # 강조 숫자
PANEL = "#F0F3F3"
CYCLE = [OURS, REF, BASE_DARK, "#D99A2B", OURS_LIGHT, BASE]


def apply():
    matplotlib.rcParams.update({
        "font.family": ["Arial", "Malgun Gothic"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": OURS, "axes.titlelocation": "left",
        "axes.labelsize": 11, "axes.labelcolor": TEXT,
        "axes.edgecolor": "#9A9A9A", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E3E3E3", "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
        "xtick.color": TEXT, "ytick.color": TEXT, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 10,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
        "lines.linewidth": 2.0, "lines.markersize": 6,
    })


def legend_top(ax, ncol=3, **kw):
    return ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, **kw)


def bar_labels(ax, bars, fmt="{:.1f}", color=TEXT, size=9):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size, color=color)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
