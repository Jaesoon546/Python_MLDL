"""뉴욕시 311 민원 데이터(services.csv) 분석 — 불평 종류(Complaint Type) × 자치구(Borough)

과제 문제
  1) 불평의 종류(중복 없이)와 종류별 개수
  2) 불평 상위 10개 (sort_values)
  3) 상위 10개 막대그래프
  4) 거주지(자치구)별 불평 개수
  5) 거주지 × 불평 교차표
  6) 불평 종류별 개수의 분포 KDE (seaborn)
  7) 소음 불평(Noise - Street/Sidewalk)이 많은 지역
  9) 소음 불평이 전체 불평에서 차지하는 비율   (과제지에 8번이 없어 번호는 과제지를 따름)

실행
  Colab : DATA_PATH를 Drive 경로로 두고 셀마다 실행
  로컬  : python services_311_analysis.py [CSV 경로]   (그림은 figures/ 폴더에도 저장)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 설정 ───────────────────────────────────────────────────────────────
DATA_PATH = "/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/services.csv"
FIG_DIR = "figures"

COMPLAINT_COL = "Complaint Type"
BOROUGH_COL = "Borough"
NOISE_TYPE = "Noise - Street/Sidewalk"
UNKNOWN_BOROUGH = "Unspecified"          # 자치구 미기재 표시값
TOP_N = 10


# ── 1. 데이터 로딩 ──────────────────────────────────────────────────────
def load_complaints(path):
    """과제에 필요한 2개 열(불평 종류, 자치구)만 읽는다.

    - usecols: 52열 중 2열만 읽어 메모리를 약 267 MB → 수 MB로 줄인다.
      혼합 타입 경고(DtypeWarning)가 나던 Incident Zip 열을 읽지 않으므로 dtype 지정도 필요 없다.
    - 고유값이 적은 Complaint Type(165종)·Borough(6종)는 category로 바꿔 메모리를 줄인다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")

    needed = [COMPLAINT_COL, BOROUGH_COL]
    try:
        df = pd.read_csv(path, usecols=needed)
    except ValueError as e:              # usecols의 열이 파일에 없을 때
        raise ValueError(f"필요한 열 {needed}이 파일에 없습니다: {e}") from e

    if df.empty:
        raise ValueError("데이터가 비어 있습니다.")

    df[COMPLAINT_COL] = df[COMPLAINT_COL].str.strip().astype("category")
    df[BOROUGH_COL] = df[BOROUGH_COL].str.strip().astype("category")
    return df


# ── 문제 1, 2 ──────────────────────────────────────────────────────────
def complaint_counts(df):
    """문제 1: 불평 종류(중복 없이)와 종류별 개수. value_counts = 해시 집계 O(n)."""
    counts = df[COMPLAINT_COL].value_counts()
    kinds = counts.index.tolist()        # 중복 없는 종류 목록 (개수 많은 순)
    return kinds, counts


def top_n_complaints(counts, n=TOP_N):
    """문제 2: 상위 n개. sort_values O(k log k), k = 종류 수(165)."""
    if n <= 0:
        raise ValueError("n은 1 이상이어야 합니다.")
    return counts.sort_values(ascending=False).head(n)


# ── 문제 3 ─────────────────────────────────────────────────────────────
def plot_top_n(top, save_dir=None):
    """문제 3: 상위 n개 가로 막대그래프 (이름이 길어 가로 막대가 읽기 쉽다)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    data = top.sort_values()             # 1위가 맨 위에 오도록
    ax.barh(data.index.astype(str), data.values, color="steelblue")
    ax.bar_label(ax.containers[0], fmt="{:,.0f}", padding=3)
    ax.set_title(f"불평 상위 {len(top)}개 (전체 {top.sum():,}건)")
    ax.set_xlabel("건수")
    ax.margins(x=0.12)
    fig.tight_layout()
    _save_and_show(fig, save_dir, "q3_top10_bar.png")


# ── 문제 4, 5 ──────────────────────────────────────────────────────────
def borough_counts(df):
    """문제 4: 자치구별 불평 개수."""
    return df[BOROUGH_COL].value_counts()


def borough_complaint_crosstab(df, top_index=None):
    """문제 5: 자치구 × 불평 교차표. top_index를 주면 그 불평만 행으로 남긴다."""
    table = pd.crosstab(df[COMPLAINT_COL], df[BOROUGH_COL])
    if top_index is not None:
        table = table.loc[top_index]
    return table


# ── 문제 6 ─────────────────────────────────────────────────────────────
def plot_count_kde(counts, save_dir=None):
    """문제 6: 종류별 개수의 분포 KDE.

    개수가 1~14,200건으로 크게 치우쳐 있어(왜도 약 4.7) 원래 척도와 log10 척도를 함께 그린다.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.kdeplot(x=counts.values, fill=True, cut=0, ax=axes[0])
    axes[0].set_title("불평 종류별 건수 분포")
    axes[0].set_xlabel("건수")
    sns.kdeplot(x=np.log10(counts.values), fill=True, ax=axes[1])
    axes[1].set_title("불평 종류별 건수 분포 (log10)")
    axes[1].set_xlabel("log10(건수)   1 = 10건, 2 = 100건, 3 = 1,000건")
    fig.tight_layout()
    _save_and_show(fig, save_dir, "q6_count_kde.png")


# ── 문제 7, 9 ──────────────────────────────────────────────────────────
def noise_by_borough(df, noise_type=NOISE_TYPE):
    """문제 7: 소음 불평 건수와, 자치구 전체 불평 대비 비율(%)을 함께 돌려준다.

    건수만 보면 민원이 많은 구가 유리하므로 비율로도 비교한다.
    """
    is_noise = df[COMPLAINT_COL] == noise_type
    if not is_noise.any():
        raise ValueError(f"'{noise_type}' 불평이 데이터에 없습니다.")
    result = pd.DataFrame({
        "소음건수": df.loc[is_noise, BOROUGH_COL].value_counts(),
        "전체건수": df[BOROUGH_COL].value_counts(),
    })
    result["소음비율(%)"] = (result["소음건수"] / result["전체건수"] * 100).round(2)
    return result.sort_values("소음건수", ascending=False)


def noise_ratio(df, noise_type=NOISE_TYPE):
    """문제 9: 소음 불평 비율(%). 해당 종류만 / 'Noise'가 들어간 모든 종류를 함께 계산."""
    complaints = df[COMPLAINT_COL].astype(str)
    exact = (complaints == noise_type).mean() * 100
    all_noise = complaints.str.contains("noise", case=False).mean() * 100
    return round(exact, 2), round(all_noise, 2)


# ── 공통 ───────────────────────────────────────────────────────────────
def _save_and_show(fig, save_dir, name):
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, name), dpi=120, bbox_inches="tight")
    plt.show()


def setup_korean_font():
    """Colab 나눔고딕이 있으면 등록 (없으면 기본 글꼴, 한글이 네모로 보일 수 있음)."""
    import matplotlib.font_manager as fm
    font = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
    if os.path.exists(font):
        fm.fontManager.ttflist.insert(0, fm.FontEntry(fname=font, name="NanumGothic"))
        plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False


def main(path=DATA_PATH, save_dir=FIG_DIR):
    setup_korean_font()
    t0 = time.perf_counter()
    try:
        df = load_complaints(path)
    except (FileNotFoundError, ValueError) as e:
        print("[오류]", e)
        return None
    print(f"로딩: {len(df):,}건, {time.perf_counter() - t0:.2f}초, "
          f"메모리 {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    kinds, counts = complaint_counts(df)
    print(f"\n[문제 1] 불평 종류 {len(kinds)}가지")
    print(counts.to_string())

    top = top_n_complaints(counts)
    print(f"\n[문제 2] 상위 {TOP_N}개 (전체의 {top.sum() / counts.sum() * 100:.1f}%)")
    print(top.to_string())

    print("\n[문제 3] 막대그래프")
    plot_top_n(top, save_dir)

    print("\n[문제 4] 자치구별 불평 수")
    print(borough_counts(df).to_string())

    table = borough_complaint_crosstab(df)
    print(f"\n[문제 5] 교차표 크기 {table.shape} (불평 × 자치구) — 상위 {TOP_N}개만 표시")
    print(borough_complaint_crosstab(df, top.index).to_string())

    print("\n[문제 6] 불평 종류별 건수 분포 KDE")
    print(counts.describe().round(1).to_string())
    print("왜도:", round(counts.skew(), 2))
    plot_count_kde(counts, save_dir)

    print(f"\n[문제 7] '{NOISE_TYPE}' 자치구별")
    print(noise_by_borough(df).to_string())

    exact, all_noise = noise_ratio(df)
    print(f"\n[문제 9] '{NOISE_TYPE}' 비율: {exact}%   /   'Noise' 포함 전체: {all_noise}%")
    print(f"\n총 실행 시간: {time.perf_counter() - t0:.2f}초")
    return df


def resolve_path(argv):
    """명령행 인자 중 .csv 경로만 골라 쓴다.
    Colab/Jupyter에서는 커널이 '-f kernel.json' 같은 인자를 넘기므로,
    '-'로 시작하는 옵션과 .csv가 아닌 인자는 무시하고 기본 경로를 쓴다."""
    for arg in argv[1:]:
        if not arg.startswith("-") and arg.lower().endswith(".csv"):
            return arg
    return DATA_PATH


if __name__ == "__main__":
    main(resolve_path(sys.argv))
