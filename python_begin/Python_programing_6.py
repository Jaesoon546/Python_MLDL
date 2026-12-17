# 2026-12-15 Python 머신러닝·딥러닝 6일차 — 시계열 데이터 전처리 (Time Series Preprocessing)
# Drive의 Colab 노트북 06_timeseries_preprocessing.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, %magic)은 주석으로 바꿨어요.
# DB 접속 정보(계정·서버 주소·DB 이름)는 공개 저장소용으로 자리표시자로 바꿨어요. 비밀번호는 getpass로 입력받아요.
#
# 흐름: 시간 다루기(time·datetime·pytz·np.datetime64) → 시간 인덱스(date_range·freq·BDay)
#       → 리샘플링(resample·ohlc)·보간(interpolate)·ffill → shift·diff·이동평균(rolling·EWM)·볼린저 밴드
#       → 정상성(ADF·KPSS)·차분 → 주가 데이터(yfinance·FinanceDataReader·mplfinance)·DB 저장(to_sql)
#       → 분해(seasonal_decompose)·Durbin-Watson → 맥주 생산량 지수평활(SES·Holt)


# %% [markdown]
# # 20261215 박재순 AI파이썬 6일차

# %%
# 한글 폰트 설치·등록 → 테마 설정 (Colab 런타임을 새로 시작할 때마다 실행)
# !apt-get update -qq
# !apt-get install fonts-nanum* -qq

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

fe = fm.FontEntry(fname='/usr/share/fonts/truetype/nanum/NanumGothic.ttf', name='NanumGothic')
fm.fontManager.ttflist.insert(0, fe)          # 1) 폰트 등록

sns.set_theme(style="whitegrid", font_scale=1.4,       # 2) 테마 + 한글 설정
              rc={"font.family": "NanumGothic", "axes.unicode_minus": False})

# %%
import time
x = time.time()
print("Timestamp:",x)

# %%
import datetime as dt
import pandas as pd

dt.datetime.fromtimestamp(x)                                 # 2026-12-15 10:14:31  (실행 컴퓨터의 시간대)
dt.datetime.fromtimestamp(x, dt.timezone.utc)                # 2026-12-15 01:14:31+00:00
pd.to_datetime(x, unit='s')                                  # 2026-12-15 01:14:31  (UTC, 시간대 표시 없음)
pd.to_datetime(x, unit='s', utc=True).tz_convert('Asia/Seoul')   # 2026-12-15 10:14:31+09:00

# %%
# pandas의 시간
import pandas as pd
import numpy as np

dt_index = pd.date_range("2025-01-01", periods=5, freq="D")
pr_index = pd.period_range("2025-01", periods=4, freq="M")
td_index = pd.to_timedelta([0,1,2], unit="D")

print("DatetimeIndex:", dt_index)
print("PeriodIndex:", pr_index)
print("TimedeltaIndex:", td_index)

# %%
# 시점 + 길이 = 시점, 시점 − 시점 = 길이예요. 숫자의 "위치 + 거리 = 위치"와 같은 관계
dt_index[:3] + td_index     # 시점 + 길이 = 시점 → ['2025-01-01', '2025-01-03', '2025-01-05']
pr_index[0].start_time      # 2025-01-01 00:00:00
pr_index[0].end_time        # 2025-01-31 23:59:59.999999   ← 구간이라 시작과 끝이 있음
pr_index[1].days_in_month   # 28 (2025년 2월)
pr_index + 1                # ['2025-02', ..., '2025-05']  ← 한 칸 = 한 달
dt_index.to_period('M')     # 5개 날짜가 모두 '2025-01'로 → 3부의 월별 묶기
pr_index.to_timestamp()     # 각 달의 첫날 시점, freq='MS'(월초)
td_index.total_seconds()    # [0, 86400, 172800]

# %%
import pytz # timezone
from datetime import datetime, timezone, timedelta
naive_datetime = datetime(2025, 2,25, 10,0,0)
tz_seoul = timezone(timedelta(hours=9))

aware_datetime = pytz.utc.localize(naive_datetime).astimezone(tz_seoul)
aware_datetime

# %%
pytz.timezone('Asia/Seoul').localize(naive_datetime).astimezone(pytz.utc)       # 2025-02-25 10:00:00+09:00
# 2025-02-25 01:00:00+00:00

# %%
now = np.datetime64('now') # pandas 시간
print(now)

# %%
now.astype('datetime64[D]')   # 2026-12-15   (일까지만)
now.astype('datetime64[M]')   # 2026-12      (월 → pandas의 Period와 비슷한 느낌)
now.astype('datetime64[Y]')   # 2026
now.astype(int)               # 1797297592   ← 에포크부터의 초 = time.time()의 정수 부분
np.datetime64('2025-02-25') - np.datetime64('2025-01-01')    # 55 days (timedelta64)
now + np.timedelta64(9, 'h')                                 # 2026-12-15T10:19:52 (한국 시각, 단 표시는 naive)
np.arange('2025-01', '2025-04', dtype='datetime64[M]')       # ['2025-01' '2025-02' '2025-03']

# %%
tm = pd.Timestamp(year=2024, month=7, day = 5, hour = 12)
tm.day_of_week # 일주일의 요일 월 0 ~ 일 6

# %%
tm.day_of_year     # 187  (1월 1일부터 187번째 날)
tm.quarter         # 3    (7~9월 = 3분기)
tm.isocalendar()   # (2024, 27주, 5)
tm.is_leap_year    # True (2024년은 윤년)
tm.days_in_month   # 31

# %%
#시계열에서 쓰는 곳: 계절성 특징 만들기
s = pd.Series(pd.date_range('2024-07-01', periods=7))   # 월~일
print(s.dt.dayofweek)          # [0, 1, 2, 3, 4, 5, 6]
print(s.dt.dayofweek >= 5)     # 주말 여부 → [F, F, F, F, F, True, True]

# %%
date_index = pd.date_range("2015-07-03", "2015-07-10")
data = pd.Series(range(1,9), index = date_index)
data

# %%
data['2015-07-04':'2015-07-05']

# %%
data['2015-07']

# %%
data['2015']

# %%
data['2015-07-05']                 # 3      ← 문자열로 바로 선택
data['2015-07-05':'2015-07-07']    # 3, 4, 5  (끝 포함, 3부 loc 슬라이스와 같음)
data['2015-07'].sum()              # 36     ← 7월 전체 (부분 문자열 선택)
data.index.day_name()              # 7/3은 금요일 … 7/10도 금요일

# %% [markdown]
# freq	뜻	결과
# - 'D'	하루	앞 셀
# - 'h'	시간 (옛 'H')	7/3 00:00, 01:00, 02:00
# - 'W'	주 (일요일 기준, W-SUN)	7/5, 7/12, 7/19
# - 'ME'	월말 (옛 'M')	7/31, 8/31, 9/30
# - 'MS'	월초	8/1, 9/1, 10/1 (7/1은 이미 지남)
# - 'BME'	영업일 기준 월말 (옛 'BM')	말일이 주말이면 그 전 금요일
# - 'QE'	분기말 (옛 'Q')	9/30, 12/31, 3/31
# - 'YE'	연말 (옛 'Y', 'A')	2015-12-31, 2016-12-31

# %%
pd.date_range('2015-07-03', periods=8, freq='M') # 말일 기준

# %%
from pandas.tseries.offsets import BDay
pd.date_range('2015-07-01', periods=10, freq=BDay()) # 토, 일 제외

# %%
from pandas.tseries.offsets import CustomBusinessDay

# 2025년 10월 추석 연휴 + 개천절 + 한글날을 직접 지정
kr = CustomBusinessDay(holidays=['2025-10-03', '2025-10-06', '2025-10-07', '2025-10-08', '2025-10-09'])
pd.date_range('2025-09-30', periods=5, freq=kr)
# ['2025-09-30', '2025-10-01', '2025-10-02', '2025-10-10', '2025-10-13']   ← 연휴를 통째로 건너뜀

# %%
idx = pd.date_range('2018-01-01', periods=5, freq='h')
ts = pd.Series(range(len(idx)), index=idx)
ts

# %%
ts.resample('2h').mean()

# %% [markdown]
# 업샘플 채우기 방법 비교 (00시 0, 01시 10, 03시 40인 데이터로 확인했어요)
#
# 방법	30분 간격으로 늘린 결과	가정	쓰는 곳
# - asfreq()	0, NaN, 10, NaN, NaN, NaN, 40	채우지 않음	결측 확인
# - ffill()	0, 0, 10, 10, 10, 10, 40	다음 측정까지 값이 유지됨 (계단)	가격·설정값·상태, 예측용 특징
# - interpolate()	0, 5, 10, 17.5, 25, 32.5, 40	직선으로 변함	온도·체중처럼 연속적으로 변하는 값, 시각화

# %%
ts.resample('5min').interpolate(method='linear') # 선형보간으로 채우기

# %% [markdown]
# 방법	00:00 ~ 01:05	경계
# - ffill()	0이 12칸(00:00~00:55), 그다음 1	다음 측정 직전까지 앞 값을 유지
# - interpolate('nearest')	0이 7칸(00:00~00:30), 그다음 1	중간 지점에서 바뀜
# - resample('5min').nearest()	0이 6칸(00:00~00:25), 그다음 1	중간 지점에서 바뀜

# %%
ts.resample('5min').interpolate(method='nearest')

# %%
ts.resample('5min').interpolate(method='spline', order=3) # 비선형 보간

# %%
ts.resample('5min').ffill() # forward

# %%
rng = pd.date_range('2014-01-01', periods=120, freq="min") # 분단위
ts = pd.Series(np.arange(120), index=rng)
print(ts)

# %%
print(ts.resample('5min').ohlc()) # open, high, low, close

# %%
ts.resample('5min').agg(['first', 'max', 'min', 'last'])

# %%
print(ts.groupby(lambda x : x.month).mean())

# %%
print(ts.groupby(lambda x: x.weekday()).mean())

# %%
np.random.seed(0)
ts = pd.Series(np.random.randn(4), index = pd.date_range(
    "2019-01-01", periods=4, freq="ME"))
ts

# %%
ts.shift(-1)

# %% [markdown]
# - 누수주의
# - "과거로 미래를 예측하는" 지도학습 표.
# - AR(1) 모델이 바로 "이번 달 값으로 다음 달 값을 예측"
# -  입력 특징에는 shift(양수), rolling, ffill처럼 과거만 쓰는 것을 쓰고, 음수 shift는 y에만

# %%
df = pd.DataFrame({'이번달': ts,
                   '지난달': ts.shift(1),     # 입력 X (과거 정보)
                   '다음달': ts.shift(-1)})   # 정답 y (맞혀야 할 미래)
df = df.dropna()   # 양 끝의 NaN 행 제거 → 2월, 3월 두 행만 남음
df

# %% [markdown]
# 1) 증분: 다음 달 − 이번 달
# - 2019-01-31   -1.363895     ← 0.400 − 1.764
# - 2019-02-28    0.578581     ← 0.979 − 0.400
# - 2019-03-31    1.262155     ← 2.241 − 0.979
# - 2019-04-30         NaN
#
# 2) 증분율: (다음 달 − 이번 달) / 이번 달
# - 2019-01-31   -0.773160     ← −1.364 / 1.764 → 77% 감소
# - 2019-02-28    1.445884     ← 0.579 / 0.400 → 145% 증가
# - 2019-03-31    1.289574
# - 2019-04-30         NaN

# %%
ts.shift(-1) - ts        # 증분
(ts.shift(-1) - ts) / ts # 증분율

# %% [markdown]
# 코드	결과	창 위치
# - rolling(3).mean() (5부 기본)	NaN, NaN, 3.0, 5.67, 8.33, 13.0	자신 + 과거 2개 (오른쪽 끝 정렬)
# - rolling(3, center=True).mean() (이 셀)	NaN, 3.0, 5.67, 8.33, 13.0, NaN	과거 1개 + 자신 + 미래 1개

# %%
# 단순 이동 평균
s = pd.Series([2,3,4,10,11,18])
s.rolling(3, center=True).mean()

# %%
# 정상성을 가진 데이터
from statsmodels.tsa.stattools import adfuller
rng = np.random.default_rng(42)
n = 120
idx = pd.date_range("2025-01-01", periods=n , freq="D")

# %%
# ── 정상성(stationarity) 비교: 상수 / AR(1) / 추세 + 랜덤워크 ──
# 약한 정상성 = 1차·2차 모멘트가 시간에 따라 변하지 않음
#   1) 평균이 일정            E[yₜ] = μ               어느 시점이든 평균이 같음 (추세 없음)
#   2) 분산이 일정            Var(yₜ) = σ²            어느 시점이든 출렁임 크기가 같음
#   3) 공분산이 시차에만 의존  Cov(yₜ, yₜ₊ₖ) = γₖ      두 시점의 관계가 간격 k로만 정해지고, 언제인지(t)와는 무관
# (앞 셀에서 rng = np.random.default_rng(42), n = 120, idx = 2025-01-01부터 120일을 만들었음)

# 1) 상수 계열: 120일 내내 25 → 평균·분산이 일정해 정의상 정상이지만, 변동이 없어 분석할 것이 없음
s_const = pd.Series(np.full(n, 25.0), index=idx, name="constant_value")

# 2) AR(1) 정상 계열: yₜ = 0.5·yₜ₋₁ + εₜ
#    |φ| = 0.5 < 1 → 어제의 영향이 매일 절반씩 줄어 평균 0 근처로 되돌아옴 (정상)
#    이론값: 평균 0, 분산 1 / (1 − 0.5²) ≈ 1.33, 자기상관 ρₖ = 0.5ᵏ
ar_vals = np.zeros(n)                       # y₀ = 0에서 시작
eps = rng.normal(0.0, 1.0, size=n)          # 백색잡음 εₜ ~ N(0, 1)  ※ 이 셀을 다시 실행하면 rng 상태가 바뀌어 값이 달라짐
for t in range(1, n):
    ar_vals[t] = 0.5 * ar_vals[t - 1] + eps[t]
s_stat = pd.Series(ar_vals, index=idx, name="stationary_ar1")

# 3) 비정상 계열: 직선 추세 + 랜덤워크 (AR(1)과 같은 eps를 써서 구조 차이만 비교)
#    10.0 + 0.2·t      → 하루 0.2씩 오르는 추세: 평균이 시간에 따라 변함 (조건 1 위반)
#    np.cumsum(eps)    → 잡음 누적 = 랜덤워크: 분산이 t에 비례해 커짐 (조건 2·3 위반, 단위근)
t_grid = np.arange(n, dtype=float)          # 시간 t = 0, 1, …, 119
s_nonstat = pd.Series(10.0 + 0.2 * t_grid + np.cumsum(eps), index=idx, name="nonstationary")

# 세 계열의 평균·표준편차와 ADF 검정
#   ADF 귀무가설: 단위근이 있다(비정상) → p < 0.05면 기각 → 정상
#   ADF 통계량은 더 음수일수록 정상 쪽 (5% 임계값 약 −2.89)
for s in [s_const, s_stat, s_nonstat]:
    std_val = float(s.std())
    print(f"[{s.name:15s}] mean={s.mean():7.3f}, std={std_val:7.3f}", end="")
    if std_val > 1e-12:                     # 실수 오차를 감안해 0 대신 아주 작은 값과 비교
        stat, pval, _, _, _, _ = adfuller(s)   # (통계량, p-값, 시차 수, 관측 수, 임계값, 정보기준) 중 앞의 두 개
        print(f" -> ADF = {stat:7.3f}, p = {pval:.4f}")
    else:
        # 상수를 adfuller에 넣으면 ValueError: Invalid input, x is constant
        print(" -> 분산 0 (상수 계열: ADF·ARMA 등 시계열 모형 적용 불가)")

# 결과 (시드 셀부터 순서대로 실행했을 때)
#   AR(1)       : ADF = −6.145, p ≈ 0      → 정상
#   추세+랜덤워크: ADF = −1.673, p = 0.445  → 비정상
#   비정상 계열을 1차 차분하면 s_nonstat.diff() → ADF = −10.63, p ≈ 0 → 정상 (ARIMA의 d = 1)
#   추세만 빼는 adfuller(s_nonstat, regression='ct')는 p = 0.937로 여전히 비정상 → 랜덤워크가 있어 차분이 필요

# %%
# ── 정상성 시각화: 원래 값 + 이동평균·이동표준편차 / ACF / ADF p-값 ──
import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from statsmodels.graphics.tsaplots import plot_acf

# 한글 폰트 (Colab에서 fonts-nanum을 설치했다면 등록, 없으면 건너뜀)
_font = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
if os.path.exists(_font):
    fm.fontManager.addfont(_font)
    plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False

W = 20   # 이동 창 크기(일)
series = [
    (s_const,                      '상수 25'),
    (s_stat,                       'AR(1) φ=0.5 (정상)'),
    (s_nonstat,                    '추세 + 랜덤워크 (비정상)'),
    (s_nonstat.diff().dropna(),    '비정상 1차 차분 diff()'),
]

def adf_text(s):
    if s.std() < 1e-12:
        return '분산 0 → ADF 불가'
    stat, p = adfuller(s)[:2]
    return f'ADF={stat:.2f}, p={p:.4f} → ' + ('정상' if p < 0.05 else '비정상')

fig, axes = plt.subplots(len(series), 2, figsize=(14, 13),
                         gridspec_kw={'width_ratios': [2.2, 1]})
for row, (s, title) in enumerate(series):
    ax, ax_acf = axes[row]
    roll_m = s.rolling(W).mean()
    roll_s = s.rolling(W).std()
    ax.plot(s.index, s, color='lightgray', lw=1, label='원래 값')
    ax.plot(roll_m.index, roll_m, color='tab:blue', lw=2, label=f'이동평균({W}일)')
    ax.fill_between(roll_m.index, roll_m - roll_s, roll_m + roll_s,
                    color='tab:blue', alpha=0.15, label='±이동표준편차')
    ax.axhline(s.mean(), color='tab:red', ls='--', lw=1, label='전체 평균')
    ax.set_title(f'{title}   |   {adf_text(s)}', fontsize=11, loc='left')
    if row == 0:
        ax.legend(loc='upper left', fontsize=9, ncol=4)

    # ACF: 정상이면 빠르게 0으로, 비정상이면 천천히 줄어듦
    if s.std() < 1e-12:
        ax_acf.text(0.5, 0.5, '변동이 없어\nACF 정의 안 됨', ha='center', va='center', fontsize=11)
        ax_acf.set_xticks([]); ax_acf.set_yticks([])
        ax_acf.set_title('ACF', fontsize=11)
    else:
        plot_acf(s, lags=30, ax=ax_acf, title='ACF (30일)')
        ax_acf.set_ylim(-0.5, 1.1)

fig.suptitle('정상성 비교: 평균(파란 선)·분산(파란 띠)이 시간에 따라 일정한가?', fontsize=14)
fig.tight_layout()
plt.show()

# 숫자로도 확인: 앞 60일 vs 뒤 60일
print(f"{'계열':<24}{'앞 60일 평균':>12}{'뒤 60일 평균':>12}{'앞 표준편차':>11}{'뒤 표준편차':>11}")
for s, title in series[1:]:
    h = len(s) // 2
    print(f"{title:<24}{s[:h].mean():12.2f}{s[h:].mean():12.2f}{s[:h].std():11.2f}{s[h:].std():11.2f}")

# %%
# ── 1차 차분: 원래 계열(추세선 포함)과 차분 계열 비교 ──
# diff()는 yₜ − yₜ₋₁ = s - s.shift(1) (shift한 뒤 빼는 차분 연산)
#   추세 10 + 0.2·t  → 차분하면 상수 0.2 (추세 제거)
#   랜덤워크 Σε      → 차분하면 εₜ (누적된 분산 제거)
#   → 차분 계열 = 0.2 + εₜ : 평균 0.2 근처에서 출렁이는 정상 계열
s_diff = s_nonstat.diff().dropna()          # 첫 값은 이전 값이 없어 NaN → 제거 (120 → 119개)

# 추세선
true_trend = 10.0 + 0.2 * t_grid                       # 데이터를 만들 때 넣은 참 추세
slope, intercept = np.polyfit(t_grid, s_nonstat.values, 1)   # 최소제곱 직선 (2부 polyfit)
fit_trend = intercept + slope * t_grid
roll_trend = s_nonstat.rolling(15, center=True).mean() # 중심 이동평균 (지연 없는 추세)

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# 위: 원래 비정상 계열 + 추세선
ax0 = axes[0]
ax0.plot(s_nonstat.index, s_nonstat.values, color="lightgray", lw=1.2, label="원래 계열")
ax0.plot(s_nonstat.index, true_trend, ls="--", color="tab:red", lw=1.5,
         label="참 추세 10 + 0.2·t")
ax0.plot(s_nonstat.index, fit_trend, color="tab:green", lw=2,
         label=f"선형 추세(polyfit) {intercept:.2f} + {slope:.3f}·t")
ax0.plot(roll_trend.index, roll_trend.values, color="tab:blue", lw=2,
         label="이동평균 추세(15일, center)")
ax0.set_title("원래 계열 (추세 + 랜덤워크, 비정상)")
ax0.set_ylabel("Value")
ax0.grid(True)
ax0.legend(loc="upper left")

# 아래: 1차 차분 계열
ax1 = axes[1]
ax1.plot(s_diff.index, s_diff.values, label="1차 차분")
ax1.axhline(0.2, ls="--", lw=1.2, color="tab:red", label="추세 기울기(0.2)")
ax1.axhline(s_diff.mean(), ls=":", lw=1.2, color="black", label=f"차분 평균({s_diff.mean():.3f})")
ax1.set_title("1차 차분 후 계열 (추세·누적 분산 제거 확인)")
ax1.set_xlabel("Date")
ax1.set_ylabel("Diff")
ax1.grid(True)
ax1.legend(loc="upper left")

fig.tight_layout()
plt.show()

stat, pval = adfuller(s_diff)[:2]
print(f"선형 추세: 기울기 {slope:.3f} (참값 0.2), 절편 {intercept:.2f} (참값 10)")
print(f"차분 계열: mean={s_diff.mean():.3f}, std={s_diff.std():.3f}, ADF={stat:.2f}, p={pval:.4f}")

# %%
import warnings
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

def stationarity_report(s: pd.Series, kpss_reg: str = "c") -> dict:
    # ADF: 귀무가설 = 단위근(비정상) → p < 0.05면 정상
    adf_stat, adf_p, _, _, _, _ = adfuller(
        s, regression="c" if kpss_reg == "c" else "ct", result_object=False)   # 튜플 유지 → FutureWarning 없음

    # KPSS: 귀무가설 = 정상 → p < 0.05면 비정상
    # p-값이 표 범위(0.01~0.10)를 벗어나면 InterpolationWarning → 잡아서 '<0.01', '>0.10'으로 표시
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", InterpolationWarning)
        kpss_stat, kpss_p, _, _ = kpss(s, regression=kpss_reg, nlags="auto", result_object=False)
    bound = ""
    if any(issubclass(x.category, InterpolationWarning) for x in w):
        bound = "<" if kpss_p <= 0.01 else ">"

    return {
        "series": s.name,
        "ADF_stat": round(float(adf_stat), 4),
        "ADF_p": round(float(adf_p), 4),
        "KPSS_stat": round(float(kpss_stat), 4),
        "KPSS_p": f"{bound}{kpss_p:.2f}",
    }

# %%
row = [
    stationarity_report(s_nonstat, kpss_reg="c"),
    stationarity_report(s_diff.rename("nonstat_diff"), kpss_reg="c"),
]
print(pd.DataFrame(row).to_string(index=False))

# %%
import yfinance as yf
import pandas as pd

gs_ticker = yf.Ticker("078930.KS")
gs = gs_ticker.history(start = "2018-01-01", end="2020-03-06")
print(gs.head())

# %%
# 종가 5일 이평
ma5 = gs['Close'].rolling(window=5).mean()
ma5.head(10)

# %%
# 문제
# 거래가 없는 데이터를 제거후 나머지만 구하기
gs = gs[gs['Volume'] != 0].copy()
# 구해진 값에 20일 이동평균값을 구하기
gs['MA5']  = gs['Close'].rolling(5).mean()
# 구해진 값에 20일 이동평균값을 구하기
gs['MA20']  = gs['Close'].rolling(20).mean()
# 구해진 값에 60일 이동평균값을 구하기
gs['MA60'] = gs['Close'].rolling(60).mean()
# 구해진 값에 120일 이동평균값을 구하기
gs['MA120'] = gs['Close'].rolling(120).mean()
gs[['Close', 'MA5','MA20', 'MA60','MA120']].plot(figsize=(12, 5))

# %%
# !pip install mplfinance

# %%
import mplfinance as mpf
mpf.plot(gs, type = 'candle', mav = (3,6,9), volume=True)

# %%
mc = mpf.make_marketcolors(up='red', down='blue', inherit=True)   # inherit: 꼬리·테두리·거래량도 같은 색
kr = mpf.make_mpf_style(marketcolors=mc, gridstyle=':')
mpf.plot(gs.loc['2020-01-01':], type='candle', mav=(5, 20), volume=True, style=kr,
         title='GS (078930.KS)')

# %%
# !pip install -U finance-datareader

# %%
import FinanceDataReader as fdr
df = fdr.DataReader('AAPL', '2024/10')

# %%
mpf.plot(df)

# %%
df = fdr.DataReader('USD/KRW', '1995')
mpf.plot(df)

# %%
df_spx = fdr.StockListing('S&P500')
df_spx.head()

# %%
# 30년 장기 흐름: 선 그래프
mpf.plot(df, type='line', title='USD/KRW (1995~)')

# 특정 구간 확대: 캔들 + 이동평균
mpf.plot(df.loc['2008-08':'2009-04'], type='candle', mav=(5, 20), style=kr)   # 금융위기

# %%
hynix = fdr.DataReader('000660', '2020-01-01', '2026-04-30')
hynix.head(10)
fig = plt.figure(figsize=(12,8))
top_axes = plt.subplot2grid((4,4), (0,0), rowspan=3, colspan=4)
bottom_axes = plt.subplot2grid((4,4), (3,0), rowspan=1, colspan=4)
bottom_axes.get_yaxis().get_major_formatter().set_scientific(False)
top_axes.plot(hynix.index, hynix["Close"], label = 'Adjusted Close')
bottom_axes.plot(hynix.index, hynix['Volume'])
plt.tight_layout()
plt.show()

# %%
hynix = fdr.DataReader('000660', '2020-01-01', '2026-04-30')
display(hynix.head(10))

fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                     gridspec_kw={'height_ratios': [3, 1]})   # 위 3 : 아래 1

# 위: 종가 + 이동평균
ax_top.plot(hynix.index, hynix['Close'], label='종가 (Close)')
ax_top.plot(hynix.index, hynix['Close'].rolling(20).mean(), label='MA20')
ax_top.plot(hynix.index, hynix['Close'].rolling(120).mean(), label='MA120')
ax_top.set_title('SK하이닉스 (000660) 종가')
ax_top.set_ylabel('원')
ax_top.yaxis.set_major_formatter('{x:,.0f}')     # 250,000처럼 천 단위 쉼표
ax_top.legend()
ax_top.grid(alpha=0.3)

# 아래: 거래량 막대
ax_bot.bar(hynix.index, hynix['Volume'], width=1.0, color='gray', linewidth=0)
ax_bot.set_ylabel('거래량')
ax_bot.yaxis.set_major_formatter('{x:,.0f}')     # set_scientific(False) 대신 쉼표 형식
ax_bot.grid(alpha=0.3)

fig.tight_layout()
plt.show()

# %%
hynix['EMA20'] = ( # 지수 이동평균
    hynix['Close'].ewm(span=20).mean()
)

# %%
# 볼린저 밴드 (Bollinger Bands)
rolling_mean = hynix['Close'].rolling(20).mean()
rolling_std = hynix['Close'].rolling(20).std()
hynix['Upper'] = rolling_mean + 2*rolling_std # "변동 범위", "가격 밴드"
hynix['Lower'] = rolling_mean - 2*rolling_std

# %%
ax = hynix[['Close', 'EMA20', 'Upper', 'Lower']].loc['2025':].plot(figsize=(12, 5))
ax.fill_between(hynix.loc['2025':].index, hynix.loc['2025':, 'Lower'], hynix.loc['2025':, 'Upper'], alpha=0.15)

# %%
# 가중 이동 평균
idx = pd.date_range("2026-12-01", periods = 12, freq="D")
s = pd.Series(
    [100.0, 102.0, 101.0, 105.0, 106.0, 107.0, 112.0, 115.0, 113.0, 118.0, 120.0, 119.0],
    index = idx,
    name = "value",
)
weights = np.array([1.0, 2.0, 3.0])      # 가중치
norm_weights = weights / weights.sum()   # 가중치 비율 (정규화 사이즈가 1이됨)
# 내적 : 투영, 유사도, 합계
def wma_func(x : np.ndarray) -> float :  # 3개의 데이터
  return float(np.dot(x, norm_weights))  # 매출액 구하듯이 비율별 합계가 만들어짐
df = pd.DataFrame({
    "raw" : s,
    "sma_3" : s.rolling(3).mean(),
    "wma_3" : s.rolling(3).apply(wma_func, raw=True),
    # wma = s.shift(2) * norm_weights[0] + s.shift(1) * norm_weights[1] + s * norm_weights[2]
    })
print(df.round(3))

# %%
# 차분과 acf (auto corelation function) : 충격 영향을 고려
# pacf 는 부분이니까 중간 lag효과는 제외하고 계산

from statsmodels.graphics.tsaplots import plot_acf
np.random.seed(42)
n = 200
t = np.arange(n)
trend = 0.08 * t
seasonal = 2.0 * np.sin(2*np.pi*t/7)
noise = np.random.normal(0, 0.6, size=n)
y = trend + seasonal + noise
idx = pd.date_range("2025-01-01", periods = n, freq="D")
df = pd.DataFrame({"y":y}, index=idx)
df["y_lag1"] = df["y"].shift(1)
df["diff_1"] = df["y"].diff(1)
df["y_lag7"] = df["y"].shift(7)
df["diff_7"] = df["y"].diff(7)

# %%
plt.figure(figsize=(10,4))
plt.plot(df.index, df["y"], marker="o", linestyle="-")
plt.title("원 시계열 (추서 + 주기 + 잡음)")
plt.xlabel("날짜")
plt.ylabel("값")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df.index, df["y"], marker="o", markersize=3, linewidth=0.8, label="원 시계열")
ax.plot(df.index, 0.08 * np.arange(len(df)), "--", label="참 추세 0.08·t")
ax.plot(df.index, df["y"].rolling(7, center=True).mean(), linewidth=2, label="7일 중심 이동평균")
ax.set_title("원 시계열 (추세 + 주기 + 잡음)")
ax.set_xlabel("날짜"); ax.set_ylabel("값")
ax.legend()
plt.show()

# %%
plt.figure(figsize=(8,4))
plot_acf(df["y"].dropna(), lags=30)
plt.title("ACF - 원 시계열 (7일 주기 뚜렷)")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 4))
plot_acf(df["y"].dropna(), lags=30, ax=ax)
ax.set_title("ACF - 원 시계열 (추세 + 7일 주기)")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 4))
plot_acf(df["diff_1"].dropna(), lags=30, ax=ax)
ax.set_title("ACF - 1차 차분 (추세제거)")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(10, 4))
plt.plot(df.index, df['diff_7'], marker="o", linestyle="-")
plt.title("계절 차분 : diff(7) = y[t] - y[t-7] (주기 제거 효과)")
plt.xlabel("날짜")
plt.ylabel("차분 값")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 4))
plot_acf(df["diff_7"].dropna(), lags=30, ax=ax)
ax.set_title("ACF - 7일 차분 (계절성 제거)")
plt.show()

# %%
# !pip install pymysql

# %%
DB_USER, DB_HOST, DB_PORT, DB_NAME = "<user>", "<host>", 3306, "<db>"   # 실제 값은 저장소에 올리지 않음
import pymysql
from sqlalchemy import create_engine
import mplfinance as mpf
from getpass import getpass
pw = getpass("DB 비밀번호:비밀번호")                     # 입력이 화면에 안 보임
# 또는 Colab 왼쪽 🔑에 DB_PASSWORD로 저장 후:
# from google.colab import userdata; pw = userdata.get("DB_PASSWORD")

hynix = fdr.DataReader('000660', '2020-01-01', '2024-12-31')
print(hynix.head())
engine = create_engine(f"mysql+pymysql://{DB_USER}:{pw}@{DB_HOST}:{DB_PORT}/{DB_NAME}")
hynix.to_sql("hynix_stock", con=engine, if_exists="replace", index=True)
engine.dispose()

# %%
from statsmodels.stats.stattools import durbin_watson
g = np.array([1,2,3,1,2,3])
gfg = durbin_watson(g) # 0 ~  4 -> 음의 자기상관 : 4, 양의자기상관성 : 0
print(gfg)

# %%
# 시계열 분석 : 정상성 , 계절성, trend가 있으면 차분으로 정상화
# 계절성을 확인하는 seasonal_decompose (계절성 분해)
from statsmodels.tsa.seasonal import seasonal_decompose
df = pd.read_csv('/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/AirPassengers.csv')
df.head()

# %%
# 0 2 4 # 회귀모델을 사용하면 안되고 시계열 모델 사용
durbin_watson(df['AirPassengers']) # 강한 양의 자기상관

# %%
import statsmodels.api as sm
t = np.arange(len(df))
model = sm.OLS(df['AirPassengers'], sm.add_constant(t)).fit()   # 승객 수 = a + b·시간
durbin_watson(model.resid)    # 0.537

# %%
df['Month'] = pd.to_datetime(df['Month'])
df.index=df['Month']
df

# %%
del df['Month']
df

# %%
df.plot()

# %%
ax = df.plot(figsize=(12, 4), title='월별 항공 승객 수 (1949~1960)', legend=False)
ax.set_ylabel('승객 수 (천 명)')

# %%
decomposed = seasonal_decompose(df, model='additive')       # 또는 model='add'

# %%
trend = decomposed.trend
seasonal = decomposed.seasonal
residual = decomposed.resid

# %%
import matplotlib.pyplot as plt
plt.plot(df["AirPassengers"], label="original")
plt.plot(trend, label="trend")
plt.plot(seasonal, label="seasonal")
plt.plot(residual, label="residual")
plt.legend()
plt.show()

# %%
fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
parts = [(df["AirPassengers"], "original"), (trend, "trend"),
         (seasonal, "seasonal"), (residual, "residual")]
for ax, (s, name) in zip(axes, parts):
    ax.plot(s.index, s.values)
    ax.set_ylabel(name)
    ax.grid(alpha=0.3)
axes[3].axhline(0, color="gray", lw=1)        # 잔차 기준선
fig.suptitle("AirPassengers 덧셈 분해")
fig.tight_layout()
plt.show()

# %%
# 시계열 데이터 -> z 점수 정규화후 분석 (변동이 줄어들고 모델의 성능이 좋아짐)
# 변동을 줄인 건 z점수가 아니라 이동평균이에요.
index = pd.date_range('2010-01-01', periods=1100)
ts_origin = pd.Series(np.random.normal(0.5,2,1100), index)
print(ts_origin.shape)
print(ts_origin.head())
ts = ts_origin.rolling(100, min_periods=100).mean().dropna()
print(ts.shape)
print(ts.head())
ts.tail()

# %%
transformed = (ts.groupby(lambda x : x.year)
  .transform(lambda x : (x - x.mean()) / x.std()))

transformed

# %%
compare = pd.DataFrame({'Original' : ts_origin , 'Transformed' : transformed})
compare.plot()

# %%
compare = pd.DataFrame({'Rolling(100)': ts, 'Transformed': transformed})
compare.plot(subplots=True, figsize=(10, 6))

# %%
# !pip install mpl_finance

# %%
# 봉차트 시각화
import datetime
import matplotlib.ticker as ticker
import mpl_finance as matfin

start = datetime.datetime(2019,3,1)
end = datetime.datetime(2019,3,31)
hynix = fdr.DataReader('000660', start, end)
print(hynix.head(10))

# %%
fig = plt.figure(figsize=(16, 8))
ax = fig.add_subplot(111)

day_list = range(len(hynix))
name_list = [day.strftime("%d") for day in hynix.index]

ax.xaxis.set_major_locator(ticker.FixedLocator(day_list))
ax.xaxis.set_major_formatter(ticker.FixedFormatter(name_list))

matfin.candlestick2_ohlc(ax, hynix['Open'], hynix['High'], hynix['Low'], hynix['Close'],
                         width=0.5, colorup='r', colordown='b')

# %%
# 맥주 생산량 데이터
from sklearn.metrics import mean_squared_error
df = pd.read_csv('/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/austr.csv', parse_dates=['Month'])
df.head()

# %%
df.rename(columns={"Month":"month",
          "Monthly beer production" : "M_beer_Prod"}, inplace =True)
print(df.info())
df.tail()

# %%
plt.figure(figsize=(15,5))
df["M_beer_Prod"].plot()

# %%
# df['month'] = pd.to_datetime(df['month'])
# df = df.set_index('month')
# df['M_beer_Prod'].plot(figsize=(15, 5))

# %%
# 날짜 ACCESSOR
df["Day"] = df.month.dt.day
df["Year"] = df.month.dt.year
df["months"] = df.month.dt.month
#df.groupby("Year")["M_beer_Prod"].mean().plot.bar()
df.groupby("Year")["M_beer_Prod"].mean().plot(marker='o', figsize=(12, 4), title='연도별 평균 맥주 생산량')

# %%
df = pd.read_csv('/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/austr.csv',
                 parse_dates=['Month'], index_col='Month')
df = df.rename(columns={'Monthly beer production': 'M_beer_Prod'})
df.index.name = 'month'
df = df.asfreq('MS')

print(df.shape, df.index.freq)      # (476, 1) <MonthBegin>

# %%
df

# %%
# 문제 : 월별로 resampling
df = df.resample('MS').mean()
df

# %%
len(df) * 0.7

# %%
train = df.iloc[0:333]
valid = df.iloc[333:]

# %%
import statsmodels.api as sm
sm.tsa.seasonal_decompose(train["M_beer_Prod"]).plot()

# %%
# 단순 지수이동평균 모델 구성
from statsmodels.tsa.api import SimpleExpSmoothing
y_hat = valid.copy()
fit = SimpleExpSmoothing(np.asarray(train["M_beer_Prod"]),
                         initialization_method="estimated").fit(smoothing_level=0.8, optimized=False)
y_hat['SES'] = fit.forecast(len(valid))
plt.figure(figsize=(15,8))
plt.plot(train["M_beer_Prod"], label="Train")
plt.plot(valid["M_beer_Prod"], label="Valid")
plt.plot(y_hat["SES"], label="Simple ExpSmooting")
plt.legend(loc="best")

# %%
from statsmodels.tsa.api import ExponentialSmoothing
hw = ExponentialSmoothing(train["M_beer_Prod"], trend='add', seasonal='mul',
                          seasonal_periods=12, initialization_method='estimated').fit()
y_hat['HW'] = hw.forecast(len(valid)).values
plt.figure(figsize=(15,8))
plt.plot(train["M_beer_Prod"], label="Train")
plt.plot(valid["M_beer_Prod"], label="Valid")
plt.plot(y_hat["HW"], label="Simple ExpSmooting")
plt.legend(loc="best")

# %%
from statsmodels.tsa.api import ExponentialSmoothing
fit2 = ExponentialSmoothing(train["M_beer_Prod"], trend='add', seasonal='add',
                          seasonal_periods=12, initialization_method='estimated').fit()
y_hat['HS'] = fit2.forecast(len(valid))
plt.figure(figsize=(15,8))
plt.plot(train["M_beer_Prod"], label="Train")
plt.plot(valid["M_beer_Prod"], label="Valid")
plt.plot(y_hat["HS"], label="Simple ExpSmooting")
plt.legend(loc="best")

# %%
from statsmodels.tsa.holtwinters import Holt
y_hat = valid.copy()
fit1 = Holt(train["M_beer_Prod"], initialization_method='estimated').fit(
    smoothing_level=0.1, smoothing_trend=0.02)
y_hat['Holt선형모델'] = fit1.forecast(len(valid))
plt.figure(figsize=(15,8))
plt.plot(train["M_beer_Prod"], label="Train")
plt.plot(valid["M_beer_Prod"], label="Valid")
plt.plot(y_hat["Holt선형모델"], label="Holt")
plt.legend(loc="best")

# %%
# 잔차
valid["M_beer_Prod"] - y_hat["Holt선형모델"]

# %%
resid = valid["M_beer_Prod"] - y_hat["Holt선형모델"]
resid.plot(figsize=(12, 4), title="Holt 잔차"); plt.axhline(0, color="gray")
plot_acf(resid, lags=24)        # 12·24시차에 큰 막대가 보일 거예요

# %%
MSE = sum((valid["M_beer_Prod"] - y_hat["Holt선형모델"])**2) / len(y_hat["Holt선형모델"])
MSE

# %%
np.sqrt(MSE)

# %%
# 팀과제 (영국 기관지, 폐기종, 천식 월별 사망자 데이터)
import pandas as pd
import numpy as np
import re
import requests

# R 공식 소스 코드 저장소
url = (
    "https://raw.githubusercontent.com/"
    "wch/r-source/trunk/src/library/"
    "datasets/data/UKLungDeaths.R"
)

response = requests.get(url, timeout=30)
response.raise_for_status()

source = response.text

names = ["ldeaths", "fdeaths", "mdeaths"]
data = {}

# R 시계열 객체에서 실제 관측값 추출
for name in names:

    pattern = (
        rf'"?{name}"?\s*<-\s*'
        rf'(?:stats::)?ts\s*\(\s*c\s*\((.*?)\)'
    )

    match = re.search(pattern, source, re.DOTALL)

    if match is None:
        raise ValueError(f"{name} 데이터를 찾을 수 없습니다.")

    values = re.findall(r"\d+", match.group(1))

    data[name] = np.array(values, dtype=int)

# DataFrame 생성
df = pd.DataFrame(data)

# 월별 시계열 인덱스 설정
df.index = pd.date_range(
    start="1974-01-01",
    periods=len(df),
    freq="MS"
)

df.index.name = "date"

print(df.head())
print(df.shape)
