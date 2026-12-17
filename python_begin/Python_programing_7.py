# 2026-12-16 Python 머신러닝·딥러닝 7일차 — 시계열 모델 (ARIMA·SARIMA·SARIMAX)
# Drive의 Colab 노트북 07_timeseries_model.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, %magic)은 주석으로 바꿨어요.
#
# 흐름: 우도·AIC/BIC → 시차·차분·ACF/PACF → 외생변수 ARIMA(macrodata)·잔차 진단
#       → 오차 지표(RMSE·MAPE) 연습문제 → 맥주 생산량 Box-Jenkins(ADF → ACF/PACF → 그리드 탐색 → SARIMA)
#       → auto_arima → 푸리에 외생변수 SARIMAX → 주가 볼린저 밴드 매매 신호


# %% [markdown]
# # 20261216 박재순 AI파이썬 7일차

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
# 시계열 분석 모델
# AR, MA, ARMA, AR|MA, ARIMAX, SARIMA
# SARIMAX (statsmodels.tsa.statespace 패키지) : 상태모델 기반으로 구축
# ARIMA로 모든 모델을 구축 (파라미터를 이용해서 해당 모델을 선택)
# order와 seasonal_order 값에 0을 넣느냐에 따라 AR, MA, ARMA, ARIMA, SARIMA
# *우도 개념 : 가능도 (관측데이터가 나온 확률분포의 가능도 - 어떤 분포에서 나왔을까)
# AIC, BIC, HQIC를 결정
import numpy as np
import scipy.stats as stats
errors = np.array([-0.5, 0.2, 0.1, -0.2])
sigma_A = 0.2
sigma_B = 0.5
lik_sigma_A = np.prod(stats.norm.pdf(errors, loc=0, scale=sigma_A))
lik_sigma_B = np.prod(stats.norm.pdf(errors, loc=0, scale=sigma_B))
print(f"가설 A (오차 표준편차 0.2): 우도 = {lik_sigma_A : .5f}")
print(f"가설 B (오차 표준편차 0.5): 우도 = {lik_sigma_B : .5f}")
# 최대우도(MLE): 가장 그럴듯한 σ 찾기
# stats.norm.logpdf(errors, 0, σ).sum()처럼 로그를 취해

# %% [markdown]
# - AIC	2k − 2·LL	파라미터 하나당 2
# - BIC	k·ln(n) − 2·LL	ln(n). 데이터가 8개 이상이면 AIC보다 엄격
# - HQIC	2k·ln(ln n) − 2·LL	AIC와 BIC 사이

# %%
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
np.random.seed(42)
n = 220
t = np.arange(n)
trend = 0.08 * t
seasonal = 2.0 * np.sin(2 * np.pi * t / 7)
noise = np.random.normal(0, 0.6, size=n)
y = trend + seasonal + noise

idx = pd.date_range("2025-01-01", periods=n, freq="D")
df = pd.DataFrame({"y": y}, index=idx) # 행인덱스 부여
df["y_lag1"] = df["y"].shift(1)        # 다음칸으로
df["diff_1"] = df["y"].diff(1)         # 데이터를 차분
df["y_lag7"] = df["y"].shift(7)        # 7 lag
df["diff_7"] = df["y"].diff(7)
preview = df[["y", "y_lag1", "diff_1", "y_lag7", "diff_7"]].head(12).copy()
print("Shift/Lag/차분 미리보기")
print(preview.round(3))

# %% [markdown]
# - t	0, 1, 2, … 219 (날짜 순번, 하루 = 1)
# - t / 7	몇 주가 지났는지. 7일이면 1, 14일이면 2
# - 2 * np.pi * (t / 7)	주 수를 각도(라디안)로 바꿔요. 2π = 360°라서 7일마다 정확히 한 바퀴
# - np.sin(...)	각도에 따라 −1 ~ +1 사이를 오르내리는 값
# - 2.0 *	진폭. 흔들리는 폭을 −2 ~ +2로 키워요

# %% [markdown]
# - 주기 7 → 12	np.sin(2*np.pi*t / 12)	12개월 주기 (월별 데이터의 연간 계절성, 어제 맥주·항공 데이터)
# - 주기 7 → 365.25	np.sin(2*np.pi*t / 365.25)	일별 데이터의 연간 계절성
# - 진폭 2.0 → 5.0	5.0 * np.sin(...)	계절 변동이 더 커짐
# - 위상 추가	np.sin(2*np.pi*t/7 + np.pi/2) 시작점 이동 (cos와 같아짐, 최고점 요일이 바뀜)

# %%
from statsmodels.graphics.tsaplots import plot_pacf
plt.figure(figsize=(6,4))
plot_acf(df["diff_1"].dropna(), lags=30)
plt.show()
plot_pacf(df["diff_1"].dropna(), lags=30, method="ywm")
plt.title("PACF - 1차 차분 시계열")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(df["diff_1"].dropna(), lags=30, ax=axes[0])
plot_pacf(df["diff_1"].dropna(), lags=30, method="ywm", ax=axes[1])
axes[1].set_title("PACF - 1차 차분 시계열")
plt.show()

# %%
from statsmodels.tsa.stattools import adfuller

result_orig = adfuller(df["y"].dropna(), result_object=True)
result_diff1 = adfuller(df["diff_1"].dropna(), result_object=True)
result_diff7 = adfuller(df["diff_7"].dropna(), result_object=True)

print("원 시계열 ADF p-value:", result_orig[1])
print("1차 차분 ADF p-value:", result_diff1[1])
print("7일 차분 ADF p-value:", result_diff7[1])

# %%
from statsmodels.tsa.stattools import kpss
kpss_diff7 = kpss(df["diff_7"].dropna(), regression='c', nlags="auto", result_object=True)
print(kpss_diff7.statistic)        # 0.0341
print(kpss_diff7.pvalue)           # 0.1   ← 실제로는 0.1보다 큼
print(kpss_diff7.lags)             # 3
print(kpss_diff7.critical_values)  # {'10%': 0.347, '5%': 0.463, '2.5%': 0.574, '1%': 0.739}

# %% [markdown]
# realinv(투자), realgovt(정부지출), cpi(소비자물가), m1(통화량), tbilrate(국채금리), unemp(실업률), pop(인구)
#
# - realgdp	실질 GDP	2005년 달러 기준, 10억 달러
# - realcons	실질 개인 소비지출	같음
# - realdpi	실질 가처분소득 (세금 뺀 개인 소득)	같음
# - infl	인플레이션율 (%)
# - realint	실질 이자율 (%) = 명목금리 − 물가상승률

# %%
import statsmodels.api as sm
dataset = sm.datasets.macrodata.load_pandas()
raw = dataset.data
print(raw[["year", "quarter", "realgdp", "realcons", "realdpi","infl","realint"]].head())

# %%
quarters = pd.date_range("1959-01-01", periods=len(raw), freq="QS")
df = pd.DataFrame(index=quarters)
df["cons_growth"] = 100.0 * np.r_[np.nan, np.diff(np.log(raw["realcons"].to_numpy()))]
df["dpi_growth"] = 100.0 * np.r_[np.nan, np.diff(np.log(raw["realdpi"].to_numpy()))]
df["realint"] = raw["realint"].to_numpy()

# %%
print(df.dropna().describe().T[["count", "mean", "std", "min","max"]])

# %%
df = df.dropna()
train = df.iloc[:-8]
test = df.iloc[-8:]

y_train = train["cons_growth"]
exog_train = train[["dpi_growth" , "realint"]]
exog_test = test[["dpi_growth" , "realint"]]

# %%
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults
model = ARIMA(
    endog = y_train,    # 내생변수 (endigeous)
    exog = exog_train,  # 외생변수 (exogeous) -> 내성변수에 영향을 주는 변수
    order = (1,0,1),    # (AR, 차분차수, MA)
    trend = "c",        # 추세는 상수항을 추가
)
wrapper = model.fit()

# %%
arima_res = wrapper._results

# %%
type(wrapper)

# %%
print(arima_res.summary())

# %% [markdown]
# ### ARIMA(1,0,1) + exog 잔차 진단
#
# | 검정 | 통계량 | p-값 | 귀무가설 | 판단 |
# |---|---|---|---|---|
# | Ljung-Box (L1) | Q = 1.82 | 0.18 | 잔차에 자기상관이 없다 (독립) | ✓ 기각 못함 → 1시차 자기상관 없음 |
# | Jarque-Bera | JB = 9.94 | 0.01 | 잔차가 정규분포다 | ✗ 기각 → 정규분포 아님 |
# | Heteroskedasticity | H = 0.40 | 0.00 | 잔차 분산이 일정하다 | ✗ 기각 → 이분산 |
#
# - 왜도(Skew) = −0.23 : 0이면 좌우 대칭, 음수라 왼쪽(큰 음의 잔차) 꼬리가 조금 더 김
# - 첨도(Kurtosis) = 4.01 : 정규분포는 3, 3보다 커서 꼬리가 두꺼움 (극단적인 잔차가 정규분포보다 자주 나옴)
# - H = 0.40 : 잔차 기간 중 마지막 1/3의 분산 ÷ 처음 1/3의 분산 → 뒤 구간 분산이 앞 구간의 약 40%
# - 세 검정 모두 p > 0.05여야 "잔차 = 백색잡음"에 가까움 (오늘 슬라이드 예시는 셋 다 통과)

# %%
print(wrapper.params)        # const 0.614, dpi_growth 0.278, … (이름 있는 Series)
print(arima_res.params)     # [0.614, 0.278, 0.017, 0.716, -0.600, 0.356]  (이름 없음)
print(arima_res.param_names) # ['const', 'dpi_growth', 'realint', 'ar.L1', 'ma.L1', 'sigma2'
print(f"AIC {arima_res.aic:.4f} | BIC {arima_res.bic:.4f}")

# %%
pred = wrapper.forecast(steps=len(test), exog=exog_test)    # 2007Q4 ~ 2009Q3

# %%
fc = arima_res.get_forecast(steps=len(test), exog=exog_test)
ci = fc.conf_int(alpha=0.05)                      # 95% 예측구간

fc_df = pd.DataFrame(
    {
        "actual":   test["cons_growth"],
        "forecast": np.asarray(fc.predicted_mean),
        "lower":    np.asarray(ci)[:, 0],
        "upper":    np.asarray(ci)[:, 1],
    },
    index=test.index,
)
fc_df["error"] = fc_df["actual"] - fc_df["forecast"]
print(fc_df.round(3))

# %%
resid = pd.Series(arima_res.resid, index=train.index, name="resid")
print(resid.head())

# %%
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(train["cons_growth"].loc["2000":], color="gray", label="학습 (2000~)")
ax.plot(fc_df.index, fc_df["actual"], "o-", color="black", label="실제")
ax.plot(fc_df.index, fc_df["forecast"], "s--", color="tab:blue", label="예측")
ax.fill_between(fc_df.index, fc_df["lower"], fc_df["upper"],
                color="tab:blue", alpha=0.2, label="95% 예측구간")

# 구간 밖으로 나간 분기 표시
out = (fc_df["actual"] < fc_df["lower"]) | (fc_df["actual"] > fc_df["upper"])
ax.scatter(fc_df.index[out], fc_df["actual"][out], s=150,
           facecolors="none", edgecolors="red", label="구간 밖")

ax.axhline(0, color="gray", lw=0.8)
ax.set_title("소비 성장률 예측: ARIMA(1,0,1) + 소득·실질금리")
ax.set_ylabel("분기 성장률 (%)")
ax.legend(loc="lower left")
plt.show()

# %%
fig = arima_res.plot_diagnostics(figsize=(10,7))
plt.tight_layout()
plt.show()

# %%
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
series_meta = [
    ("cons_growth", "Consumption Growth (%)",        "tab:blue"),
    ("dpi_growth",  "Disposable Income Growth (%)",  "tab:green"),
    ("realint",     "Real Interest Rate (%)",        "tab:red"),
]

for a, (col, title, color) in zip(axes, series_meta):
    a.plot(df.index, df[col], color=color, linewidth=1.3, label=col)
    a.axvline(test.index[0], color="black", linestyle="--", linewidth=1, label="test start")
    a.set_title(title)
    a.legend(loc="lower left")

axes[0].legend(loc="best")
axes[-1].set_xlabel("Quarter")
fig.tight_layout()
plt.show()

# %%
fc_df = pd.DataFrame(
    {
        "actual":   test["cons_growth"],
        "forecast": np.asarray(fc.predicted_mean),
        "lower":    np.asarray(ci)[:, 0],
        "upper":    np.asarray(ci)[:, 1],
    }
)

actual = fc_df["actual"].to_numpy(dtype=float)
pred = fc_df["forecast"].to_numpy(dtype=float)
err = actual - pred
err

# %%
mae = np.mean(np.abs(err))
mse = np.mean(err**2)
rmse = np.sqrt(mse)

# %%
with np.errstate(divide="ignore", invalid="ignore"):
  ape_all = np.abs(err / actual) * 100.0
mape_all = np.mean(ape_all)

# %%
# 문제 : 오차(error), rmse, MAPE를 구하고 두 데이터의 상관계수
actual = np.array([100, 120, 130, 150, 170, 200])
pred   = np.array([ 98, 125, 128, 160, 165, 210])

# 1) 오차
error = actual - pred
print("오차:", error)

# 2) RMSE
rmse = np.sqrt(np.mean(error ** 2))
print(f"RMSE: {rmse:.4f}")

# 3) MAPE
mape = np.mean(np.abs(error / actual)) * 100
print(f"MAPE: {mape:.4f}%")

# 4) 상관계수
r = np.corrcoef(actual, pred)[0, 1]
print(f"상관계수: {r:.4f}")

# %%
import warnings
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

np.random.seed(42)
n = 200
trend = np.linspace(0, 10, n)
noise = np.random.normal(0, 1, n)
y = trend + noise
ts = pd.Series(y)

# 함수로 정상성 검정
def stationarity_test(s, regression="c", alpha=0.05):
    """ADF(귀무: 비정상)와 KPSS(귀무: 정상)를 함께 수행해 판단을 돌려준다.
    regression='c'  : 일정한 평균 주변에서 정상인가 (수준 정상)
    regression='ct' : 직선 추세를 빼면 정상인가 (추세 정상)"""
    s = pd.Series(s).dropna()
    if s.std() < 1e-12:
        raise ValueError("분산이 0인 상수 계열은 검정할 수 없습니다.")

    adf = adfuller(s, regression=regression, autolag="AIC", result_object=True)
    with warnings.catch_warnings(record=True) as w:          # KPSS p-값이 표 범위를 벗어나면 경고 → 잡아서 표시
        warnings.simplefilter("always", InterpolationWarning)
        kp = kpss(s, regression=regression, nlags="auto", result_object=True)
    clipped = any(issubclass(x.category, InterpolationWarning) for x in w)
    kpss_p = (("<" if kp.pvalue <= 0.01 else ">") if clipped else "") + f"{kp.pvalue:.3f}"

    adf_stationary = adf.pvalue < alpha          # ADF: p가 작으면 정상
    kpss_stationary = kp.pvalue >= alpha         # KPSS: p가 크면 정상
    if adf_stationary and kpss_stationary:
        verdict = "정상"
    elif not adf_stationary and not kpss_stationary:
        verdict = "비정상 → 차분하거나 regression='ct'로 추세 정상 여부 확인"
    elif not adf_stationary and kpss_stationary:
        verdict = "판단 엇갈림: 추세 정상 가능 → regression='ct'로 확인"
    else:
        verdict = "판단 엇갈림: 차분 정상 가능 → 차분 후 재검정"

    return {"regression": regression,
            "ADF_stat": round(adf.statistic, 3), "ADF_p": round(adf.pvalue, 4),
            "KPSS_stat": round(kp.statistic, 3), "KPSS_p": kpss_p,
            "판단": verdict}

results = pd.DataFrame([
    stationarity_test(ts, "c")         | {"series": "원 시계열"},
    stationarity_test(ts, "ct")        | {"series": "원 시계열"},
    stationarity_test(ts.diff(), "c")  | {"series": "1차 차분"},
    stationarity_test(ts - trend, "c") | {"series": "추세 제거"},
]).set_index("series")
print(results.to_string())

# %%
for order in [(0,1,0),(0,1,0),(1,1,1),(2,1,2)]:
  fit = ARIMA(ts, order = order , trend = "t").fit()
  print(f"order={order} -> AIC: {fit.aic:7.2f}, BIC: {fit.bic:7.2f}")

# %%
candidates = [((0, 1, 0), "t"), ((0, 1, 1), "t"), ((1, 1, 1), "t"),
              ((0, 0, 0), "ct"), ((1, 0, 0), "ct")]
for order, tr in candidates:
    fit = ARIMA(ts, order=order, trend=tr).fit()
    print(f"order={order}, trend={tr:2s} -> AIC: {fit.aic:7.2f}, BIC: {fit.bic:7.2f}")

# %%
order, trend_type = (0, 0, 0), "ct"
fit = ARIMA(ts, order=order, trend=trend_type).fit()
pred = fit.predict()
residuals = fit.resid
print(residuals.head())

# %%
# 잔차 히스토그램 출력
from scipy import stats

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(residuals, bins=20, density=True, color="steelblue",
        edgecolor="white", alpha=0.8, label="잔차")

# 같은 평균·표준편차의 정규분포 곡선
x = np.linspace(residuals.min(), residuals.max(), 200)
ax.plot(x, stats.norm.pdf(x, residuals.mean(), residuals.std()),
        color="red", lw=2, label="정규분포 N(평균, 표준편차)")

ax.axvline(0, color="gray", ls="--", lw=1)
ax.set_title(f"잔차 히스토그램 (평균 {residuals.mean():.3f}, 표준편차 {residuals.std():.3f})")
ax.set_xlabel("잔차")
ax.set_ylabel("밀도")
ax.legend()
plt.show()

# %% [markdown]
# ### 잔차 ACF로 모델 점검
# - 목적: 잔차에 자기상관이 남아 있는지 확인 → 남아 있으면 모델이 놓친 구조가 있다는 뜻 → 모델 개선
# - 좋은 모델: 잔차가 백색잡음 (모든 시차의 막대가 파란 신뢰구간 안, Ljung-Box p > 0.05)
#
# | 잔차 ACF/PACF에 남은 모양 | 의미 | 개선 방법 |
# |---|---|---|
# | 1~몇 시차에서 천천히 감소 | 추세·단위근이 남음 | 차분(d+1) 또는 추세항(trend='ct') |
# | PACF가 p시차 뒤 끊김 | AR 구조가 남음 | AR 차수 p 늘리기 |
# | ACF가 q시차 뒤 끊김 | MA 구조가 남음 | MA 차수 q 늘리기 |
# | 7·12시차 등 일정 간격으로 튐 | 계절성이 남음 | 계절 차분(D) 또는 계절 AR·MA (SARIMA) |
# | 1시차에 -0.5 근처 | 과차분 | 차분을 줄이고 추세항 사용 |
# | 모두 신뢰구간 안 | 백색잡음 | 모델 완성 (오늘 ARIMA(0,0,0)+ct 예제) |
#
# - 함께 보는 도구: Ljung-Box(`acorr_ljungbox`), Durbin-Watson(2 근처면 OK), `plot_diagnostics()`
# - 이번 주 예: Holt 모델 잔차 → 12시차 ACF 0.76 → 계절성 누락 → Holt-Winters/SARIMA로 개선

# %%
plot_acf(residuals, lags=30)
plt.show()
# 잔차 asf : 자기상관이 있는지 확인 -> 모델을 개선

# %%
from statsmodels.stats.diagnostic import acorr_ljungbox
lb_test = acorr_ljungbox(
    residuals,
    lags=[10],
    return_df=True
)
lb_test

# 귀무가설: 1 ~ 10시차의 자기상관이 모두 0이다(잔차가 백색잡음).
# 대립가설: 적어도 하나의 시차에 자기상관이 있다.

# %%
from scipy import stats
from scipy.stats import shapiro

shapiro_test = shapiro(residuals)
print(f"Statistic : {shapiro_test.statistic:.4f}")
print(f"p-value   : {shapiro_test.pvalue:.4f}")

# 그래프로 표현: 히스토그램 + Q-Q plot
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(residuals, bins=20, density=True, color="steelblue", edgecolor="white", alpha=0.8)
x = np.linspace(residuals.min(), residuals.max(), 200)
axes[0].plot(x, stats.norm.pdf(x, residuals.mean(), residuals.std()), "r-", lw=2)
axes[0].set_title("잔차 히스토그램 + 정규분포")

stats.probplot(residuals, dist="norm", plot=axes[1])       # Q-Q plot
axes[1].set_title(f"Q-Q plot (Shapiro p = {shapiro_test.pvalue:.3f})")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 0. 준비

# %%
import os, itertools, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# 한글 폰트 (Colab: 먼저 !apt-get install fonts-nanum* -qq 실행)
_font = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
if os.path.exists(_font):
    fm.fontManager.addfont(_font)
    plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False

DATA_PATH = '/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/austr.csv'
if not os.path.exists(DATA_PATH):          # Colab 밖에서 실행할 때
    DATA_PATH = 'data/austr.csv'

# %%
# 데이터 읽기: Month를 날짜 인덱스로, 월초 주기(MS) 지정
data = pd.read_csv(DATA_PATH, index_col='Month', parse_dates=True)
data = data.rename(columns={"Monthly beer production": "M_beer_Prod"})
data = data.asfreq('MS')                   # 빠진 달이 있으면 NaN 행이 생김
print(data.shape, data.index.min().date(), '~', data.index.max().date())
print(data.isna().sum())

y = data["M_beer_Prod"]
log_y = np.log(y)                          # 생산량이 커질수록 계절 진폭도 커짐 → log로 분산 안정

# %%
# 원계열과 곱셈 분해: 추세(오르다 멈춤) + 12개월 계절성 + 잔차
fig = seasonal_decompose(y, model='multiplicative', period=12).plot()
fig.set_size_inches(12, 8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### ARIMA 모델 만들기: `ARIMA(train, order=..., seasonal_order=...)`
#
# - 의미: **어떤 구조의 ARIMA 모델을 만들지 정하는 단계** (설계도만 만들고, 학습은 아직 안 함)
# - 학습은 `.fit()`에서 최대우도로 계수를 추정
#
# | 인자 | 뜻 | 예: (2, 1, 1)(0, 1, 1, 12) |
# |---|---|---|
# | `train` | 학습할 시계열 | log 맥주 생산량 333개월 (1956-01 ~ 1983-09) |
# | `order=(p, d, q)` | **비계절** 부분 | p = 2: 1·2개월 전 **값**(AR) / d = 1: 1차 차분 / q = 1: 지난달 **오차**(MA) |
# | `seasonal_order=(P, D, Q, s)` | **계절** 부분 | P = 0: 계절 AR 없음 / D = 1: 12개월 차분 / Q = 1: 12개월 전 **오차**(계절 MA) / s = 12: 주기 |
#
# #### 추정되는 계수
# | 계수 | 뜻 |
# |---|---|
# | `ar.L1`, `ar.L2` | 1·2개월 전 값의 영향 |
# | `ma.L1` | 지난달 예측 오차의 영향 |
# | `ma.S.L12` | 1년 전 같은 달 예측 오차의 영향 |
# | `sigma2` | 잔차 분산 |
#
# > 말로 풀면: log 생산량을 1차 차분·12개월 차분으로 정상화한 뒤,
# > 최근 2개월 값 + 지난달 오차 + 작년 같은 달 오차로 설명하는 모델
#
# #### 만들기와 학습하기는 두 단계
# ```python
# model = ARIMA(train, order=(2, 1, 1), seasonal_order=(0, 1, 1, 12))   # 1) 모델 객체 생성
# res = model.fit()                                                     # 2) 최대우도로 계수 추정
# pred = np.exp(res.forecast(len(valid)))                               # log → 원래 단위로 예측
# ```
# - `ARIMA(...)`만 실행하면 `<statsmodels.tsa.arima.model.ARIMA object at 0x…>` 출력
# - `.fit()` 결과(`ARIMAResultsWrapper`)에 AIC·BIC·예측·잔차 진단 기능이 들어 있음
#
# #### 탐색 함수(evaluate) 안에서 변수로 쓴 이유
# - `order`, `seasonal_order`는 **함수의 매개변수** → 반복문이 부를 때마다 다른 값이 들어옴
# - 한 줄로 36가지 모델을 차례로 만들 수 있음
# - 이 줄만 함수 밖에서 실행하면 `NameError: name 'order' is not defined` → 값을 직접 넣어야 함
#
# #### 탐색 결과 (맥주 데이터, 검증 1983-10 ~ 1995-08)
# | 모델 | AIC | BIC | RMSE | MAPE |
# |---|---|---|---|---|
# | ARIMA(1,1,1) (비계절 기준) | -456.37 | -444.95 | 21.59 | 11.18% |
# | SARIMA(0,1,1)(0,1,1)12 (항공사 모델) | -777.61 | -766.30 | 17.17 | 9.38% |
# | SARIMA(1,1,1)(0,1,1)12 | -780.13 | -765.06 | 15.09 | 8.23% |
# | **SARIMA(2,1,1)(0,1,1)12 (선택)** | **-784.36** | -765.51 | **12.87** | **6.94%** |
#
# - 선택 이유: 수렴한 모델 중 AIC 1위, BIC 상위권, 검증 RMSE 1위
# - 주의
#   - AIC·BIC는 d, D, 변환이 같은 모델끼리만 비교 (계절 차분하면 데이터 길이가 달라짐)
#   - 수렴하지 않은 모델(ConvergenceWarning)은 결과를 믿기 어려움
#   - 검증 RMSE로 고르면 검증 셋에 맞춘 셈 → 테스트 셋이나 시계열 교차검증으로 확인 필요
#   - 선택 모델도 잔차 Ljung-Box(12시차 p = 0.0003)는 통과 못함 → 달력(영업일) 효과 등 추가 개선 여지

# %% [markdown]
# ## 1. 학습/검증 분할 (시간 순서)

# %%
# 앞 70%(333개월) 학습, 뒤 30%(143개월) 검증. 섞으면 미래 정보 누수
# 정상성 검정·차수 결정도 train으로만 해야 검증 구간을 미리 보지 않음
train, valid = log_y.iloc[:333], log_y.iloc[333:]     # 1956-01~1983-09 / 1983-10~1995-08
actual = np.exp(valid)                                 # 평가는 원래 단위로
print(len(train), len(valid), train.index[-1].date(), valid.index[0].date())

# %% [markdown]
# ## 2. 정상성 검정 (ADF, 학습 데이터) → d 결정

# %%
def adf_test(s, name, regression="c", alpha=0.05):
    s = pd.Series(s).dropna()                     # 차분으로 생긴 NaN 제거
    r = adfuller(s, regression=regression, autolag="AIC", result_object=True)
    print(f"[{name}] ADF = {r.statistic:7.3f}, p = {r.pvalue:.4f}, "
          f"5% 임계값 = {r.critical_values['5%']:.3f}, 시차 = {r.lags}"
          f" -> {'정상' if r.pvalue < alpha else '비정상'}")
    return r.pvalue

adf_test(np.exp(train), "원계열")
adf_test(train, "log")
adf_test(train.diff(), "log 1차 차분")
adf_test(train.diff(12), "log 12(개월)차 차분")
adf_test(train.diff().diff(12), "log 1차+12차 차분");

# %% [markdown]
# ## 3. ACF/PACF → 계절 차분과 p, q, P, Q 후보

# %%
d1 = train.diff().dropna()
d1d12 = train.diff().diff(12).dropna()
fig, axes = plt.subplots(2, 2, figsize=(14, 7))
plot_acf(d1, lags=36, ax=axes[0, 0]);     axes[0, 0].set_title("ACF: log 1차 차분 (12·24·36 봉우리 → 계절 차분 필요)")
plot_pacf(d1, lags=36, ax=axes[0, 1]);    axes[0, 1].set_title("PACF: log 1차 차분")
plot_acf(d1d12, lags=36, ax=axes[1, 0]);  axes[1, 0].set_title("ACF: log 1차+12차 차분 (1·12시차 음수 → q=1, Q=1)")
plot_pacf(d1d12, lags=36, ax=axes[1, 1]); axes[1, 1].set_title("PACF: log 1차+12차 차분")
plt.tight_layout()
plt.show()

from statsmodels.tsa.stattools import acf
print("1차 차분 ACF 12·24·36시차:", acf(d1, nlags=36)[[12, 24, 36]].round(2))
print("1차+12차 차분 ACF 1·12시차:", acf(d1d12, nlags=12)[[1, 12]].round(2))

# %% [markdown]
# ## 4. 그리드 탐색 (AIC·BIC·수렴)

# %%
def evaluate(order, seasonal_order=(0, 0, 0, 0)):
    """모델 하나를 맞추고 AIC·BIC·검증 오차를 돌려준다. 수렴 여부도 기록."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = ARIMA(train, order=order, seasonal_order=seasonal_order).fit()
    converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    pred = np.exp(res.forecast(len(valid)))
    err = actual - pred
    return {"order": order, "seasonal": seasonal_order,      # (P, D, Q, s) 그대로 표시
            "AIC": res.aic, "BIC": res.bic,
            "RMSE": np.sqrt(mean_squared_error(actual, pred)),
            "MAPE": np.mean(np.abs(err / actual)) * 100,
            "수렴": converged}

# 1) 비계절 ARIMA(p,1,q): p, q = 0~3 → 16개
nonseasonal = pd.DataFrame([evaluate((p, 1, q))
                            for p, q in itertools.product(range(4), range(4))])
print(nonseasonal.sort_values("BIC").head(5).round(2).to_string(index=False))

# 2) SARIMA(p,1,q)(P,1,Q)12: p, q = 0~2, P, Q = 0~1 → 36개 (Colab 약 30초)
grid = itertools.product(range(3), range(3), range(2), range(2))
seasonal = pd.DataFrame([evaluate((p, 1, q), (P, 1, Q, 12)) for p, q, P, Q in grid])
for key in ["AIC", "BIC", "RMSE"]:
    print(f"\n--- {key} 기준 상위 5 ---")
    print(seasonal.sort_values(key).head(5).round(2).to_string(index=False))

# %% [markdown]
# ## 5. 후보 모델 비교 + 선택 이유

# %%
# 후보 모델과 선택 이유 (수치는 모두 train 기준)
#  - log 변환 : 생산량이 커질수록 계절 진폭도 커짐 → log로 분산 안정 (곱셈 구조 → 덧셈 구조)
#  - d = 1    : ADF 결과 원계열·log는 비정상(p = 0.565, 0.339), 1차 차분은 정상(p ≈ 0)
#  - D = 1, s = 12 : 1차 차분 후에도 ACF 12시차 0.54 → 12개월 계절성 남음 → 계절 차분
#  - q = 1, Q = 1  : 1차+12차 차분 후 ACF 1시차 -0.49, 12시차 -0.32 → 비계절·계절 MA 1개씩
candidates = {
    # 비교 기준: 계절 항 없이 차분만 (p, q는 탐색에서 BIC 1위) → 계절성 미반영의 한계 확인용
    "ARIMA(1,1,1)":            dict(order=(1, 1, 1)),
    # ACF·PACF로 정한 기본형 '항공사 모델'
    "SARIMA(0,1,1)(0,1,1)12":  dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)),
    # 차분 후 ACF·PACF 1시차가 함께 작게 남아 AR 1개 추가
    "SARIMA(1,1,1)(0,1,1)12":  dict(order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)),
    # 그리드 탐색(36개) 결과 선택: 수렴한 모델 중 AIC 1위, BIC 3위, 검증 RMSE 1위, 계수 모두 유의
    "SARIMA(2,1,1)(0,1,1)12":  dict(order=(2, 1, 1), seasonal_order=(0, 1, 1, 12)),
    # 계절 AR까지 넣은 복잡한 모델: AIC는 좋지만 검증 오차가 커서 과적합 비교용
    "SARIMA(1,1,1)(1,1,1)12":  dict(order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)),
}

rows, preds = [], {}
for name, kw in candidates.items():
    with warnings.catch_warnings(record=True) as w:     # 수렴 경고를 잡아서 표에 기록
        warnings.simplefilter("always")
        res = ARIMA(train, **kw).fit()                   # **kw: dict를 order=..., seasonal_order=...로 풀어서 전달
    converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)

    pred = np.exp(res.forecast(len(valid)))            # log → 원래 단위
    error = actual - pred                              # 오차 = 실제 − 예측 (음수면 과대 예측)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mape = np.mean(np.abs(error / actual)) * 100       # 생산량은 항상 양수라 MAPE 사용 가능
    preds[name] = pred
    rows.append({"model": name, "AIC": round(res.aic, 2), "BIC": round(res.bic, 2),
                 "오차평균": round(error.mean(), 2), "MAE": round(error.abs().mean(), 2),
                 "RMSE": round(rmse, 2), "MAPE(%)": round(mape, 2), "수렴": converged})

result = pd.DataFrame(rows).set_index("model")
print(result.to_string())
# 주의: AIC·BIC는 차분(d, D)이 같은 모델끼리만 비교 (계절 차분하면 우도 계산 데이터 길이가 달라짐)
#       → ARIMA(1,1,1)과 SARIMA는 검증 RMSE·MAPE로 비교

# %% [markdown]
# ## 6. 선택 모델 잔차 검정

# %%
best_name = "SARIMA(2,1,1)(0,1,1)12"
best = ARIMA(train, order=(2, 1, 1), seasonal_order=(0, 1, 1, 12)).fit()
print(best.summary())

best.plot_diagnostics(figsize=(12, 8), lags=24)
plt.tight_layout()
plt.show()

resid = best.resid.iloc[13:]          # 차분(1 + 12)으로 생긴 앞부분 초기값 제외
print(acorr_ljungbox(resid, lags=[12, 24], model_df=4))
# 한계: Ljung-Box 12·24시차 p < 0.05 → 잔차에 약한 자기상관이 남음 (달력·영업일 효과 등 추가 개선 여지)

# %% [markdown]
# ## 7. 검증 구간 예측·평가

# %%
fc = best.get_forecast(steps=len(valid))
pred = np.exp(fc.predicted_mean)                       # 예측값 (원래 단위)
ci = np.exp(fc.conf_int(alpha=0.05))                   # 95% 예측구간 (log 구간을 exp로 변환)
ci.columns = ["lower", "upper"]

fc_df = pd.DataFrame({"actual": actual, "pred": pred,
                      "lower": ci["lower"], "upper": ci["upper"]})
fc_df["error"] = fc_df["actual"] - fc_df["pred"]
fc_df["inside"] = fc_df["actual"].between(fc_df["lower"], fc_df["upper"])

print(f"RMSE {np.sqrt(mean_squared_error(fc_df.actual, fc_df.pred)):.2f} | "
      f"95% 구간 포함률 {fc_df.inside.mean()*100:.1f}% ({fc_df.inside.sum()}/{len(fc_df)})")
print(fc_df.head(12).round(1).to_string())

# 1) 학습 마지막 몇 년 + 검증 실제 + 예측 + 95% 구간
fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [2, 1]})
ax = axes[0]
ax.plot(np.exp(train.loc["1975":]), color="gray", lw=1, label="학습 (1975~)")
ax.plot(fc_df.index, fc_df["actual"], color="black", lw=1.2, label="실제")
ax.plot(fc_df.index, fc_df["pred"], color="tab:red", lw=1.2, label=f"예측 {best_name}")
ax.fill_between(fc_df.index, fc_df["lower"], fc_df["upper"],
                color="tab:red", alpha=0.15, label="95% 예측구간")
ax.set_title("호주 월별 맥주 생산량: 검증 구간 예측")
ax.set_ylabel("생산량 (백만 리터)")
ax.legend(loc="upper left", ncol=2)

# 2) 월별 오차: 파랑 = 과소 예측(실제가 더 많음), 빨강 = 과대 예측
ax = axes[1]
colors = np.where(fc_df["error"] >= 0, "tab:blue", "tab:red")
ax.bar(fc_df.index, fc_df["error"], width=20, color=colors)
ax.axhline(0, color="gray", lw=0.8)
ax.set_title("월별 오차 (실제 − 예측)")
ax.set_ylabel("오차")
plt.tight_layout()
plt.show()

# 3) 연도별 요약 (1983년은 3개월, 1995년은 8개월만 포함)
yearly = fc_df.groupby(fc_df.index.year).agg(actual=("actual", "sum"), pred=("pred", "sum"),
                                             MAE=("error", lambda e: e.abs().mean()))
yearly["연간오차(%)"] = (yearly["actual"] - yearly["pred"]) / yearly["actual"] * 100
print(yearly.round(1).to_string())

# %% [markdown]
# ## 8. 전체 데이터로 다시 학습 → 미래 24개월 예측

# %%
# 검증으로 구조(차수)를 정한 뒤, 전체 476개월로 다시 학습 → 1992년 이후 하락 흐름도 반영
final = ARIMA(log_y, order=(2, 1, 1), seasonal_order=(0, 1, 1, 12)).fit()
future = final.get_forecast(steps=24)                  # 1995-09 ~ 1997-08
future_df = pd.DataFrame({"pred": np.exp(future.predicted_mean)})
future_ci = np.exp(future.conf_int(alpha=0.05))
future_df["lower"], future_df["upper"] = future_ci.iloc[:, 0], future_ci.iloc[:, 1]
print(future_df.head(12).round(1).to_string())

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(y.loc["1988":], color="black", lw=1.2, label="실제 (1988~)")
ax.plot(future_df.index, future_df["pred"], color="tab:red", lw=1.5, label="미래 예측")
ax.fill_between(future_df.index, future_df["lower"], future_df["upper"],
                color="tab:red", alpha=0.15, label="95% 예측구간")
ax.set_title(f"{best_name} 전체 데이터 재학습 → 1995-09 ~ 1997-08 예측")
ax.set_ylabel("생산량 (백만 리터)")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()

# %%
# !pip install pmdarima # 자동 차수 선정

# %%
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf
from pmdarima import auto_arima

# %%
s_data = data.M_beer_Prod # 맥주 생산량

# %%
decomposition = seasonal_decompose(s_data, model='additive', period=12)

fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
parts = [(decomposition.observed, "관측값 (Observed)"),
         (decomposition.trend,    "추세 (Trend)"),
         (decomposition.seasonal, "계절성 (Seasonal)"),
         (decomposition.resid,    "잔차 (Residual)")]
for ax, (s, title) in zip(axes, parts):
    ax.plot(s.index, s.values, lw=1)
    ax.set_ylabel(title)
axes[3].axhline(0, color="gray", lw=0.8)
fig.suptitle("맥주 생산량 덧셈 분해 (주기 12개월)")
plt.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(figsize=(10, 4))
plot_acf(s_data, lags=30, ax=ax)
ax.set_title("ACF Plot - 맥주 생산량 원계열")
ax.grid(True)
plt.show()

# %%
# 시계열 데이터 평가 (AIC, BIC)
model = auto_arima(
    s_data,
    seasonal=True,
    m=12,
    trace=True,
    error_action="ignore",
    suppress_warnings=True

)

# %%
print("\n==== 최종 결정된 모델 구조 ====")
print(model.summary())

# %%
# 외생변수
def make_exog(index: pd.DatetimeIndex, fourier_k: int = 2) -> pd.DataFrame:
  exog = pd.DataFrame(index = index)
  month_dummies = pd.get_dummies(index.month, prefix='m',drop_first=True, dtype=float)
  month_dummies.index = index
  exog = pd.concat([exog, month_dummies], axis=1)
  t = index.month.to_numpy(dtype=float)        # 인덱스 순서 대신 '몇 월인지'로 계산
  for k in range(1, fourier_k + 1):
    exog[f"sin_{k}"] = np.sin(2.0 * np.pi * k * t / 12.0)
    exog[f"cos_{k}"] = np.cos(2.0 * np.pi * k * t / 12.0)
  return exog

# %%
y = data["M_beer_Prod"].astype(float)
exog_fourier = pd.DataFrame(index=y.index)
t_all = np.arange(len(y), dtype=float)               # 1956-01 = 0, 1956-02 = 1, … (전체 기간에서 한 번만)
for k in range(1, 3):                                # k = 1: 1년 주기, k = 2: 반년 주기
    exog_fourier[f"sin_{k}"] = np.sin(2.0 * np.pi * k * t_all / 12.0)
    exog_fourier[f"cos_{k}"] = np.cos(2.0 * np.pi * k * t_all / 12.0)

# %%
# 내생변수 1개, 외생변수 2개 (내생변수에 영향을 주는 변수)
# VAR(Vector auto regression) 모델 (벡터 자기 회귀 모델)
h = 24
y_train, y_test = y.iloc[:-h], y.iloc[-h:]
X_train, X_test = exog_fourier.iloc[:-h], exog_fourier.iloc[-h:]

# %%
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, root_mean_squared_error
# 방법 : 계절성은 푸리에 exog가 담당 → seasonal_order 제거
sm_model = SARIMAX(
    endog=y_train,
    exog=X_train,                      # sin_1, cos_1, sin_2, cos_2
    order=(1, 1, 1),                   # 비계절 차분만
    enforce_stationarity=False,
    enforce_invertibility=False,
)
sm_res = sm_model.fit(disp=False)
sm_pred = sm_res.get_forecast(steps=h, exog=X_test).predicted_mean
print("SARIMAX RMSE :", round(root_mean_squared_error(y_test, sm_pred), 3))   # 12.72

# %% [markdown]
# # ===== 0. 준비 (Colab에서는 위에서 만든 data를 그대로 사용) =====

# %%
# ===== 0. 준비 (Colab에서는 위에서 만든 data를 그대로 사용) =====
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import root_mean_squared_error, mean_absolute_percentage_error

warnings.filterwarnings("ignore")

if "data" not in globals():                                   # 샌드박스 검증용 (Colab에서는 건너뜀)
    data = pd.read_csv("data/austr.csv")
    data.columns = ["Month", "M_beer_Prod"]
    data["Month"] = pd.to_datetime(data["Month"])
    data = data.set_index("Month").asfreq("MS")

# %% [markdown]
# # ===== 1. 외생변수: 푸리에 항 =====

# %%
# 내생변수 1개(맥주 생산량), 외생변수 = 푸리에 조화항 K개 → sin·cos 2K열
# 모델은 SARIMAX(ARIMAX)이며 VAR가 아님 (VAR는 여러 변수를 함께 예측)
ORIGIN = pd.Timestamp("1956-01-01")                           # 위상 기준점: 학습·예측 모두 같은 기준 사용

def make_fourier(index: pd.DatetimeIndex, K: int, period: int = 12) -> pd.DataFrame:
    """기준월(ORIGIN)부터 몇 번째 달인지로 sin·cos를 계산 → 미래 날짜에도 위상이 이어짐"""
    t = ((index.year - ORIGIN.year) * 12 + (index.month - ORIGIN.month)).to_numpy(dtype=float)
    X = pd.DataFrame(index=index)
    for k in range(1, K + 1):
        X[f"sin_{k}"] = np.sin(2.0 * np.pi * k * t / period)
        X[f"cos_{k}"] = np.cos(2.0 * np.pi * k * t / period)
    return X                                                  # K ≤ 5 (K=6이면 sin_6이 항상 0)

# %% [markdown]
# # ===== 2. 학습/테스트 분할 (마지막 24개월) =====

# %%
y = data["M_beer_Prod"].astype(float)
h = 24
y_train, y_test = y.iloc[:-h], y.iloc[-h:]

# %% [markdown]
# # ===== 3. K 선택: 학습 데이터의 AIC로 결정 (테스트 RMSE는 참고만) =====

# %%
rows = []
for K in range(1, 6):
    X = make_fourier(y.index, K)
    X_train, X_test = X.iloc[:-h], X.iloc[-h:]
    res = SARIMAX(y_train, exog=X_train, order=(1, 1, 1)).fit(disp=False)
    pred = res.get_forecast(steps=h, exog=X_test).predicted_mean
    rows.append({"K": K, "열 수": 2 * K, "AIC": res.aic, "BIC": res.bic,
                 "RMSE": root_mean_squared_error(y_test, pred)})
k_table = pd.DataFrame(rows).set_index("K").round(2)
print(k_table)
best_K = int(k_table["AIC"].idxmin())
print(f"\n선택된 K (AIC 최소) : {best_K}")

# %% [markdown]
# # ===== 4. 선택한 K로 두 모델 비교 =====

# %%
# A: 푸리에만 → 계절 모양은 매년 같다고 가정
# B: 푸리에 + 계절 AR(1) → 해마다 달라지는 계절 변동을 보완 (D=0이라 푸리에 열이 지워지지 않음)
X = make_fourier(y.index, best_K)
X_train, X_test = X.iloc[:-h], X.iloc[-h:]

specs = {
    "A: ARIMA(1,1,1) + Fourier": dict(order=(1, 1, 1)),
    "B: + 계절 AR(1)[12]":      dict(order=(1, 1, 1), seasonal_order=(1, 0, 0, 12)),
}
results, preds, report = {}, {}, []
for name, spec in specs.items():
    res = SARIMAX(y_train, exog=X_train, **spec).fit(disp=False)
    fc = res.get_forecast(steps=h, exog=X_test)
    pred = fc.predicted_mean
    lb_p = acorr_ljungbox(res.resid.iloc[13:], lags=[12])["lb_pvalue"].iloc[0]   # 차분 초기값 구간 제외
    results[name], preds[name] = res, fc
    report.append({"모델": name, "AIC": res.aic, "BIC": res.bic,
                   "RMSE": root_mean_squared_error(y_test, pred),
                   "MAPE(%)": mean_absolute_percentage_error(y_test, pred) * 100,
                   "Ljung-Box p(12)": lb_p})
report = pd.DataFrame(report).set_index("모델").round(3)
print("\n", report)

# %% [markdown]
# # ===== 5. 테스트 구간 예측 그림 (95% 신뢰구간) =====

# %%
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(y.loc["1990":], color="black", label="실제값")
for (name, fc), c in zip(preds.items(), ["tab:blue", "tab:red"]):
    ci = fc.conf_int()
    ax.plot(fc.predicted_mean, color=c, label=name)
    ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], color=c, alpha=0.12)
ax.axvline(y_test.index[0], color="gray", ls="--")
ax.set_title(f"푸리에 외생변수 SARIMAX 예측 (K={best_K}, 테스트 {h}개월)")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# # ===== 6. 선택 모델 잔차 진단 =====

# %%
best_name = report["AIC"].idxmin()
print(f"\n최종 선택 (AIC 기준) : {best_name}")
print(results[best_name].summary().tables[1])
results[best_name].plot_diagnostics(figsize=(12, 7))
plt.tight_layout()
plt.show()

# %%
# 시계열 데이터 평가 (AIC, BIC)
auto_model = auto_arima(
    y=y_train,
    X=X_train,
    seasonal=True,
    m=12,
    stepwise = True,
    suppress_warnings=True,
    error_action="ignore"
)
auto_pred = auto_model.predict(n_periods=h , X=X_test)
print("auto_arima RMSE:", round(root_mean_squared_error(y_test, auto_pred),3))

# %%
DATA_PATH = '/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/stock_px.csv'
data = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)   # 첫 열(날짜)을 DatetimeIndex로
data.index.name = 'Date'
data.info()
prices = data['MSFT']                                          # 날짜 인덱스를 가진 Series

# %%
window = 20
n_std = 2 # 표준편차의 2배수 내에 가격변동폭
center_line = prices.rolling(window=window).mean()
upper_band = center_line + n_std * prices.rolling(window=window).std()
lower_band = center_line - n_std * prices.rolling(window=window).std()

# %%
# signals = []
# for i in range(len(prices)):
#   if prices[i] > upper_band[i]:
#     signals.append(1)            # 판매시그널
#   elif prices[i] < lower_band[i]:
#     signals.append(-1)           # 구매시그널
#   else:
#     signals.append(0)
# print(signals)

# %%
# 벡터 버전 (같은 결과, 훨씬 빠름)
signals = pd.Series(
    np.select([prices > upper_band, prices < lower_band], [1, -1], default=0),
    index=prices.index, name="signal",
)

# 새로 밴드 밖으로 나간 날만 (연속 신호 제거)
entries = signals[(signals != 0) & (signals != signals.shift())]
print(entries.value_counts())      # 1: 60, -1: 47

# %%
compare = pd.DataFrame({"Original" : prices, 'center_line':center_line,
                        'upper': upper_band, 'lower':lower_band})
compare.plot()

# %%
compare = pd.DataFrame({"Original": prices, "center_line": center_line,
                        "upper": upper_band, "lower": lower_band})

sub = compare.loc["2008"]                     # 1년만 잘라서 보기
sg = signals.loc["2008"]

ax = sub.plot(figsize=(12, 4), lw=1,
              style={"Original": "k-", "center_line": "b-", "upper": "r--", "lower": "g--"})
ax.fill_between(sub.index, sub["lower"], sub["upper"], alpha=0.1)        # 밴드 영역 음영
ax.scatter(sg[sg == 1].index,  sub.loc[sg == 1,  "Original"], marker="v", color="red",   zorder=3, label="sell")
ax.scatter(sg[sg == -1].index, sub.loc[sg == -1, "Original"], marker="^", color="green", zorder=3, label="buy")
ax.set_title("MSFT 볼린저 밴드 (2008)")
ax.legend()
plt.tight_layout()
plt.show()
