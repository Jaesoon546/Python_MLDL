# 2026-12-17 Python 머신러닝·딥러닝 8일차 — VAR와 공적분 & VECM
# Drive의 Colab 노트북 08_VAR.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, %magic)은 주석으로 바꿨어요.
#
# 흐름: FRED 다운로드(실패 시 macrodata 대체) → 원시·로그·차분 ADF → VAR 시차 선택·적합
#       → 그레인저 인과 → 예측·역변환 → interest_inflation: 단위근 → VECM 시차 → Johansen rank
#       → 모델 자동 선택(차분 VAR / VECM / 수준 VAR) → beta·alpha 해석 → 그레인저·IRF


# %% [markdown]
# # 20261217 직업훈련 AI파이썬 8회차

# %%
import os, warnings
import numpy as np
import pandas as pd
import pandas_datareader.data as web
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from sklearn.metrics import root_mean_squared_error

warnings.filterwarnings("ignore")          # 날짜 빈도 없음(ValueWarning), KPSS p값 범위 경고 숨김
plt.rcParams["axes.unicode_minus"] = False
# Colab 한글 폰트: !apt-get -qq install fonts-nanum 후 plt.rc("font", family="NanumGothic")

DATA_PATH = "/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data"
if not os.path.exists(DATA_PATH):
    DATA_PATH = "data"        # 로컬 실행용

# 한글 폰트 설치·등록 → 테마 설정 (Colab 런타임을 새로 시작할 때마다 실행)
# !apt-get update -qq
# !apt-get install fonts-nanum* -qq

import matplotlib.font_manager as fm
import seaborn as sns

fe = fm.FontEntry(fname='/usr/share/fonts/truetype/nanum/NanumGothic.ttf', name='NanumGothic')
fm.fontManager.ttflist.insert(0, fe)          # 1) 폰트 등록

sns.set_theme(style="whitegrid", font_scale=1.4,       # 2) 테마 + 한글 설정
              rc={"font.family": "NanumGothic", "axes.unicode_minus": False})

# %%
# start, end = "2010-01-01", "2024-12-31"
# try:
#     df_raw = web.DataReader(["CUSR0000SAM", "PCU621111621111"], "fred", start, end)   # 숫자 0
#     df_raw.columns = ["med_cpi", "phys_ppi"]       # 의료 CPI, 의사 진료비 PPI
#     df_raw = df_raw.resample("MS").mean().dropna()
#     df_raw = np.log(df_raw)                        # 대체 경로와 같은 스케일(log)
#     print("데이터 다운로드 완료:", df_raw.index.min().date(), "~", df_raw.index.max().date(), len(df_raw))
# except Exception as e:
#     import statsmodels.api as sm
#     mdata = sm.datasets.macrodata.load_pandas().data
#     idx = pd.date_range("1959-03-31", periods=len(mdata), freq="QE")
#     # 주의: 의료 물가가 아닌 대용 변수 (분기, 실질소비·CPI) — 파이프라인 동작 확인용
#     df_raw = pd.DataFrame(
#         {"med_cpi": np.log(mdata["realcons"].values),
#          "phys_ppi": np.log(mdata["cpi"].values)},
#         index=idx,
#     )
#     print(f"FRED 다운로드 실패 ({type(e).__name__}: {e}) → 대체 시계열(분기)로 실행")

# %%
# def fred_csv(series_id, start, end):
#     url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
#     s = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")   # FRED는 결측을 "."로 표기
#     return s.loc[start:end, series_id].astype(float)

# start, end = "2010-01-01", "2024-12-31"
# try:
#     df_raw = pd.concat(
#         {"med_cpi": fred_csv("CUSR0000SAM", start, end),          # 의료 CPI (숫자 0)
#          "phys_ppi": fred_csv("PCU621111621111", start, end)},    # 의사 진료비 PPI
#         axis=1,
#     ).resample("MS").mean().dropna()
#     df_raw = np.log(df_raw)
#     print("데이터 다운로드 완료:", df_raw.index.min().date(), "~", df_raw.index.max().date(), len(df_raw))
# except Exception as e:
#     print(f"FRED 다운로드 실패 ({type(e).__name__}: {e}) → 대체 시계열(분기)로 실행")
#     # ... 기존 macrodata 대체 코드 그대로

# %%
# def get_adf_pvalue(series: pd.Series) -> float:
#   res = adfuller(series.dropna(), autolag ="AIC")
#   return float(res[1])

# %%
# print("\n [원시 수준 계열 ADF p-value]")
# for col in df_raw.columns:
#   print(f"{col} (원시): {get_adf_pvalue(df_raw[col]):.4e}")

# %%
# print("\n [원시 수준 계열 ADF p-value]")
# for col in df_raw.columns:
#     p = get_adf_pvalue(df_raw[col])
#     print(f"{col} (원시): {p:.4e}  →", "정상" if p < 0.05 else "비정상")

# %%
# log_raw = np.log(df_raw)
# print("\n[로그 수준 계열 ADF p-value]")
# for col in log_raw.columns:
#   print(f"{col} (로그) : {get_adf_pvalue(log_raw[col]) :.4e}")

# %%
# # print(df_raw.head())
# df_diff = np.log(df_raw).diff().dropna()

# %%
# df_diff = log_raw.diff().dropna()          # 로그 차분 = 분기 변화율, 첫 행 NaN 제거

# print("\n[1차 차분(로그) ADF p-value]")
# for col in df_diff.columns:
#     pval = adfuller(df_diff[col], autolag="AIC")[1]          # = get_adf_pvalue(df_diff[col])
#     print(f"{col} (차분) : {pval:.4e}  →", "정상" if pval < 0.05 else "비정상")

# %%
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

# 1. 데이터 불러오기 (원래 단위 그대로, log는 아래에서 한 번만)
def fred_csv(series_id, start, end):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    s = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")   # FRED 결측은 "."
    return s.loc[start:end, series_id].astype(float)

start, end = "2010-01-01", "2024-12-31"
try:
    df_raw = pd.concat(
        {"med_cpi": fred_csv("CUSR0000SAM", start, end),          # 의료 CPI
         "phys_ppi": fred_csv("PCU621111621111", start, end)},    # 의사 진료비 PPI
        axis=1,
    ).resample("MS").mean().dropna()
    freq_name = "월"
    print("데이터 다운로드 완료:", df_raw.index.min().date(), "~", df_raw.index.max().date(), len(df_raw))
except Exception as e:
    mdata = sm.datasets.macrodata.load_pandas().data
    idx = pd.date_range("1959-03-31", periods=len(mdata), freq="QE")
    # 주의: 의료 물가가 아닌 대용 변수 (실질소비·CPI, 분기) — 파이프라인 동작 확인용
    df_raw = pd.DataFrame({"med_cpi": mdata["realcons"].values,
                           "phys_ppi": mdata["cpi"].values}, index=idx)
    freq_name = "분기"
    print(f"FRED 다운로드 실패 ({type(e).__name__}: {e}) → 대체 시계열(분기)로 실행")
print(df_raw.head())

# 2. ADF p값 함수
def get_adf_pvalue(series: pd.Series) -> float:
    res = adfuller(series.dropna(), autolag="AIC")
    return float(res[1])

def report(df: pd.DataFrame, title: str) -> None:
    print(f"\n[{title} ADF p-value]")
    for col in df.columns:
        p = get_adf_pvalue(df[col])
        print(f"{col:9s}: {p:.4e}  →", "정상" if p < 0.05 else "비정상")

# 3. 원시 → 로그 → 1차 차분 순서로 검정
report(df_raw, "원시 수준")
log_raw = np.log(df_raw)                     # 스케일 확인: 로그는 여기서 한 번만
report(log_raw, "로그 수준")
df_diff = log_raw.diff().dropna()            # 로그 차분 = 기간 변화율
report(df_diff, f"1차 차분(로그, {freq_name} 변화율)")

# %%
model = VAR(df_diff)
lag_sel = model.select_order(maxlags=6)
print(lag_sel.summary())

# %% [markdown]
# 식 (결과)	유의한 계수 (p < 0.05)	의미
# - med_cpi (실질소비 증가율)
#   + L1.phys_ppi −0.274 (p<0.001)	지난 분기 물가가 오르면 이번 분기 소비 증가율 감소
#   + L1·L2·L3.med_cpi (0.16, 0.23, 0.14)	소비 증가율은 자기 과거를 따라감(관성)
# - phys_ppi (물가 상승률)
#   + L1.med_cpi +0.224 (p<0.001)	지난 분기 소비가 늘면 이번 분기 물가 상승
#   + L1·L2·L3.phys_ppi (0.36, 0.23, 0.28)	물가 상승률의 관성이 강함

# %%
best_lag = max(1, lag_sel.aic if lag_sel.aic is not None else 1)
fitted = model.fit(best_lag)
print(f"\n선택된 시차(p={best_lag})  요약:")
print(fitted.summary())

# %%
causality_12 = fitted.test_causality("med_cpi", ["phys_ppi"], kind="f")
causality_21 = fitted.test_causality("phys_ppi", ["med_cpi"], kind="f")
print(f"\nphys_ppi -> med_cpi 그레인저 인과성 p-value:{causality_12.pvalue:.4f}")
print(f"\nmed_cpi -> nphys_ppi 그레인저 인과성 p-value:{causality_21.pvalue:.4f}")

# %%
forecast_steps = 6
fc = fitted.forecast(df_diff.values[-best_lag:], steps=forecast_steps)
fc_df = pd.DataFrame(fc, columns = [f"{c}_fc" for c in df_diff.columns])
print("\n[향후 6기간 차분 예측값]")
print(fc_df)

# %%
fc_index = pd.date_range(df_diff.index[-1], periods=forecast_steps + 1, freq=df_diff.index.freq or "QE")[1:]
fc_df.index = fc_index                                          # 2009-12-31 ~ 2011-03-31
# ARIMA(d=1)는 모델 내부 차분을 자동으로 되돌리지만, VAR는 밖에서 차분한 데이터를 넣었으므로
# 역변환을 직접 해야 함: 마지막 로그 수준 + 누적 변화율 → exp (log도 직접 되돌림)
last_log = log_raw.iloc[-1]
level_fc = np.exp(last_log.values + fc_df.cumsum().values)
level_fc = pd.DataFrame(level_fc, index=fc_index, columns=df_raw.columns)
print("\n[향후 6기간 수준 예측값]")
print(level_fc.round(2))

# %%
# 요한센 공적분 검정후 VECM 모델을 선택 후 모델 구현
from statsmodels.tsa.vector_ar.vecm import select_order, select_coint_rank, VECM
data = sm.datasets.interest_inflation.load_pandas().data
df = data[['Dp','R']]

# %%
df = data[["Dp", "R"]].copy() # 인플레이션율, 장기금리 (내생변수)
df.index = pd.PeriodIndex.from_fields(year=data["year"].astype(int),
                                      quarter=data["quarter"].astype(int), freq="Q")

# %%
# 단위근 정상성 검정
for col in df.columns:
  p_level = adfuller(df[col])[1]
  p_diff = adfuller(df[col].diff().dropna())[1]
  print(f"{col}: 수준(Level)={p_level: .4f}, 1차 차분 = {p_diff:.4f}")
p_diff

# %%
lag_order = select_order(df, maxlags=10, deterministic="ci")
k_ar_diff = lag_order.aic
k_ar_diff

# %% [markdown]
# - 귀무가설	대립가설	trace 통계량	5% 임계값	판정
# - r = 0 (공적분 없음)	r ≤ 2	17.17	15.49	통계량 > 임계값 → 기각
# - r = 1	r ≤ 2	3.03	3.84	통계량 < 임계값 → 기각 못함 → 멈춤

# %% [markdown]
# - trace 17.17은 임계값 15.49를 조금 넘었어요.
# - method="maxeig"로 돌리면 14.14 vs 14.26으로 아슬아슬하게 rank 0이 나와요.
# - 상수를 빼면(det_order=-1) rank 0이에요.

# %%
# 요한센 검정
rank_test = select_coint_rank(df, det_order=0, k_ar_diff=k_ar_diff, method="trace", signif=0.05)
print(rank_test.summary())

# %%
r = rank_test.rank
k = df.shape[1]

print(f"\n === [4단계] 최종 선택 모델 (RANK r = {r}) ===")
if r == 0:
  print("공적분 관계가 없으므로 '차분 VAR' 모델을 구축합니다")
  model = VAR(df.diff().dropna())
  results = model.fit(k_ar_diff)
elif 0 < r < k:
  print(f"공적분 관계(r = {r})가 존재하므로 'VECM' 모델을 구축합니다")
  model = VECM(df, k_ar_diff=k_ar_diff, coint_rank=r, deterministic="ci")
  results = model.fit()
else :
  print("모든 변수가 정상이므로 '수준 VAR' 모델을 구축합니다 ")
  model = VAR(df)
  results = model.fit(k_ar_diff + 1)

print(results.summary())

# %%
if 0 < r < k:
  beta = results.beta
  coint_const = results.det_coef_coint
  alpha = results.alpha


  print(f"장기 균형 계수(beta): \n {beta.flatten()}")
  print(f"공적분 내 상수항 (c0): \n {coint_const.flatten()}")
  print(f"오차수정 속도 (alpha): \n {alpha.flatten()}")

# %%
if 0 < r < k:
  gc_r_to_dp = results.test_granger_causality(caused="Dp", causing="R")
  print(gc_r_to_dp.summary())
  gc_r_to_r = results.test_granger_causality(caused="R", causing="Dp")
  print(gc_dp_to_r.summary())

  irf = results.irf(periods=10)
  fig = irf.plot(orth = True)
  plt.tight_layout()
