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

# ===== 1. 외생변수: 푸리에 항 =====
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

# ===== 2. 학습/테스트 분할 (마지막 24개월) =====
y = data["M_beer_Prod"].astype(float)
h = 24
y_train, y_test = y.iloc[:-h], y.iloc[-h:]

# ===== 3. K 선택: 학습 데이터의 AIC로 결정 (테스트 RMSE는 참고만) =====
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

# ===== 4. 선택한 K로 두 모델 비교 =====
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

# ===== 5. 테스트 구간 예측 그림 (95% 신뢰구간) =====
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

# ===== 6. 선택 모델 잔차 진단 =====
best_name = report["AIC"].idxmin()
print(f"\n최종 선택 (AIC 기준) : {best_name}")
print(results[best_name].summary().tables[1])
results[best_name].plot_diagnostics(figsize=(12, 7))
plt.tight_layout()
plt.show()
