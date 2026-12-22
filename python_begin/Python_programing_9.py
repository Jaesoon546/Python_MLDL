# 2026-12-22 Python 머신러닝·딥러닝 9일차 — 머신러닝 1일차: 선형 회귀·규제·다항 회귀·GridSearchCV
# Drive의 Colab 노트북 01_regression.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, %magic)은 주석으로 바꿨어요.
#
# 흐름: LinearRegression(fit·coef_·predict)·회귀선 → 당뇨 데이터 회귀(MSE·R²) → Lasso·LassoCV
#       → PolynomialFeatures·파이프라인·RidgeCV → x·sin(x) 다항 회귀 비교(3·4·5차) → 계수·MSE·R² 표
#       → set_params(단계__파라미터) → GridSearchCV(섞지 않은 cv=5 vs KFold shuffle) → 회귀식 출력


# %% [markdown]
# # 20261222 AI 파이썬 9회차

# %%
# 한글 폰트 설치·등록 → 테마 설정 (Colab 런타임을 새로 시작할 때마다 실행)
# !apt-get update -qq
# !apt-get install fonts-nanum* -qq

import matplotlib.font_manager as fm
import seaborn as sns

import os
NANUM = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
if os.path.exists(NANUM):                     # 폰트가 없는 환경에서도 실행되도록 확인 추가
    fe = fm.FontEntry(fname=NANUM, name='NanumGothic')
    fm.fontManager.ttflist.insert(0, fe)      # 1) 폰트 등록

sns.set_theme(style="whitegrid", font_scale=1.4,       # 2) 테마 + 한글 설정
              rc={"font.family": "NanumGothic", "axes.unicode_minus": False})

# %%
# scipy + toolkits = scikits-learn : ML
from sklearn.linear_model import LinearRegression   # 선형회귀
import numpy as np
import matplotlib.pyplot as plt
X = np.array([[1],[2],[3],[4],[5]])                 # 독립변수
y = np.array([2,4,6,8,10])                          # 종속변수
model = LinearRegression()
model.fit(X, y)
print("추정된 기울기(coef):", model.coef_)          # 계수
print("추정된 절편 (intercept):", model.intercept_) # 절편
X_new = np.array([[6],[7],[8]])
y_pred = model.predict(X_new)
print("새로운 입력에 대한 예측값:", y_pred)

# %%
plt.scatter(X, y, color="blue", label = "학습데이터")
plt.plot(X, model.predict(X), color="red", label="추정된 회귀선")
plt.scatter(X_new, y_pred, color="green", marker="x", s=100, label="새로운 예측값")

plt.title("Estimator vs Predictor", fontsize = 16)
plt.xlabel("X 값", fontsize = 16)
plt.ylabel("y 값", fontsize = 16)
X_ext = np.vstack([X[-1:], X_new])       # 5, 6, 7, 8
plt.plot(X_ext, model.predict(X_ext), color="red", linestyle="--", label="외삽 구간")
plt.legend(fontsize = 14)
plt.grid(True)
plt.show()

# %%
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
diabetes_X, diabetes_y = datasets.load_diabetes(return_X_y=True)
diabetes_X.shape, diabetes_y.shape

# %%
diabetes = datasets.load_diabetes()
diabetes.feature_names   # s1~s6은 혈청 검사값(s6 = 혈당). 참고: 당뇨 바이오마커로는 당화혈색소(HbA1c)가 대표적이지만 이 데이터에는 없음

# %%
X_train, X_test, y_train, y_test = train_test_split(
    diabetes_X, diabetes_y, random_state=0)
regr = linear_model.LinearRegression()
regr.fit(X_train, y_train)
diabetes_y_pred = regr.predict(X_test)
print("Coefficients: \n", regr.coef_)
print("Mean squared error: %.2f" % mean_squared_error(y_test,
                                                      diabetes_y_pred))
print("결정계수: %.2f" % r2_score(y_test, diabetes_y_pred))
print(regr.score(X_test, y_test))

# %%
# <class 'numpy.ndarray'> sklearn
print(type(diabetes_y))
np.unique(diabetes_y)  # 연속적 수치 (범주형이 아님 -> 회귀)

# %%
import pandas as pd
df = pd.DataFrame(data=np.c_[diabetes_X, diabetes_y],
                  columns=diabetes.feature_names + ['target'])
print(df.shape)      # (442, 11)
df.head()

# %%
from sklearn.linear_model import Lasso
X_train, X_test, y_train, y_test = train_test_split(
    diabetes_X, diabetes_y, random_state=42)
alpha = 1.0
lasso = Lasso(alpha = alpha)
lasso.fit(X_train, y_train)
y_pred = lasso.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"(MSE) : {mse:.2f}")

# %%
from sklearn.linear_model import LassoCV
lasso_cv = LassoCV(cv=5, random_state=0).fit(X_train, y_train)
print(lasso_cv.alpha_, lasso_cv.score(X_test, y_test))   # 0.005, R² 0.487

# %%
from sklearn.preprocessing import PolynomialFeatures
X = np.arange(6).reshape(3,2)
print(X)
poly = PolynomialFeatures(2)
poly.fit_transform(X)

# %%
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

model = make_pipeline(
    PolynomialFeatures(2, include_bias=False),
    StandardScaler(),                         # 규제 전에 스케일 맞추기
    RidgeCV(alphas=np.logspace(-2, 4, 30)),   # alpha는 학습 데이터 안에서 선택
)
model.fit(X_train, y_train)
print(model.score(X_test, y_test))            # 0.506

# %%
def f(x):
  return x * np.sin(x)
x_plot = np.linspace(0,10,100)
x = np.linspace(0, 10, 100)
rng = np.random.RandomState(0)
rng.shuffle(x)
x = np.sort(x[:20])
y= f(x)

# %%
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

X = x[:, np.newaxis] #(20,1)
X_plot = x_plot[:, np.newaxis]
print(X.shape, X_plot.shape, y.shape)    # (20, 1) (100, 1) (20,)

colors = ['teal', 'yellowgreen', 'gold']
lw = 2                                                    # 선 굵기

plt.plot(x_plot, f(x_plot), color='cornflowerblue', linewidth=lw, label='ground truth')
plt.scatter(x, y, color='navy', s=30, marker='o', label='training points')

for color, degree in zip(colors, [3, 4, 5]):              # 색과 차수를 짝지음
    model = make_pipeline(PolynomialFeatures(degree), Ridge(alpha=1e-3))
    model.fit(X, y)                                       # 2차원 X로 학습
    plt.plot(x_plot, model.predict(X_plot), color=color, linewidth=lw,
             label=f'degree {degree}')

plt.legend(loc='lower left')
plt.show()

# %%
ridge_model = model.named_steps["ridge"]
names = model.named_steps["polynomialfeatures"].get_feature_names_out(["x"])
print(pd.Series(ridge_model.coef_, index=names).round(3))
print("절편:", ridge_model.intercept_.round(3))

# %%
from sklearn.metrics import mean_squared_error, r2_score

rows, models = [], {}
for degree in [3, 4, 5]:
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False), Ridge(alpha=1e-3))
    model.fit(X, y)
    models[degree] = model                      # 나중에 다시 쓰도록 저장

    ridge = model.named_steps["ridge"]
    names = model.named_steps["polynomialfeatures"].get_feature_names_out(["x"])
    print(f"\n[{degree}차] 절편: {ridge.intercept_:.3f}")
    print(pd.Series(ridge.coef_, index=names).round(3).to_string())

    y_fit, y_curve = model.predict(X), model.predict(X_plot)
    rows.append({"차수": degree,
                 "학습 MSE": mean_squared_error(y, y_fit),
                 "학습 R2": r2_score(y, y_fit),
                 "곡선 MSE": mean_squared_error(f(x_plot), y_curve),
                 "곡선 R2": r2_score(f(x_plot), y_curve)})

print(pd.DataFrame(rows).set_index("차수").round(3))

# %%
x0 = 5
coef = models[4].named_steps["ridge"].coef_
print(sum((i + 1) * c * x0**i for i, c in enumerate(coef)))   # x=5에서 4차 곡선의 기울기

# %%
pipeline = model
pipeline.set_params(ridge__alpha=10)    # ✓ 밑줄 두 개
pipeline.fit(X,y)

# %%
from sklearn.model_selection import GridSearchCV
param_grid = {
    "polynomialfeatures__degree" : [2,4,3],
    "ridge__alpha" : [0.1, 1, 10]
}
# 주의: x가 정렬돼 있는데 cv=5는 섞지 않고 구간째 나눔 → 모든 조합의 R²가 음수(-23.4). 다음 셀에서 KFold(shuffle=True)로 수정
grid = GridSearchCV(pipeline, param_grid, cv=5)
grid.fit(X,y)
print("최적 파라미터:", grid.best_params_)

# %%
from sklearn.model_selection import GridSearchCV, KFold

cv = KFold(n_splits=5, shuffle=True, random_state=0)
grid = GridSearchCV(pipeline, param_grid, cv=cv)
grid.fit(X, y)
print("최적 파라미터:", grid.best_params_)
print("CV 평균 R²:", round(grid.best_score_, 3))

# %%
grid.best_score_

# %%
grid.best_params_

# %%
grid.n_splits_

# %%
# LinearRegression 모델 구성 그리고 회귀식 작성
from sklearn.linear_model import LinearRegression

X = np.array([[0, 0], [1, 1], [2, 2]])    # 샘플 3개, 특성 2개
y = np.array([0, 1, 2])

# LinearRegression 모델 구성
reg = LinearRegression()
reg.fit(X, y)

print("기울기(coef):", reg.coef_)                       # [0.5 0.5]
print("절편(intercept):", round(reg.intercept_, 4))     # 0.0
print("결정계수(R2):", reg.score(X, y))                 # 1.0

# 회귀식
terms = " ".join(f"{c:+.2f}*x{i}" for i, c in enumerate(reg.coef_, start=1))
print(f"회귀식: y = {reg.intercept_:.2f} {terms}")      # y = 0.00 +0.50*x1 +0.50*x2
