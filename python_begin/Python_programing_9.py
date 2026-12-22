# 2026-12-22 Python 머신러닝·딥러닝 9일차 — 머신러닝 1일차: 선형 회귀·규제·다항 회귀·GridSearchCV·스케일링·거리
# Drive의 Colab 노트북 01_regression.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, %magic)은 주석으로 바꿨어요.
#
# 흐름: LinearRegression(fit·coef_·predict)·회귀선 → 당뇨 데이터 회귀(MSE·R²) → Lasso·LassoCV
#       → PolynomialFeatures·파이프라인·RidgeCV → x·sin(x) 다항 회귀 비교(3·4·5차) → 계수·MSE·R² 표
#       → set_params(단계__파라미터) → GridSearchCV(섞지 않은 cv=5 vs KFold shuffle) → 회귀식 출력
#       → 캘리포니아 집값 회귀 → 스케일링 네 가지 비교·iris 표준화·MinMax·역변환 → normalize(L2·L1) → 거리·피어슨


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

# %%
# LinearRegression 모델을 구성 . 설명력을 출력
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

california = fetch_california_housing()                      # 처음 한 번은 인터넷에서 내려받음
print(california.data.shape, california.feature_names)       # (20640, 8)

X_train, X_test, y_train, y_test = train_test_split(
    california.data, california.target, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("학습 설명력(R2):", round(model.score(X_train, y_train), 3))
print("테스트 설명력(R2):", round(r2_score(y_test, y_pred), 3))
print("RMSE:", round(mean_squared_error(y_test, y_pred) ** 0.5, 3))
print(pd.Series(model.coef_, index=california.feature_names).round(4))
print("절편:", round(model.intercept_, 3))

# %%
from sklearn.preprocessing import scale, robust_scale, minmax_scale, maxabs_scale

cal = pd.DataFrame(california.data, columns=california.feature_names)
cols = ["MedInc", "AveOccup"]              # 비교적 고른 열 / 극단값이 큰 열
scalers = {"원본": lambda a: a, "scale": scale, "robust_scale": robust_scale,
           "minmax_scale": minmax_scale, "maxabs_scale": maxabs_scale}

# 1) 숫자로 비교
rows = []
for col in cols:
    for name, func in scalers.items():
        v = pd.Series(func(cal[col].to_numpy()))
        rows.append({"열": col, "방법": name, "평균": v.mean(), "표준편차": v.std(ddof=0),
                     "중앙값": v.median(), "IQR": v.quantile(.75) - v.quantile(.25),
                     "최소": v.min(), "최대": v.max()})
print(pd.DataFrame(rows).set_index(["열", "방법"]).round(3))

# 2) 그림으로 비교
fig, axes = plt.subplots(len(cols), len(scalers), figsize=(18, 6))
for i, col in enumerate(cols):
    for j, (name, func) in enumerate(scalers.items()):
        ax = axes[i, j]
        ax.hist(func(cal[col].to_numpy()), bins=50, color="steelblue")
        ax.set_title(f"{col} · {name}", fontsize=12)
        ax.tick_params(labelsize=9)
plt.tight_layout()
plt.show()

# %%
import seaborn as sns
from sklearn.datasets import load_iris
iris = load_iris()
print(type(iris))

data1 = iris.data
print(data1.shape)
data2 = scale(iris.data)
print("전처리전 mean:", np.mean(data1, axis=0))
print("전처리전 std:", np.std(data1, axis=0))
print("전처리후 mean:", np.mean(data2, axis=0))
print("전처리후 std:", np.std(data2, axis=0))

# 주의: 열 하나만 넣으면 x축이 행 번호가 됨 → 분포 비교는 다음 셀의 histplot으로
sns.jointplot(data1[:,0])
plt.show()
sns.jointplot(data2[:,0])
plt.show()

# %%
# 한 열의 분포를 전후로 비교
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data1[:, 0], kde=True, bins=10, ax=axes[0])
axes[0].set_title("전처리 전: sepal length")
sns.histplot(data2[:, 0], kde=True, bins=10, ax=axes[1])
axes[1].set_title("전처리 후: scale")
plt.tight_layout()
plt.show()

# 두 특성의 관계를 보려면 x와 y를 모두 지정
sns.jointplot(x=data1[:, 0], y=data1[:, 1])
plt.show()

# %%
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(data1)
data2 = scaler.transform(data1)
print(data1.std(), data2.std())
data3 = scaler.fit_transform(data1)
data3.std()

# %%
scaler.inverse_transform(data3).std()

# %%
restored = scaler.inverse_transform(data3)
print(np.allclose(restored, data1))    # True

# %%
from sklearn.preprocessing import MinMaxScaler
data1 = iris.data
minmax = MinMaxScaler()
res = minmax.fit_transform(data1)   # ✓ transform
res[0,:]

# %%
print(minmax.data_min_, minmax.data_max_)        # 저장된 기준값
print(res.min(axis=0), res.max(axis=0))          # [0. 0. 0. 0.] [1. 1. 1. 1.]

# %%
print(np.allclose(minmax.inverse_transform(res), data1))

# %%
from sklearn import preprocessing
X = [[1.,-1.,2.],
     [2.,0.,0.],
     [0.,1.,-1.]]

X_normalized = preprocessing.normalize(X, norm="l2")
X_normalized

# %%
X = np.array(X)
norm = np.sqrt(np.sum(X[0,:] ** 2))
print(X[0,:])
X[0,:]/norm

# %%
norms = np.linalg.norm(X, axis=1, keepdims=True)   # (3, 1)
print(np.allclose(X / norms, X_normalized))        # True

# %%
X_normalized = preprocessing.normalize(X, norm="l1")
X_normalized

# %%
normalized = preprocessing.Normalizer().fit(X)
normalized.transform(X)

# %%
# 거리값
from scipy.spatial import distance
a = np.array([1,0,0,0,1,1,1])
b = np.array([0,0,1,0,0,1,0])
print(distance.euclidean(a,b))
dist = np.linalg.norm(a-b)
print(dist)

print("Manhattan:", distance.cityblock(a,b))
print("cosine:", distance.cosine(a,b))

# %%
# ===== 두 벡터 사이의 거리 =====
import numpy as np
from scipy.spatial import distance

a = np.array([1, 0, 0, 0, 1, 1, 1])
b = np.array([0, 0, 1, 0, 0, 1, 0])
print("a - b:", a - b)                                      # [ 1  0 -1  0  1  0  1] → 다른 자리 4개

# 1) 유클리드(L2): 직선 거리 = √(차이 제곱의 합) = √4. 큰 차이에 민감, 연속값에 주로 사용
print("Euclidean:", distance.euclidean(a, b))               # 2.0
print("Euclidean(norm):", np.linalg.norm(a - b))            # 2.0 (차이 벡터의 길이 = 같은 계산)

# 2) 맨해튼(L1): 차이 절댓값의 합 = 1+1+1+1. 큰 차이 하나에 덜 끌려감
print("Manhattan:", distance.cityblock(a, b))               # 4

# 3) 체비쇼프(L∞): 차이 중 가장 큰 값 하나
print("Chebyshev:", distance.chebyshev(a, b))               # 1

# 4) 코사인 거리: 1 - 코사인 유사도. 크기는 무시하고 방향만 비교 (문서, 임베딩, 추천)
print("Cosine 거리:", round(distance.cosine(a, b), 4))      # 0.6464 (0이면 같은 방향)
cos_sim = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))   # 내적 1 / (2 × √2)
print("Cosine 유사도:", round(cos_sim, 4))                  # 0.3536 (= 1 - 0.6464)

# 5) 해밍: 값이 다른 자리의 비율 = 4/7. 0/1 데이터, 코드 비교
print("Hamming:", round(distance.hamming(a, b), 4))         # 0.5714

# 6) 자카드: 둘 다 0인 자리는 빼고, 다른 자리의 비율 = 4/5. 0이 대부분인 데이터(구매 이력, 증상 유무)
print("Jaccard:", distance.jaccard(a.astype(bool), b.astype(bool)))   # 0.8

# 7) L2 정규화 후에는 유클리드² = 2 × 코사인 거리
ua, ub = a / np.linalg.norm(a), b / np.linalg.norm(b)
print("관계 확인:", np.isclose(distance.euclidean(ua, ub) ** 2, 2 * distance.cosine(a, b)))   # True

# 주의: 거리 종류가 다르면 값의 크기를 서로 비교하지 않음 (같은 거리로 여러 쌍을 비교)
# 주의: KNN·K-평균처럼 거리를 쓰는 모델은 먼저 스케일링

# %%
from scipy import stats

# 8) 피어슨 상관계수: 두 벡터가 함께 오르내리는 정도 (-1 ~ 1). 각자의 평균을 뺀 뒤 구한 코사인 유사도
r, p = stats.pearsonr(a, b)
print("Pearson r:", round(r, 4), " p값:", round(p, 4))      # -0.0913, 0.8457 → 선형 관계가 있다고 보기 어려움
print("Pearson(np):", round(np.corrcoef(a, b)[0, 1], 4))    # -0.0913 (같은 값)

# 9) 상관 거리 = 1 - 피어슨 상관계수 (0 ~ 2). 0이면 완전히 같이 움직임, 1이면 무상관, 2면 정반대
print("Correlation 거리:", round(distance.correlation(a, b), 4))   # 1.0913
print("관계 확인:", np.isclose(distance.cosine(a - a.mean(), b - b.mean()),
                             distance.correlation(a, b)))          # True
