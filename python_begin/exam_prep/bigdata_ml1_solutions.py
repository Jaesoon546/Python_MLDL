# 빅데이터분석기사 형식 대비 문제 풀이 (학습노트 #exam) — 머신러닝 1~4일차(12/22~28) 기반, 직접 만든 예제
# 학습노트에 실린 코드를 순서대로 모은 파일이에요. 인터넷 없이 실행되고, result.csv를 실행 폴더에 저장해요.

# ===== 작업형 1유형 준비 =====
import numpy as np, pandas as pd
from sklearn.datasets import load_wine, load_diabetes, load_breast_cancer
wine = load_wine(as_frame=True).frame        # 178행, 13개 특성 + target(0·1·2)

# 4번용: hue에 결측을 넣은 데이터
wine_na = wine[["target", "hue"]].copy()
wine_na.loc[wine_na.index % 7 == 3, "hue"] = np.nan          # 25개 결측

# 5번용: 하루 매출 데이터 (date는 문자열)
days = pd.date_range("2025-01-01", "2025-12-31")
sales = pd.DataFrame({"date": days.strftime("%Y-%m-%d"),
                      "sales": np.random.default_rng(42).integers(100, 1000, len(days))})

# ===== 작업형 1유형 풀이 =====
# 1) 13.39
df = wine.copy()
s = df["alcohol"].sort_values(ascending=False)
df.loc[s.index[:10], "alcohol"] = s.iloc[9]                  # 10번째 값 14.22로 바꿈
print(round(df.loc[df["proline"] >= df["proline"].median(), "alcohol"].mean(), 2))

# 2) 4   (Q1 88, Q3 107, IQR 19 → 경계 59.5, 135.5)
q1, q3 = wine["magnesium"].quantile([0.25, 0.75]); iqr = q3 - q1
print(((wine["magnesium"] < q1 - 1.5*iqr) | (wine["magnesium"] > q3 + 1.5*iqr)).sum())

# 3) 2.2   (품종 0: 2.982, 1: 2.081, 2: 0.781 → 2.20)
g = wine.groupby("target")["flavanoids"].mean()
print(round(g.max() - g.min(), 2))

# 4) 0.947   (품종별 중앙값 0: 1.06, 1: 1.01, 2: 0.66)
filled = wine_na["hue"].fillna(wine_na.groupby("target")["hue"].transform("median"))
print(round(filled.mean(), 3))

# 5) 6787   (12월)
sales["date"] = pd.to_datetime(sales["date"])
weekend = sales[sales["date"].dt.dayofweek >= 5]             # 월=0 … 토=5, 일=6
print(weekend.groupby(weekend["date"].dt.month)["sales"].sum().max())

# ===== 작업형 2유형 ① 분류(ROC-AUC) =====
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

# (시험에서는 pd.read_csv로 train·test가 주어짐 — 여기서는 내장 데이터를 나눠 재현)
bc = load_breast_cancer(as_frame=True).frame
idx = np.random.default_rng(0).permutation(len(bc))
train = bc.iloc[idx[:455]].reset_index(drop=True)
test = bc.iloc[idx[455:]].drop(columns="target").reset_index(drop=True)

# 1. 분리
X = train.drop(columns="target"); y = train["target"]
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 2. 모델 2개 검증 비교
models = {"lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
          "rf": RandomForestClassifier(n_estimators=200, random_state=42)}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(name, round(roc_auc_score(y_val, m.predict_proba(X_val)[:, 1]), 4))   # lr 1.0, rf 0.9927

# 3. 선택 모델 튜닝 (GridSearchCV는 마지막에 train 전체로 다시 학습)
gs = GridSearchCV(models["lr"], {"logisticregression__C": [0.01, 0.1, 1, 10]}, cv=5, scoring="roc_auc")
gs.fit(X, y)
print(gs.best_params_, round(gs.best_score_, 4))             # C=0.1, 0.9955

# 4. 예측·저장
pred = gs.predict_proba(test)[:, 1]                          # 열 순서는 gs.classes_ = [0, 1]
pd.DataFrame({"pred": pred}).to_csv("result.csv", index=False)
print(pd.read_csv("result.csv").shape)                       # (114, 1)

# ===== 작업형 2유형 ② 회귀(RMSE) =====
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

D = load_diabetes(as_frame=True, scaled=False).frame
idx = np.random.default_rng(1).permutation(len(D))
train = D.iloc[idx[:350]].reset_index(drop=True)
test = D.iloc[idx[350:]].drop(columns="target").reset_index(drop=True)

X = train.drop(columns="target"); y = train["target"]
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)   # 회귀는 stratify 없음

models = {"linear": make_pipeline(StandardScaler(), LinearRegression()),
          "lasso": make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=42)),
          "rf": RandomForestRegressor(n_estimators=300, random_state=42)}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(name, round(mean_squared_error(y_val, m.predict(X_val)) ** 0.5, 2))   # 51.82 / 51.47 / 54.35

best = models["lasso"].fit(X, y)                             # 전체 train으로 다시 학습
pd.DataFrame({"pred": best.predict(test)}).to_csv("result.csv", index=False)
print(pd.read_csv("result.csv").shape)                       # (92, 1)

# ===== 작업형 2유형 ③ 데이터 =====
rng = np.random.default_rng(7); n = 1000
cust = pd.DataFrame({
    "id": np.arange(1, n + 1),
    "age": rng.integers(20, 70, n).astype(float),
    "visits": rng.poisson(5, n).astype(float),
    "region": rng.choice(["대전", "서울", "부산"], n, p=[.4, .4, .2]),
    "grade": rng.choice(["일반", "우수"], n, p=[.7, .3])})
z = -1.2 + 0.04*(cust["age"] - 45) - 0.35*(cust["visits"] - 5) + 0.9*(cust["region"] == "부산") - 1.0*(cust["grade"] == "우수")
cust["churn"] = (rng.random(n) < 1/(1 + np.exp(-z))).astype(int)      # 1 = 이탈
cust.loc[rng.choice(n, 80, replace=False), "age"] = np.nan            # 결측
train = cust.iloc[:800].reset_index(drop=True)
answer = cust.iloc[800:]["churn"].to_numpy()                          # 시험에서는 볼 수 없는 정답
test = cust.iloc[800:].drop(columns="churn").reset_index(drop=True)
test.loc[0, "region"] = "제주"                                         # train에 없는 범주

# ===== 작업형 2유형 ③ 결측·범주형(macro F1) =====
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score

print(train.isna().sum())                                    # age 결측 확인
print(train["churn"].value_counts(normalize=True))           # 클래스 비율 확인

X = train.drop(columns=["id", "churn"]); y = train["churn"]  # id는 특성이 아님
num = ["age", "visits"]; cat = ["region", "grade"]
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    (OneHotEncoder(handle_unknown="ignore"), cat))           # 처음 보는 범주("제주")는 모두 0

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
models = {"lr": LogisticRegression(max_iter=1000),
          "lr_bal": LogisticRegression(max_iter=1000, class_weight="balanced"),
          "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42)}
for name, m in models.items():
    pipe = make_pipeline(prep, m).fit(X_tr, y_tr)
    print(name, round(f1_score(y_val, pipe.predict(X_val), average="macro"), 3))   # 0.646 / 0.618 / 0.605

final = make_pipeline(prep, models["lr"]).fit(X, y)
pred = final.predict(test.drop(columns="id"))                # F1은 확률이 아니라 0/1을 제출
pd.DataFrame({"pred": pred}).to_csv("result.csv", index=False)
print(pd.read_csv("result.csv").shape)                       # (200, 1)

# ===== 작업형 2유형 ④ 악성 찾기(재현율) =====
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import confusion_matrix, recall_score

bc = load_breast_cancer(as_frame=True).frame
bc["cancer"] = (bc["target"] == 0).astype(int)               # 악성(0)을 1로 뒤집기
X = bc.drop(columns=["target", "cancer"]); y = bc["cancer"]  # target을 남기면 정답이 새어 들어감
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

rs = RandomizedSearchCV(RandomForestClassifier(n_estimators=100, random_state=42),
                        {"max_depth": [None, 5, 10], "min_samples_leaf": [1, 2, 5, 10],
                         "max_features": ["sqrt", "log2"], "class_weight": [None, "balanced"]},
                        n_iter=10, cv=3, scoring="recall", random_state=42, n_jobs=-1)
rs.fit(X_tr, y_tr)
print(rs.best_params_, round(rs.best_score_, 3))             # nan이 아닌지 확인  0.932

pred = rs.predict(X_te)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()        # 행 = 실제, 열 = 예측
print(tn, fp, fn, tp)                                        # 104 3 5 59
print(round(tp / (tp + fn), 3), round(recall_score(y_te, pred), 3))   # 0.922 0.922

# ===== 작업형 2유형 ⑤ XGBoost 조기 종료 =====
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=42)

model = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3,
                      subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                      early_stopping_rounds=30, random_state=42)
model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)

print(model.best_iteration + 1)                                          # 169
print(round(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]), 4))    # 0.9911

# ===== 마할라노비스 거리로 이상치 찾기 =====
from sklearn.datasets import load_wine
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2

wine = load_wine(as_frame=True).frame
X = wine.loc[wine["target"] == 1, ["alcohol", "malic_acid", "color_intensity"]].values

mean = X.mean(axis=0)
inv_cov = np.linalg.inv(np.cov(X, rowvar=False))        # 열이 변수
d = np.array([mahalanobis(x, mean, inv_cov) for x in X])

limit = np.sqrt(chi2.ppf(0.975, df=X.shape[1]))         # 변수 3개
print(round(limit, 2), (d > limit).sum(), round(d.max(), 2))   # 3.06 3 4.1

# ===== 작업형 3유형 준비 =====
dia = load_diabetes(as_frame=True, scaled=False).frame       # 442명, target은 1년 후 진행 정도
dia["high"] = (dia["target"] > dia["target"].median()).astype(int)     # 중앙값(140.5) 초과면 1
dia["obese"] = (dia["bmi"] >= 30).astype(int)

# ===== 3유형 1번 t-검정 =====
from scipy import stats
g1 = dia.loc[dia["sex"] == 1, "target"]; g2 = dia.loc[dia["sex"] == 2, "target"]
print(round(stats.levene(g1, g2).pvalue, 3))                 # (1) 0.423 → 등분산 가정 가능
t = stats.ttest_ind(g1, g2, equal_var=True)
print(round(t.statistic, 3))                                 # (2) -0.904
print(round(t.pvalue, 3))                                    # (3) 0.366 → (4) 0.05보다 크므로 채택(기각 못함)

# ===== 3유형 2번 다중회귀 =====
import statsmodels.formula.api as smf
ols = smf.ols("target ~ bmi + bp + s5", data=dia).fit()
print(round(ols.params["bmi"], 3))                           # (1) 6.5
print(round(ols.rsquared, 3))                                # (2) 0.48
print(ols.pvalues["bp"] < 0.05)                              # (3) True (p = 0.00004) → 유의함
new = pd.DataFrame({"bmi": [30], "bp": [100], "s5": [5.0]})
print(round(ols.predict(new)[0], 2))                         # (4) 198.3

# ===== 3유형 3번 로지스틱 회귀 =====
logit = smf.logit("high ~ bmi + bp + s5", data=dia).fit(disp=0)
print(round(np.exp(logit.params["bmi"]), 3))                 # (1) 1.192
print(round(np.exp(5 * logit.params["bmi"]), 3))             # (2) 2.408  (= 1.192의 5제곱, 5배가 아님)
print(round(-2 * logit.llf, 3))                              # (3) 448.522
acc = ((logit.predict(dia) >= 0.5).astype(int) == dia["high"]).mean()
print(round(acc, 3))                                         # (4) 0.738

# ===== 3유형 4번 카이제곱 =====
table = pd.crosstab(dia["obese"], dia["high"])               # [[201, 142], [20, 79]]
res = stats.chi2_contingency(table)                          # 2×2라 연속성 보정이 기본 적용
print(round(res.statistic, 3))                               # (1) 43.787
print(res.pvalue < 0.05, res.dof)                            # (2) True (p ≈ 3.7e-11), 자유도 1
print(res.expected_freq[1, 1])                               # (3) 49.5  (= 99 × 221 / 442)
