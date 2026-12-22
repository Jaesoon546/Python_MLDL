# 빅데이터분석기사 형식 대비 문제 풀이 — 머신러닝 1일차(12/22, scikit-learn 구조) 기반
# 학습노트 #bigq 문제의 정답 코드. scikit-learn 내장 데이터를 써서 인터넷 없이 실행돼요.
# 실행하면 작업형 2유형 결과 파일 result.csv(분류)와 result_reg.csv(회귀)가 실행 폴더에 저장돼요.

import numpy as np, pandas as pd
from sklearn.datasets import load_wine, load_diabetes, load_breast_cancer
# ---------- 작업형1 ----------
wine = load_wine(as_frame=True).frame
# 1-1: alcohol 상위 10개 값을 10번째로 큰 값으로 바꾼 뒤, alcohol 13 이상 행의 malic_acid 평균(소수 셋째 자리 반올림)
df = wine.copy()
top10 = df['alcohol'].sort_values(ascending=False)
v10 = top10.iloc[9]
df.loc[top10.index[:10], 'alcohol'] = v10
a11 = round(df.loc[df['alcohol'] >= 13, 'malic_acid'].mean(), 3)
print('1-1', v10, a11)
# 1-2: magnesium IQR 이상치 개수
q1, q3 = wine['magnesium'].quantile([0.25, 0.75]); iqr = q3 - q1
a12 = int(((wine['magnesium'] < q1 - 1.5*iqr) | (wine['magnesium'] > q3 + 1.5*iqr)).sum())
print('1-2', q1, q3, a12)
# 1-3: class별 flavanoids 평균이 가장 큰 class와 가장 작은 class의 평균 차이 (소수 둘째)
g = wine.groupby('target')['flavanoids'].mean()
print('1-3', g.round(3).to_dict(), round(g.max()-g.min(), 2))
# ---------- 작업형2 ----------
bc = load_breast_cancer(as_frame=True).frame
rng = np.random.default_rng(0)
idx = rng.permutation(len(bc)); tr_i, te_i = idx[:455], idx[455:]
train = bc.iloc[tr_i].reset_index(drop=True); test = bc.iloc[te_i].drop(columns='target').reset_index(drop=True)
y_true_test = bc.iloc[te_i]['target'].values
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
X = train.drop(columns='target'); y = train['target']
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
models = {'lr': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
          'rf': RandomForestClassifier(n_estimators=200, random_state=42)}
for n, m in models.items():
    m.fit(X_tr, y_tr); print('2', n, round(roc_auc_score(y_val, m.predict_proba(X_val)[:, 1]), 4))
gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                  {'logisticregression__C': [0.01, 0.1, 1, 10]}, cv=5, scoring='roc_auc')
gs.fit(X, y); print('2 gs', gs.best_params_, round(gs.best_score_, 4))
pred = gs.predict_proba(test)[:, 1]
pd.DataFrame({'pred': pred}).to_csv('result.csv', index=False)
print('2 test auc (참고)', round(roc_auc_score(y_true_test, pred), 4), pd.read_csv('result.csv').shape)
# ---------- 작업형3 ----------
from scipy import stats
dia = load_diabetes(as_frame=True, scaled=False).frame
g1 = dia.loc[dia['sex'] == 1, 'target']; g2 = dia.loc[dia['sex'] == 2, 'target']
print('3-1 n', len(g1), len(g2), 'mean', round(g1.mean(),2), round(g2.mean(),2))
print('3-1 levene p', round(stats.levene(g1, g2).pvalue, 4))
t = stats.ttest_ind(g1, g2, equal_var=True); print('3-1 t', round(t.statistic, 3), 'p', round(t.pvalue, 4))
import statsmodels.formula.api as smf
ols = smf.ols('target ~ bmi + bp + s5', data=dia).fit()
print('3-2 coef', ols.params.round(3).to_dict()); print('3-2 R2', round(ols.rsquared, 3), 'p bp', round(ols.pvalues['bp'], 4))
newx = pd.DataFrame({'bmi': [30], 'bp': [100], 's5': [5.0]})
print('3-2 pred', round(float(ols.predict(newx).iloc[0]), 2))

# ---------- 작업형2 ② 회귀 (평가지표 RMSE) ----------
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
idx = np.random.default_rng(1).permutation(len(dia))
train = dia.iloc[idx[:350]].reset_index(drop=True)
test = dia.iloc[idx[350:]].drop(columns='target').reset_index(drop=True)
X = train.drop(columns='target'); y = train['target']
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
models = {'linear': make_pipeline(StandardScaler(), LinearRegression()),
          'lasso': make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=42)),
          'rf': RandomForestRegressor(n_estimators=300, random_state=42)}
for n, m in models.items():
    m.fit(X_tr, y_tr); print('2-reg', n, round(mean_squared_error(y_val, m.predict(X_val)) ** 0.5, 2))
best = models['lasso'].fit(X, y)
pd.DataFrame({'pred': best.predict(test)}).to_csv('result_reg.csv', index=False)
print('2-reg', pd.read_csv('result_reg.csv').shape)
