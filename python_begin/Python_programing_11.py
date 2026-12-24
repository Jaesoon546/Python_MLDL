# 2026-12-24 Python 머신러닝·딥러닝 11일차 — XGBoost: DMatrix·부스터·조기 종료
# Drive의 Colab 노트북 03_XGBoost.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, %magic)은 주석으로 바꿨어요.
#
# 흐름: DMatrix 만들기·slice·저장 → 가중치·base_margin·tree_method → QuantileDMatrix
#       → iris 다중 분류(xgb.train) → output_margin과 softmax 직접 계산 → save_config로 설정 확인
#       → evals_result 학습 곡선 → plot_importance·plot_tree → DART → 조기 종료 → XGBClassifier·predict_proba


# %% [markdown]
# # 20261224 박재순 AI파이썬 11회차

# %%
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
import xgboost as xgb
xgb.__version__

# %%
import xgboost as xgb
data = [[1,2,3],[4,5,6],[7,8,9]]              # 독립변수
label = [1,0,1]                               # 종속변수
dmatrix = xgb.DMatrix(data, label)            # 독립변수 + 종속변수를 묶음
label = dmatrix.get_label()
print(label)

data = dmatrix.get_data()
print(data)
dmatrix.save_binary("data.dmatrix")
dmatrix = xgb.DMatrix('data.dmatrix')
sliced_dmatrix = dmatrix.slice([0,1])
print(sliced_dmatrix)
print(sliced_dmatrix.get_data())

# %%
import numpy as np
import xgboost as xgb

data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
label = np.array([1, 0, 1])

dmatrix = xgb.DMatrix(data, label=label)          # 데이터와 정답을 한 묶음으로
print(dmatrix.num_row(), dmatrix.num_col())       # 3 3
print(dmatrix.get_label())                        # [1. 0. 1.]
print(dmatrix.get_data().toarray())               # 표 모양으로 보기

dmatrix.save_binary("data.dmatrix")               # 파일로 저장
loaded = xgb.DMatrix("data.dmatrix")              # 다시 읽기

row_sliced = loaded.slice([0, 1])                 # 행 0, 1만 (열은 그대로)
print(row_sliced.get_data().toarray())            # [[1. 2. 3.] [4. 5. 6.]]

rows, cols = [0, 1], [0, 1]                       # 열도 자르려면 DMatrix로 만들기 전에
sub = xgb.DMatrix(data[rows][:, cols], label=label[rows])
print(sub.get_data().toarray())                   # [[1. 2.] [4. 5.]]

# %%
from scipy import sparse
import numpy as np
import pandas as pd
X = np.random.randn(100,10)                # 100x10
print(X.shape)
y = (np.random.rand(100) > 0.8).astype(int)
w = np.ones(100)                           # 샘플 가중치: 모두 1이면 넣지 않은 것과 같음
# 열이 10개
dm = xgb.DMatrix(X, label=y, weight=w, feature_names=[f"f{i}" for i in range(X.shape[1])])
dm.set_info(base_margin=np.zeros(100))     # 샘플별 시작 예측값(로그 오즈), 0 = 확률 0.5
print(dm.num_row(), dm.num_col())
dm_small = dm.slice([0,1,2,3,4])           # 행슬라이스, 열슬라이스는 없음

dm.save_binary("train.buffer")
dm2 = xgb.DMatrix("train.buffer")
# objective(목적함수): 이진 분류. logistic은 점수를 0~1 사이 확률로 바꾸는 함수
# eval_metric(평가 척도): auc = 1인 쪽에 더 높은 점수를 주는 정도 (0.5 찍기, 1 완벽)
# tree_method: 나눌 기준값(분할점)을 찾는 방법
#   hist: 값을 최대 256개 구간(bin)으로 묶고 구간 번호로 처리
#         구간은 같은 간격이 아니라 데이터 양이 비슷하도록 나눔(분위수)
#   exact: 가능한 기준값을 모두 시험 (정확하지만 큰 데이터에서 느림)
#   approx : 나무를 만들 때마다 구간을 새로 나눔 (hist는 처음 한 번만 나눔)
# DMatix : hist, approx, exact 다사용가능
# QuantileDmatrix : hist를 만든 다음에 index만 로딩 (속도가 빠름), 구간 번호만 저장해 메모리를 아낌. hist에서만 사용 가능
param = {"objective":"binary:logistic","eval_metric":"auc", "tree_method":"hist"}
bst = xgb.train(param, dm, num_boost_round=200)
pred = bst.predict(dm_small)               # 0/1이 아니라 1일 확률
pred

# %%
params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist"}

try:
    dtrain = xgb.QuantileDMatrix(X, label=y)          # = 추가
except AttributeError:                                # 옛 버전이라 이 기능이 없을 때
    print("[info] QuantileDMatrix 미지원 -> DMatrix로 대체합니다")
    dtrain = xgb.DMatrix(X, label=y)

bst = xgb.train(params, dtrain, num_boost_round=300)  # histgram bin 간격으로 그룹

# %%
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(data['data'], data['target'],
                                                    test_size=0.2, random_state=42)
dtrain = xgb.DMatrix(data=X_train, label = y_train, feature_names=data.feature_names)
dtest = xgb.DMatrix(data=X_test, label = y_test, feature_names=data.feature_names)
# booster = gbtree가 default, eta 학습율(learning rate)
# 다중분류 : softmax
param = {'max_depth':2, 'eta':1, 'objective':'multi:softmax', 'num_class':3}
num_round = 2
bst = xgb.train(param, dtrain, num_round)
preds = bst.predict(dtest)
print(preds[:5])

# %%
y_raw_scores = bst.predict(dtest, output_margin=True)
def softmax(x):
  e_x = np.exp(x - np.max(x, axis = 1, keepdims=True))
  return e_x / np.sum(e_x, axis = 1, keepdims=True)
y_pred_proba_manual = softmax(y_raw_scores)
print(y_raw_scores[:5].round(4))
print(y_pred_proba_manual[:5].round(4))
# 이진 (binary:logistic)	시그모이드
# 다중 (multi:softprob)	softmax

# %%
import json

cfg = json.loads(bst.save_config())
learner_cfg = cfg["learner"]

print("booster  :", learner_cfg["gradient_booster"]["name"])
print("objective:", learner_cfg["objective"]["name"])

gb = learner_cfg["gradient_booster"]
tp = gb["tree_train_param"]
for k in ["max_depth", "learning_rate", "reg_lambda", "reg_alpha", "gamma", "min_child_weight", "max_bin"]:
    print(f"{k:17s}", tp[k])
print("나무 수          ", gb["gbtree_model_param"]["num_trees"])

# %%
# 학습결과를 저장하고 시각
param = {'max_depth':2, 'eta':1, 'objective':'multi:softmax', 'num_class':3, 'eval_metric':'mlogloss'}
num_round = 2
evals_result = {}
eval_list = [(dtrain, 'train'), (dtest, 'eval')]

# %%
bst = xgb.train(param, dtrain, num_round,
                evals=eval_list, evals_result=evals_result, verbose_eval=False)
print(evals_result)

# %%
import matplotlib.pyplot as plt
plt.plot(evals_result['train']['mlogloss'], label='train')
plt.plot(evals_result['eval']['mlogloss'], label='eval')
plt.xlabel('round'); plt.ylabel('mlogloss'); plt.legend(); plt.show()

# %%
preds = bst.predict(dtest)
print(f"예측결과 (앞 5개): {preds[:5].astype(int)}")    # [1 0 2 1 1]
print(f"실제정답 (앞 5개): {y_test[:5]}")               # [1 0 2 1 1]
print("-" * 50)

# %%
# 시각화 패키지 설치
# !apt-get install graphviz libgraphviz-dev pkg-config && pip install -q pydot
# !pip install pygraphviz

# %%
print("특성 중요도 시각화")
fig, ax = plt.subplots(figsize=(10, 5))
xgb.plot_importance(bst, ax=ax, importance_type='gain', values_format='{v:.2f}',
                    title='Feature Importance (Gain)', xlabel='Average gain')
plt.show()

# %%
print("개별 트리 시각화")
fig, ax = plt.subplots(figsize=(12, 12))
xgb.plot_tree(bst, tree_idx=1, ax=ax)        # 0번보다 1번이 볼 게 많아요
ax.set_title("XGBoost Tree 1 (versicolor, round 1)", fontsize=16)
plt.show()

# %%
evals_result = {}
bst20 = xgb.train(param, dtrain, 20, evals=eval_list,
                  evals_result=evals_result, verbose_eval=False)

# %%
epochs = len(evals_result['train']['mlogloss'])
x_axis = range(0, epochs)
fig, ax = plt.subplots(figsize=(10,5))
ax.plot(x_axis, evals_result['train']['mlogloss'], label = 'Train Log Loss')
ax.plot(x_axis, evals_result['eval']['mlogloss'], label = 'Test Log Loss')
ax.legend()
plt.ylabel('Log Loss')
plt.xlabel('Boosting Rounds')
plt.title('XGBoost Learning Curve')
plt.show()

# %% [markdown]
# cfg
#  └ "learner"
#      └ "gradient_booster"
#          └ "name"  →  "gbtree"

# %%
# 문제: 부스터 타입을 출력
import json

cfg = json.loads(bst.save_config())
print("부스터 타입:", cfg["learner"]["gradient_booster"]["name"])

# %%
# DART 부스터
param = {'booster': 'dart', 'max_depth': 5, 'learning_rate': 0.1,
         'objective': 'multi:softmax', 'num_class': 3,
         'sample_type': 'uniform', 'normalize_type': 'tree',
         'rate_drop': 0.1, 'skip_drop': 0.5}
num_round = 50
bst = xgb.train(param, dtrain, num_round)       # params → param
preds = bst.predict(dtest)
preds

# %%
# early stopping
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.25,
                                              stratify=y_train, random_state=42)
dfit = xgb.DMatrix(X_fit, label=y_fit, feature_names=data.feature_names)
dval = xgb.DMatrix(X_val, label=y_val, feature_names=data.feature_names)

param['eval_metric'] = 'mlogloss'
param['seed'] = 42
bst_es = xgb.train(param, dfit, num_boost_round=500,
                   evals=[(dfit, 'train'), (dval, 'valid')],
                   early_stopping_rounds=20, verbose_eval=False)      # 20라운드 동안 나아지지 않으면 멈춤

print(bst_es.best_iteration, round(bst_es.best_score, 4))
preds = bst_es.predict(dtest, iteration_range=(0, bst_es.best_iteration + 1))

# %%
from xgboost import XGBClassifier

xcl = XGBClassifier(n_estimators=2, max_depth=2, learning_rate=1,
                    objective='multi:softmax')
xcl.fit(X_train, y_train)
preds = xcl.predict(X_test)
print("정확도:", xcl.score(X_test, y_test))        # 1.0
print(xcl.get_booster())
xcl

# %%
from sklearn.metrics import accuracy_score
y_pred_labels = xcl.predict(X_test)
accuracy = accuracy_score(y_test, y_pred_labels)
accuracy

# %%
y_pred_proba = xcl.predict_proba(X_test)
print(y_pred_proba[:5].round(4))
print(f"\n 첫 번째 샘플의 예측 레이블 (argmax): {np.argmax(y_pred_proba[0])}")
