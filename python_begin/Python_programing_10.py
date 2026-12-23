# 2026-12-23 Python 머신러닝·딥러닝 10일차 — 머신러닝 2일차: 의사결정나무와 하이퍼파라미터 탐색
# Drive의 Colab 노트북 02_DecisionTree_RandomForest.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, %magic)은 주석으로 바꿨어요.
#
# 흐름: DecisionTreeClassifier(iris)·plot_tree → 불순도(entropy·gini)와 정보 이득 손계산 → 불순도 곡선
#       → 교차검증·GridSearchCV → 결정 경계(iris·make_moons)와 규제 → 불순도 기준 × 규제 비교
#       → Optuna 맛보기 → 유방암 + 랜덤 포레스트로 Grid·Random·Halving·Optuna 비교


# %% [markdown]
# # 20261223 박재순 AI파이썬 10회차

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
# !apt-get -qq install -y graphviz graphviz-dev pkg-config && pip install -q pydot

# %%
# !pip install -q pygraphviz

# %%
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn import tree
import matplotlib.pyplot as plt
tree_clf = tree.DecisionTreeClassifier(criterion='entropy', random_state=0)
iris = load_iris()
tree_clf = tree_clf.fit(iris.data, iris.target)

# %%
print("깊이:", tree_clf.get_depth())                                # 5
print("잎 수:", tree_clf.get_n_leaves())                             # 9
print("학습 정확도:", tree_clf.score(iris.data, iris.target))         # 1.0

model = tree.DecisionTreeClassifier(criterion='entropy', random_state=0)
scores = cross_val_score(model, iris.data, iris.target, cv=5)
print(scores.round(3), scores.mean().round(3))    # [0.967 0.967 0.9 0.933 1.] 0.953

# %%
fig, ax = plt.subplots(figsize=(12,12))
tree.plot_tree(tree_clf, max_depth=5, fontsize=10)

# %%
fig, ax = plt.subplots(figsize=(18, 11))
tree.plot_tree(tree_clf,
               feature_names=iris.feature_names,   # x[3] → petal width (cm)
               class_names=iris.target_names,      # 노드마다 다수 클래스 표시
               filled=True, rounded=True,          # 클래스별 색, 진할수록 순수함
               fontsize=9, ax=ax)
plt.tight_layout()
plt.show()

# %% [markdown]
# (그림: 노트북에 붙인 수식 이미지)

# %%
# 문제: entropy 불순도 지수 구하기
import numpy as np

def entropy(counts):
    p = np.array(counts) / np.sum(counts)      # 개수 → 비율
    p = p[p > 0]                               # log2(0) 방지: 0인 클래스는 제외
    return np.sum(p * np.log2(1 / p))          # -Σ p·log2(p) 와 같은 값

print("뿌리   [50, 50, 50]:", round(entropy([50, 50, 50]), 3))
print("오른쪽 [0, 50, 50] :", round(entropy([0, 50, 50]), 3))
print("초록   [0, 49, 5]  :", round(entropy([0, 49, 5]), 3))
print("보라   [0, 1, 45]  :", round(entropy([0, 1, 45]), 3))
print("순수   [50, 0, 0]  :", round(entropy([50, 0, 0]), 3))

# %%
def info_gain(parent, children):
    n = np.sum(parent)
    after = sum(np.sum(c) / n * entropy(c) for c in children)    # 자식의 가중평균
    return entropy(parent) - after

print("첫 질문 이득:", round(info_gain([50, 50, 50], [[50, 0, 0], [0, 50, 50]]), 3))   # 0.918
print("둘째 질문 이득:", round(info_gain([0, 50, 50], [[0, 49, 5], [0, 1, 45]]), 3))   # 0.69

# %%
t = tree_clf.tree_
mine = [entropy(v[0] * n) for v, n in zip(t.value, t.n_node_samples)]
print("sklearn과 일치:", np.allclose(mine, t.impurity))           # True (노드 17개 모두)

# %%
# 지니로 변경
def gini(counts):
    p = np.array(counts) / np.sum(counts)
    return 1 - np.sum(p ** 2)

print("뿌리   [50, 50, 50]:", round(gini([50, 50, 50]), 3))
print("오른쪽 [0, 50, 50] :", round(gini([0, 50, 50]), 3))
print("초록   [0, 49, 5]  :", round(gini([0, 49, 5]), 3))
print("보라   [0, 1, 45]  :", round(gini([0, 1, 45]), 3))
print("순수   [50, 0, 0]  :", round(gini([50, 0, 0]), 3))

# %%
def gain(parent, children, impurity=gini):
    n = np.sum(parent)
    after = sum(np.sum(c) / n * impurity(c) for c in children)
    return impurity(parent) - after

print(round(gain([50, 50, 50], [[50, 0, 0], [0, 50, 50]]), 3))   # 0.333
print(round(gain([0, 50, 50], [[0, 49, 5], [0, 1, 45]]), 3))     # 0.39

# %%
import numpy as np
import matplotlib.pyplot as plt

plt.figure()
x = np.linspace(0.01, 1)                    # 클래스 k의 비율 p
y = 1 - (x*x) - (1-x)*(1-x)                 # 1 - p² - (1-p)² = 2p(1-p)
plt.plot(x, y)
plt.title("Gini Impurity")
plt.xlabel("Fraction of Class k ($p_k$)")
plt.ylabel("Impurity Measure")
plt.xticks(np.arange(0.1, 1.1, 0.1))
plt.show()

# %%
x = np.linspace(0, 1, 101)
gini = 1 - x**2 - (1 - x)**2
q = np.clip(x, 1e-12, 1 - 1e-12)           # log2(0) 방지
entropy = -q * np.log2(q) - (1 - q) * np.log2(1 - q)
error = 1 - np.maximum(x, 1 - x)           # 오분류율

plt.figure(figsize=(7, 5))
plt.plot(x, entropy, label="Entropy")
plt.plot(x, entropy / 2, "--", label="Entropy / 2")
plt.plot(x, gini, label="Gini")
plt.plot(x, error, ":", label="Misclassification error")
plt.title("Impurity measures")
plt.xlabel("Fraction of Class k ($p_k$)")
plt.ylabel("Impurity Measure")
plt.xticks(np.arange(0, 1.1, 0.1))
plt.grid(alpha=0.3)
plt.legend()
plt.show()

# %%
scores = cross_val_score(tree_clf, iris.data, iris.target, cv=10)
print(f"각 폴드별 정확도:{scores}" )
print(f"최종 평균 정확도:{scores.mean():.4f}" )
print(f"정확도 표준편차:{scores.std():.4f}" )

# %%
from sklearn.model_selection import GridSearchCV
grid = GridSearchCV(tree_clf, {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [1, 3, 5]}, cv=10)
grid.fit(iris.data, iris.target)
print(grid.best_params_, round(grid.best_score_, 4))

# %%
cross_val_score(tree_clf, iris.data, iris.target, cv=10).mean()

# %%
from matplotlib.colors import ListedColormap

def plot_decision_boundary(clf, X, y, axes=[0, 7.5, 0, 3], legend=True, plot_training=True):
    x1s = np.linspace(axes[0], axes[1], 100)             # 꽃잎 길이 축을 100등분
    x2s = np.linspace(axes[2], axes[3], 100)             # 꽃잎 너비 축을 100등분
    x1, x2 = np.meshgrid(x1s, x2s)                       # 100×100 격자
    X_new = np.c_[x1.ravel(), x2.ravel()]                # (10000, 2): 격자점마다 한 행
    y_pred = clf.predict(X_new).reshape(x1.shape)        # 예측 후 다시 격자 모양으로

    custom_cmap = ListedColormap(['#fafab0', '#9898ff', '#a0faa0'])
    plt.contourf(x1, x2, y_pred, levels=[-0.5, 0.5, 1.5, 2.5], alpha=0.4, cmap=custom_cmap)

    if plot_training:
        for k, (color, marker) in enumerate(zip(['goldenrod', 'blue', 'green'], ['o', 's', '^'])):
            plt.plot(X[y == k, 0], X[y == k, 1], marker, color=color, ms=5, label=iris.target_names[k])
    plt.axis(axes)
    plt.xlabel("Petal length (cm)")
    plt.ylabel("Petal width (cm)")
    if legend:
        plt.legend(loc="lower right")

X2 = iris.data[:, 2:]                                    # 꽃잎 길이·너비 2개만
y = iris.target
plt.figure(figsize=(13, 5))
for i, depth in enumerate([2, None], start=1):
    clf2 = tree.DecisionTreeClassifier(criterion='entropy', max_depth=depth, random_state=0).fit(X2, y)
    plt.subplot(1, 2, i)
    plot_decision_boundary(clf2, X2, y)
    plt.title(f"max_depth={depth}, leaves={clf2.get_n_leaves()}, train acc={clf2.score(X2, y):.3f}")
plt.tight_layout()
plt.show()

# %%
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 결정 경계 시각화
def plot_decision_boundary2(clf, X, y, ax, title):              # 학습된 모델, 독립변수(특성 2개), 종속변수, 도화지, 제목
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5     # 첫 번째 특성(가로축) 범위, 양쪽 여백 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5     # 두 번째 특성(세로축) 범위
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),        # 가로 300칸 × 세로 300칸
                         np.linspace(y_min, y_max, 300))        # → 격자점 90,000개, xx·yy는 각각 (300, 300)

    # 예측: 펴기 (90000,) → 묶기 (90000, 2) → 예측 (90000,) → 다시 2차원 (300, 300)
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    # 배경: 예측값 0과 1의 영역을 색칠 (0.5가 두 영역의 경계)
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], alpha=0.3, cmap=ListedColormap(["#1f77b4", "#d62728"]))
    # 점: 실제 데이터 (배경색과 점 색이 다르면 틀린 예측)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#1f77b4", marker="o", s=18, label="class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#d62728", marker="^", s=18, label="class 1")
    ax.set_title(title)
    ax.legend(loc="upper right")

Xm, ym = make_moons(n_samples=300, noise=0.3, random_state=42)                  # 초승달 2개, noise가 클수록 많이 섞임
X_tr, X_te, y_tr, y_te = train_test_split(Xm, ym, stratify=ym, random_state=42) # 클래스 비율 유지, 테스트 25%

models = {"Logistic": LogisticRegression(),
          "Tree (no limit)": tree.DecisionTreeClassifier(random_state=42),
          "Tree (min_samples_leaf=10)": tree.DecisionTreeClassifier(min_samples_leaf=10, random_state=42)}
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, m) in zip(axes, models.items()):
    m.fit(X_tr, y_tr)
    plot_decision_boundary2(m, X_tr, y_tr, ax,
                            f"{name}\ntrain {m.score(X_tr, y_tr):.3f} / test {m.score(X_te, y_te):.3f}")
plt.tight_layout()
plt.show()

# %%
criteria = ["gini", "entropy", "log_loss"]
limits = {"no limit": {}, "min_samples_leaf=10": {"min_samples_leaf": 10}}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for i, (limit_name, params) in enumerate(limits.items()):        # 행: 규제 없음 / 규제
    for j, crit in enumerate(criteria):                          # 열: 불순도 기준
        m = tree.DecisionTreeClassifier(criterion=crit, random_state=42, **params).fit(X_tr, y_tr)
        plot_decision_boundary2(m, X_tr, y_tr, axes[i, j],
                                f"{crit}, {limit_name} (leaves {m.get_n_leaves()})\n"
                                f"train {m.score(X_tr, y_tr):.3f} / test {m.score(X_te, y_te):.3f}")
plt.tight_layout()
plt.show()

# %%
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split

# 두 함수를 합친 버전: 클래스가 2개든 3개든 사용 가능
def plot_boundary(clf, X, y, ax, title, class_names, feature_names):
    colors = ["goldenrod", "#1f77b4", "#2ca02c", "#d62728"][:len(class_names)]
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    levels = np.arange(len(class_names) + 1) - 0.5               # 3개면 [-0.5, 0.5, 1.5, 2.5]
    ax.contourf(xx, yy, Z, levels=levels, alpha=0.3, cmap=ListedColormap(colors))
    for k, name in enumerate(class_names):
        ax.scatter(X[y == k, 0], X[y == k, 1], c=colors[k], marker="os^D"[k], s=22, label=name)
    ax.set(title=title, xlabel=feature_names[0], ylabel=feature_names[1])
    ax.legend(loc="upper left")

Xi, yi = iris.data[:, 2:], iris.target                           # 꽃잎 길이·너비
Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(Xi, yi, test_size=0.3, stratify=yi, random_state=42)

criteria = ["gini", "entropy"]                                   # log_loss는 entropy와 같아서 생략
limits = {"no limit": {}, "min_samples_leaf=5": {"min_samples_leaf": 5}}
cv = StratifiedKFold(10, shuffle=True, random_state=0)

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
for i, (limit_name, params) in enumerate(limits.items()):        # 행: 규제 없음 / 규제
    for j, crit in enumerate(criteria):                          # 열: 불순도 기준
        m = tree.DecisionTreeClassifier(criterion=crit, random_state=42, **params)
        cv_mean = cross_val_score(m, Xi, yi, cv=cv).mean()
        m.fit(Xi_tr, yi_tr)
        plot_boundary(m, Xi_tr, yi_tr, axes[i, j],
                      f"{crit}, {limit_name} (leaves {m.get_n_leaves()})\n"
                      f"train {m.score(Xi_tr, yi_tr):.3f} / test {m.score(Xi_te, yi_te):.3f} / CV {cv_mean:.3f}",
                      iris.target_names, ["petal length (cm)", "petal width (cm)"])
plt.tight_layout()
plt.show()

# %%
# !pip install optuna

# %%
import optuna
from sklearn.model_selection import cross_val_score, StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)             # 시도마다 나오는 로그 줄이기
cv = StratifiedKFold(10, shuffle=True, random_state=0)

def objective(trial):                                            # 한 번의 시도: 값 고르기 → 점수 돌려주기
    params = {
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
    }
    model = tree.DecisionTreeClassifier(random_state=42, **params)
    return cross_val_score(model, iris.data, iris.target, cv=cv).mean()

study = optuna.create_study(direction="maximize",                # 정확도는 클수록 좋음
                            sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=50)
print("최고 점수:", round(study.best_value, 4))                   # 0.9533
print("최적 값:", study.best_params)     # entropy, max_depth 5, min_samples_leaf 3

# %%
import time, warnings, numpy as np, pandas as pd
from pprint import pprint
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, make_scorer
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_halving_search_cv   # 반드시 먼저
from sklearn.model_selection import HalvingRandomSearchCV

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
warnings.filterwarnings("ignore")

# %%
X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scorer = "roc_auc"

# %%
grid_params = {
    "n_estimators": [100, 300],          # 나무 개수
    "max_depth": [None, 10, 20],         # 나무의 최대 깊이 (None = 제한 없음)
    "min_samples_split": [2, 5],         # 이 수 이상이어야 나눔
    "min_samples_leaf": [1, 2],          # 잎에 남아야 하는 최소 개수
    "max_features": ["sqrt", "log2"]     # 나눌 때마다 살펴볼 특성 수
}

# %%
rand_dists = {
    "n_estimators": [100, 200, 300],               # 추가: grid와 조건 맞추기
    "max_depth": [None] + list(range(5, 31, 5)),   # None, 5, 10, 15, 20, 25, 30
    "min_samples_split": list(range(2, 21)),       # 2 ~ 20
    "min_samples_leaf": list(range(1, 11)),        # 1 ~ 10
    "max_features": ["sqrt", "log2", None]         # None = 특성 30개 전부
}

# %%
def summarize(name, search_obj, t0):               # t0: 탐색을 시작한 시각
    elapsed = time.time() - t0                     # 지금 시각 - 시작 시각 = 걸린 시간(초)
    return {
        "method": name,
        "best_cv_auc": round(search_obj.best_score_, 4),
        "best_params": search_obj.best_params_,
        "elapsed_sec": round(elapsed, 1)
    }

# %%
t0 = time.time()
grid = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    param_grid = grid_params,
    scoring = scorer, cv=cv, n_jobs = -1, verbose=0
)
grid.fit(X,y)
res_grid = summarize("GridSearchCV", grid, t0)

# %%
pprint(res_grid)

# %%
t0 = time.time()
rand = RandomizedSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    param_distributions=rand_dists,
    n_iter=60,
    scoring=scorer, cv=cv, n_jobs=-1, random_state=RANDOM_STATE, verbose=0
)
rand.fit(X, y)
res_rand = summarize("RandomizedSearchCV", rand, t0)
pprint(res_rand)

# %%
halv_dists = {k: v for k, v in rand_dists.items() if k != "n_estimators"}

t0 = time.time()
halv = HalvingRandomSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    param_distributions=halv_dists,
    resource="n_estimators",
    max_resources=600,
    min_resources=100,
    factor=3,
    scoring=scorer, cv=cv, aggressive_elimination=False, n_jobs=-1,
    random_state=RANDOM_STATE, verbose=0
)
halv.fit(X, y)
res_halv = summarize("HalvingRandomSearchCV", halv, t0)
pprint(res_halv)

# %%
def try_optuna_run():
    try:
        import optuna
    except Exception as e:
        return {"method": "Optuna", "best_cv_auc": np.nan, "best_params": "Optuna not installed", "elapsed_sec": np.nan}

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "max_depth": trial.suggest_int("max_depth", 5, 30) if trial.suggest_categorical("use_depth", [True, False]) else None,
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "random_state": RANDOM_STATE,
            "n_jobs": -1
        }
        model = RandomForestClassifier(**params)
        # CV AUC
        aucs = []
        for tr_idx, te_idx in cv.split(X, y):
            model.fit(X[tr_idx], y[tr_idx])
            proba = model.predict_proba(X[te_idx])[:, 1]
            aucs.append(roc_auc_score(y[te_idx], proba))
        return float(np.mean(aucs))

    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE), pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=60)  # 예산: trial 수
    elapsed = time.time() - t0
    return {
        "method": "Optuna",
        "best_cv_auc": study.best_value,
        "best_params": study.best_trial.params,
        "elapsed_sec": elapsed
    }
res_opt = try_optuna_run()
res_opt
