# 2026-12-28 Python 머신러닝·딥러닝 12일차 — 거리 기반 방법: KNN·이상치·마할라노비스 거리
# Drive의 Colab 노트북 04_Clustering.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, %magic)은 주석으로 바꿨어요.
#
# 흐름: KDTree·NearestNeighbors(손계산 비교) → KNN 분류·회귀 → 모델 저장(joblib·pickle)
#       → KNN 그래프·인접행렬 → Isomap·LOF → LFW 얼굴 데이터 1-NN과 PCA(whiten·복원)
#       → 마할라노비스 거리(scipy·sklearn)·분류기 클래스 → 심장질환 이상 탐지 → 감염 유형 진단
#       → 유방암 데이터로 네 모델의 판단 과정 비교 → 지니 중요도 상위 10개 특징과 1D CNN


# %% [markdown]
# # 20261228 박재순 AI파이썬 12회차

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
# KNN(k nearest neighbor): 새 점과 모든 점의 거리를 구해 가까운 k개를 찾음
# 값이 하나일 때  : 정렬 후 이진 검색 / dict는 key를 해시로 바꿔 바로 찾음 (정확히 같은 값만)
# 다차원(vector) : KDTree(상자), BallTree(공)로 공간을 나눠 먼 구역을 건너뜀
# KDTree(box), BallTree(sphere 구)

# %%
from sklearn.neighbors import KDTree
import numpy as np
data = np.array([[2,3],[5,4],[9,6],[4,7],[8,1],[7,2]])

kdtree = KDTree(data, leaf_size = 30)
query_point = np.array([[9,2]])
distances, indices = kdtree.query(query_point, k = 4)
print("Query Point : ", query_point)
print("Nearest Neighbors:")
for i, idx in enumerate(indices[0]):
  print(f"Neighbor {i + 1}: {data[idx]}, Distance: {distances[0][i]}")

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
X = np.array([[2.1, 1.3], [1.3, 3.2], [2.9, 2.5], [2.7, 5.4], [3.8, 0.9],
        [7.3, 2.1], [4.2, 6.5], [3.8, 3.7], [2.5, 4.1], [3.4, 1.9],
        [5.7, 3.5], [6.1, 4.3], [5.1, 2.2], [6.2, 1.1]])
k = 5

# %%
test_datapoint = [4.3, 2.7]
plt.figure()
plt.title("입력데이터")
plt.scatter(X[:,0],X[:,1], marker='o', s = 75, color = 'black')

# %%
knn_model = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(X)
distances, indices = knn_model.kneighbors([test_datapoint])
print(indices.shape)
for rank, index in enumerate(indices[0][:k], start = 1):
  print(str(rank) + " ==>", X[index])
distances

# %%
knn_model = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(X)
distances, indices = knn_model.kneighbors([test_datapoint])
print(indices.shape)
for rank, (index, dist) in enumerate(zip(indices[0], distances[0]), start=1):
    print(f"{rank} ==> {X[index]}  거리 {dist:.3f}")
distances

# %%
diff = X - np.array(test_datapoint)          # 점마다 차이
sq = (diff ** 2).sum(axis=1)                 # 행마다 제곱의 합
order = np.argsort(sq)[:k]                   # 작은 순서의 번호 5개
print(order)                                 # [12  7  9  2 10]
print(np.sqrt(sq[order]).round(3))           # [0.943 1.118 1.204 1.414 1.612]

# %%
from sklearn.neighbors import KNeighborsClassifier # 분류기
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size = 0.2, random_state=42)
knn_clf = KNeighborsClassifier(n_neighbors= 5 , weights='uniform')
knn_clf.fit(X_train, y_train)
y_pred = knn_clf.predict(X_test)
print(f"예측된 클래스 : {y_pred}")
print(f"모델 정확도:{knn_clf.score(X_test, y_test):.4f}")

# %% [markdown]
# ## KNeighborsClassifier 파라미터 정리
#
# ```python
# KNeighborsClassifier(n_neighbors=5, *, weights='uniform', algorithm='auto', leaf_size=30,
#                      p=2, metric='minkowski', metric_params=None, n_jobs=None)
# ```
#
# - `=` 뒤의 값은 적지 않았을 때 쓰이는 **기본값**
# - `*` 뒤의 파라미터는 **이름을 꼭 적어야 함** → `KNeighborsClassifier(5, weights='distance')`
#
# ### 1. 예측이 달라지는 파라미터 (튜닝 대상)
#
# | 파라미터 | 기본값 | 뜻 |
# |---|---|---|
# | `n_neighbors` | 5 | 투표할 이웃 수 (작으면 과대적합, 크면 과소적합) |
# | `weights` | `'uniform'` | `'uniform'` 모두 1표 / `'distance'` 가까울수록 큰 표 |
# | `p` | 2 | 거리 종류: 1 맨해튼, 2 유클리드 |
# | `metric` | `'minkowski'` | 거리 공식 |
# | `metric_params` | None | 거리 공식에 추가로 넘길 값 |
#
# ### 2. 속도만 달라지는 파라미터
#
# | 파라미터 | 기본값 | 뜻 |
# |---|---|---|
# | `algorithm` | `'auto'` | 이웃을 찾는 방법: `ball_tree`, `kd_tree`, `brute` |
# | `leaf_size` | 30 | 트리를 그만 나누는 크기 |
# | `n_jobs` | None | 사용할 CPU 수 (-1이면 모두) |
#
# ### 3. 민코프스키 거리
#
# $$d(x, y) = \left( \sum_{i=1}^{n} |x_i - y_i|^p \right)^{1/p}$$
#
# (0, 0)과 (3, 4) 사이의 거리
#
# | p | 이름 | 계산 | 값 |
# |---|---|---|---|
# | 1 | 맨해튼 | 3 + 4 | 7 |
# | 2 | 유클리드 (기본) | √(9 + 16) | 5 |
# | ∞ | 체비쇼프 | 가장 큰 차이 | 4 |
#
# ### 4. 기억할 점
#
# - KNN은 **지도학습**이고, `fit`에서 데이터를 저장만 하는 **게으른 학습(lazy learning)** → 예측이 느림
# - 거리 기반이라 특성의 단위가 다르면 **스케일링** 필요
# - `predict_proba`는 이웃의 **득표율**
# - 두 클래스 분류에서는 동점을 피하려고 k를 **홀수**로 설정

# %%
from sklearn.model_selection import GridSearchCV, StratifiedKFold

grid = GridSearchCV(KNeighborsClassifier(),
                    {"n_neighbors": range(1, 26, 2), "weights": ["uniform", "distance"]},
                    cv=StratifiedKFold(10, shuffle=True, random_state=42))
grid.fit(X_train, y_train)
print(grid.best_params_, round(grid.best_score_, 3))
print("test:", grid.score(X_test, y_test))

# %%
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 연속적인 값 (온도)
X = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
y = np.array([10, 12, 14, 16, 18, 20, 22, 24, 26, 28])

# KNN 회귀: 가까운 이웃 값의 (가중)평균. 외삽은 안 됨(1~10 밖은 예측이 어긋남)
knn_reg = KNeighborsRegressor(n_neighbors=3, weights='distance')
knn_reg.fit(X, y)

X_test = np.array([[5.5], [6.5], [7.5]])
y_test = np.array([19, 21, 23])

y_pred = knn_reg.predict(X_test)
print("예측:", y_pred.round(3))                                        # [18.571 20.571 22.571]
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 3))  # 0.429
print("R2  :", round(r2_score(y_test, y_pred), 3))                     # 0.931

# %%
dist = np.sqrt(np.sum((X_train[0] - X_train) ** 2, axis=1))
print(dist.shape)                      # (120,)

order = np.argsort(dist)[:6]           # 가까운 순서의 번호
print(order)                           # [  0  75  78 102  27   4]
print(dist[order].round(3))            # [0.    0.458 0.51  0.51  0.52  0.539]
print(y_train[order])                  # [0 0 0 0 0 0]

# %%
# !pip install joblib

# %%
# pickle: 파이썬 객체를 바이트로 바꿔 저장(직렬화). 기본은 무압축, 파이썬 기본 내장
# joblib: 큰 numpy 배열에 효율적 -> 대용량 모델에 유리
#   - 압축 저장   : joblib.dump(model, "m.joblib", compress=3)
#   - memory map : joblib.load("m.joblib", mmap_mode="r")   # 무압축 파일만 가능

# %%
import joblib

joblib.dump(knn_reg, "knn_regressor.pkl")                # 1. 저장
knn_joblib_loaded = joblib.load("knn_regressor.pkl")     # 2. 불러오기
y_pred_joblib = knn_joblib_loaded.predict(X_test)        # 3. 예측
print(f"[joblib] 불러온 모델의 예측값: {y_pred_joblib}")
print(f"[joblib] 모델 결정계수(R^2 score): {knn_joblib_loaded.score(X_test, y_test):.4f}")

# %%
print(np.allclose(knn_reg.predict(X_test), y_pred_joblib))    # True

# %%
import pickle

# 1. 저장: wb = write(쓰기) + binary
with open("knn_regressor_pickle.pkl", "wb") as f:
    pickle.dump(knn_reg, f)

# 2. 불러오기: rb = read(읽기) + binary
with open("knn_regressor_pickle.pkl", "rb") as f:
    knn_pickle_loaded = pickle.load(f)

# 3. 예측 (X_test는 회귀용 [[5.5], [6.5], [7.5]])
y_pred_pickle = knn_pickle_loaded.predict(X_test)
print(f"[pickle] 불러온 모델의 예측값: {y_pred_pickle}")
print(f"[pickle] 모델 결정계수(R^2 score): {knn_pickle_loaded.score(X_test, y_test):.4f}")

# %% [markdown]
# ## 트리와 그래프

# %%
# 그래프: 점(노드)과 선(간선)으로 이어진 구조. 단방향, 양방향, 순환 모두 가능
# 트리  : 순환이 없고 모두 연결된 그래프. 부모 -> 자식 한 방향으로 내려감
#         뿌리(root)는 하나, 자식마다 부모도 하나 / 노드 n개면 간선은 n-1개
# 순환(cycle): 출발한 노드로 다시 돌아올 수 있는 길

# %%
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsTransformer
from sklearn.datasets import make_moons
import networkx as nx
X, _ = make_moons(n_samples = 15, noise = 0.1, random_state = 42)
knn_transformer = KNeighborsTransformer(n_neighbors = 3, mode = 'distance')
knn_graph = knn_transformer.fit_transform(X)
edges = np.column_stack(np.where(knn_graph.toarray() > 0))
G = nx.Graph()
G.add_edges_from(edges)
plt.figure(figsize = (6,6))
nx.draw(G, pos=X, with_labels = True, node_color = 'lightblue',
        edge_color = 'gray', node_size = 500, font_size=10)
plt.title("K-Neighbors Graph (k=3)")
plt.show()

# %%
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsTransformer
from sklearn.datasets import make_moons
import networkx as nx
X, _ = make_moons(n_samples = 15, noise = 0.1, random_state = 42)
knn_transformer = KNeighborsTransformer(n_neighbors = 3, mode = 'distance')
knn_graph = knn_transformer.fit_transform(X)
edges = np.column_stack(np.where(knn_graph.toarray() > 0))
G = nx.DiGraph()                 # 방향이 있는 그래프
G.add_edges_from(edges)
print(G.number_of_edges())       # 45
plt.figure(figsize = (6,6))
nx.draw(G, pos=X, with_labels = True, node_color = 'lightblue',
        edge_color = 'gray', node_size = 500, font_size=10)
plt.title("K-Neighbors Graph (k=3)")
plt.show()

# %%
one = [(a, b) for a, b in G.edges if not G.has_edge(b, a)]     # 한쪽만 이웃
both = [(a, b) for a, b in G.edges if G.has_edge(b, a)]        # 서로 이웃

plt.figure(figsize=(7, 7))
nx.draw_networkx_nodes(G, X, node_color="lightblue", node_size=500)
nx.draw_networkx_labels(G, X, font_size=10)
nx.draw_networkx_edges(G, X, edgelist=both, edge_color="gray", arrows=False)
nx.draw_networkx_edges(G, X, edgelist=one, edge_color="red", arrowsize=18, node_size=500)
plt.title("gray: mutual / red: one-way")
plt.axis("equal")
plt.show()

# %%
A = (knn_graph.toarray() > 0).astype(int)     # 이웃이면 1, 아니면 0

print(A.sum())                  # 45  : 화살표 수
print(A.sum(axis=1))            # 모두 3 : 나가는 화살표 (행의 합)
print(A.sum(axis=0))            # [3 4 5 2 2 3 2 2 1 5 5 3 3 4 1] : 들어오는 화살표 (열의 합)
print((A == A.T).all())         # False : 전치와 다름 → 방향이 있는 그래프
print((A * A.T).sum() // 2)     # 17  : 서로 이웃인 쌍
print((A | A.T).sum() // 2)     # 28  : 방향을 지웠을 때의 선

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsTransformer   # 점마다 가까운 이웃과의 거리표를 만드는 도구
from sklearn.datasets import make_moons
import networkx as nx                                 # 그래프(점과 선)를 만들고 그리는 라이브러리

# 1. 데이터: 초승달 두 개 모양의 점 15개 (특성 2개 = 가로, 세로 좌표)
X, _ = make_moons(n_samples=15, noise=0.1, random_state=42)     # 정답은 쓰지 않아서 _ 로 받음

# 2. 이웃 거리표 만들기
#    n_neighbors=3   : 점마다 가까운 이웃 3개
#    mode='distance' : 칸에 거리를 저장 ('connectivity'는 1/0 저장, 자기 자신도 k개에 포함)
knn_transformer = KNeighborsTransformer(n_neighbors=3, mode='distance')
knn_graph = knn_transformer.fit_transform(X)          # 15 x 15 희소 행렬: i행 j열 = i에서 이웃 j까지 거리

# 3. 거리표에서 이웃 쌍 꺼내기
#    toarray()    : 희소 행렬을 일반 배열로 펼침
#    > 0          : 이웃인 칸만 고름 (자기 자신은 거리 0이라 빠짐)
#    np.where     : 조건에 맞는 칸의 (행 번호들, 열 번호들)
#    column_stack : 두 줄을 [출발, 도착] 쌍으로 묶음 -> (45, 2)
edges = np.column_stack(np.where(knn_graph.toarray() > 0))

# 4. 그래프 만들기
G = nx.DiGraph()                 # 방향이 있는 그래프 (nx.Graph()는 방향 없음 -> 선 28개)
G.add_edges_from(edges)          # a -> b : a가 고른 이웃이 b
print(G.number_of_edges())       # 45 = 점 15개 x 이웃 3개

# 5. 그리기
plt.figure(figsize=(6, 6))
nx.draw(G, pos=X,                # pos=X : 점을 실제 좌표에 놓음 (없으면 위치를 자동으로 배치)
        with_labels=True,        # 점 번호 표시
        node_color='lightblue', edge_color='gray',
        node_size=500, font_size=10)
plt.title("K-Neighbors Graph (k=3, directed)")
plt.show()

# 해석
# - 나가는 화살표는 모두 3개, 들어오는 화살표는 점마다 다름 (2, 9, 10번이 5개로 가장 많음)
# - 이웃 관계는 한쪽만 성립할 수 있음 (예: 5 -> 9)
# - 외진 점도 이웃 3개를 무조건 채움 -> 거리(eps)로 제한하는 방법이 DBSCAN

# %%
from sklearn.manifold import Isomap
isomap = Isomap(n_neighbors = 3, n_components = 1)
X_reduced = isomap.fit_transform(X)
plt.figure(figsize=(6,4))
plt.scatter(X_reduced, np.zeros_like(X_reduced), c="blue", alpha=0.6, edgecolors = "k")
plt.title("Isomap-based Dimensionality Reduction")
plt.xlabel("Reduced Dimension")
plt.show()

# %%
from sklearn.neighbors import LocalOutlierFactor
lof = LocalOutlierFactor(n_neighbors=3)
outlier_scores = lof.fit_predict(X)

plt.figure(figsize=(6,6))
plt.scatter(X[:,0], X[:,1], c=outlier_scores, cmap="coolwarm", edgecolors="k", s=100)
plt.title("Local Outlier Factor (LOC) - Anomaly Detection")
plt.colorbar(label = "LOF Score (-1 = Outlier, 1 = Normal)")
plt.show()

# %%
from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=3)
labels = lof.fit_predict(X)                       # 판정: -1 이상치, 1 정상
scores = -lof.negative_outlier_factor_            # 점수: 1 근처 정상, 클수록 이상

print("판정:", labels)
print("LOF :", scores.round(2))

plt.figure(figsize=(6, 6))
plt.scatter(X[:, 0], X[:, 1], c=scores, cmap="coolwarm", edgecolors="k", s=100)
plt.title("Local Outlier Factor (LOF) - Anomaly Detection")
plt.colorbar(label="LOF (1 = Normal, larger = Outlier)")
plt.show()

# %%
np.random.seed(42)

X = np.random.randn(200,2) * 0.5
outliers = np.random.uniform(low = -4, high = 4, size = (20,2))
X = np.vstack([X, outliers])
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
y_pred = lof.fit_predict(X)
plt.scatter(X[:, 0], X[:, 1], c = y_pred, cmap = "coolwarm", edgecolors="k")
plt.title("이상탑지 LOF")
plt.show()

# %%
y_true = np.r_[np.ones(200), -np.ones(20)]        # 1 정상, -1 이상치
found = (y_pred == -1)

print("이상치로 판정:", found.sum())                          # 22
print("진짜 이상치를 찾음:", (found & (y_true == -1)).sum())    # 18
print("정상을 잘못 판정:", (found & (y_true == 1)).sum())       # 4

# %%
from sklearn.datasets import fetch_lfw_people

people = fetch_lfw_people(min_faces_per_person=20, resize=0.7)     # 처음 한 번은 다운로드(약 200MB)
image_shape = people.images[0].shape
print(image_shape)                                                 # (87, 65): 세로, 가로

fig, axes = plt.subplots(2, 5, figsize=(15, 8),
                         subplot_kw={'xticks': (), 'yticks': ()})

for target, image, ax in zip(people.target, people.images, axes.ravel()):
    ax.imshow(image, cmap="gray")                                            # 흑백으로 보기
    ax.set_title(people.target_names[target])                                # ② 밑줄 두 개 → 하나
plt.show()

# %%
# knn classification

from sklearn.datasets import fetch_lfw_people
people = fetch_lfw_people(min_faces_per_person=20, resize = 0.7)
image_shape = people.images[0].shape
print(image_shape)
fig, axes = plt.subplots(2,5 , figsize = (15,8),
                         subplot_kw = {'xticks': () , 'yticks':()})

for target, image, ax in zip(people.target, people.images, axes.ravel()):
  ax.imshow(image)
  ax.set_title(people.target_names[target])

# %%
print(people.target[0:10], people.target_names[people.target[0:10]])
print("이미지 차수 : {}".format(people.images.shape))
print("클래스 개수 : {}".format(len(people.target_names)))

# %%
counts = np.bincount(people.target)                       # 사람별 사진 수
order = np.argsort(counts)[::-1]                          # 많은 순서
for i in order[:5]:
    print(f"{people.target_names[i]:25s} {counts[i]}")
print("가장 적은 사람:", counts.min())                     # 20 이상 (min_faces_per_person=20)

# %%
counts = np.bincount(people.target)
for i , (count, name) in enumerate(zip(counts, people.target_names)):
  print("{0:25} {1:3}".format(name, count), end= ' ')
  if (i + 1) % 3 == 0:
    print()

# %%
import pandas as pd
df_count = pd.DataFrame({"name": people.target_names, "count": counts})
print(df_count.sort_values("count", ascending=False).head(10))
print(df_count["count"].describe())

# %%
# 이미지를 50장까지 제한
np.bool = np.bool_
mask = np.zeros(people.target.shape, dtype=np.bool)   # np.bool 대신 파이썬 기본 bool
for target in np.unique(people.target):
  mask[np.where(people.target == target)[0][:50]] = 1
print(mask.shape, mask.sum())                         # (전체 사진 수,), 남길 사진 수

# %%
# X_people = people.data[mask]
# y_people = people.target[mask]
# X_people = X_people / 255.     # 이미지 정규화
# len(y_people)
# np.bincount(y_people)

# %%
X_people = people.data[mask]
y_people = people.target[mask]

print("픽셀 최댓값:", X_people.max())        # 1 근처면 이미 0~1, 255 근처면 나누기 필요
if X_people.max() > 1.5:
    X_people = X_people / 255.

print(X_people.shape)                       # (남은 사진 수, 5655)
print(len(y_people))                        # 남은 사진 수 (2063으로 알려짐)
print(np.bincount(y_people))                # 사람별 사진 수: 최대 50

# %%
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_people, y_people, stratify = y_people, random_state = 0
)
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, y_train)
print("1-최근접 이웃의 테스트 세트 점수: {:.2f}".format(
    knn.score(X_test, y_test)
))

# %%
X_train.shape # (1547, 5655)

# %%
dist, idx = knn.kneighbors(X_test[:5])                       # 테스트 5장의 최근접 사진
pred = y_train[idx[:, 0]]

fig, axes = plt.subplots(2, 5, figsize=(15, 7), subplot_kw={'xticks': (), 'yticks': ()})
for i in range(5):
    axes[0, i].imshow(X_test[i].reshape(image_shape), cmap="gray")
    axes[0, i].set_title(people.target_names[y_test[i]])     # 실제
    axes[1, i].imshow(X_train[idx[i, 0]].reshape(image_shape), cmap="gray")
    axes[1, i].set_title(people.target_names[pred[i]],       # 예측
                         color="blue" if pred[i] == y_test[i] else "red")
axes[0, 0].set_ylabel("test"); axes[1, 0].set_ylabel("nearest")
plt.show()

# %%
from sklearn.decomposition import PCA
pca = PCA(n_components=100, whiten=True, random_state=0).fit(X_train)     # 학습 데이터로만 fit
X_train_pca, X_test_pca = pca.transform(X_train), pca.transform(X_test)
print("훈련차원 : {}".format(X_train_pca.shape))

# %%
knn_pca = KNeighborsClassifier(n_neighbors=1).fit(X_train_pca, y_train)
print("픽셀 그대로: {:.2f}".format(knn.score(X_test, y_test)))
print("PCA 100개  : {:.2f}".format(knn_pca.score(X_test_pca, y_test)))
print("설명한 분산: {:.3f}".format(pca.explained_variance_ratio_.sum()))

# %%
fig, axes = plt.subplots(2, 5, figsize=(15, 7), subplot_kw={'xticks': (), 'yticks': ()})
for i, (comp, ax) in enumerate(zip(pca.components_, axes.ravel())):
    ax.imshow(comp.reshape(image_shape), cmap="viridis")
    ax.set_title(f"component {i + 1}")
plt.show()

# %%
# whiten=True일 때 원본 모양으로 되돌리기
scale = np.sqrt(pca.explained_variance_)                       # 화이트닝으로 나눈 크기
restored = (X_train_pca * scale) @ pca.components_ + pca.mean_

print(restored.shape)                                          # (1547, 5655)
print(np.allclose(restored, pca.inverse_transform(X_train_pca), atol=1e-4))   # True

# %%
# 줄이기  : (사진 - 평균) @ components_.T        (1547, 5655) @ (5655, 100) = (1547, 100)
# 되돌리기: 점수 @ components_ + 평균            (1547, 100) @ (100, 5655) = (1547, 5655)
# 버린 정보는 돌아오지 않으므로 원본에 '가까운' 복원 (whiten=True면 크기도 되돌려야 함)
pca.components_.shape

# %%
rec = pca.inverse_transform(X_train_pca)
fig, axes = plt.subplots(1, 2, figsize=(6, 4), subplot_kw={'xticks': (), 'yticks': ()})
axes[0].imshow(X_train[0].reshape(image_shape), cmap="gray"); axes[0].set_title("original")
axes[1].imshow(rec[0].reshape(image_shape), cmap="gray");     axes[1].set_title("100 components")
plt.show()

# %%
from sklearn.metrics import accuracy_score

np.random.seed(42)
mean0 = np.array([0, 0])                    # 클래스 0의 중심
cov0 = np.array([[5, 4],                    # 공분산: 함께 커지는 관계 (오른쪽 위로 길쭉)
                 [4, 5]])
mean1 = np.array([4, 1])                    # 클래스 1의 중심
cov1 = np.array([[3, -2],                   # 공분산: 하나가 커지면 하나는 작아짐 (오른쪽 아래로 길쭉)
                 [-2, 3]])

X0 = np.random.multivariate_normal(mean0, cov0, 150)
X1 = np.random.multivariate_normal(mean1, cov1, 150)

X = np.vstack([X0, X1])                              # 위아래로 이어 붙임
y = np.array([0] * len(X0) + [1] * len(X1))          # 정답

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(X_train.shape, X_test.shape)                   # (210, 2) (90, 2)

# %%
plt.scatter(X0[:, 0], X0[:, 1], s=20, label="class 0")
plt.scatter(X1[:, 0], X1[:, 1], s=20, label="class 1")
plt.axis("equal"); plt.legend(); plt.show()

# %%
knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
y_pred = knn.predict(X_test)
print(accuracy_score(y_test, y_pred))                # 약 0.911

# %%
# 마할라노비스 거리 구하기
import numpy as np
import pandas as pd                                    # ① aspd → as pd
from scipy.spatial.distance import mahalanobis
from sklearn.covariance import EmpiricalCovariance     # ② sklearn_covariance → sklearn.covariance
data = np.array([
    [4, 2, 3],
    [1, 5, 6],
    [7, 8, 9],
    [2, 6, 4],
    [3, 7, 5]
])
mean = data.mean(axis=0)                                       # 중심 [3.4 5.6 5.4]
inv_cov = np.linalg.inv(np.cov(data, rowvar=False))            # 공분산의 역행렬

d_scipy = [mahalanobis(row, mean, inv_cov) for row in data]    # 한 점씩, 역행렬을 직접 넣음
d_sq = EmpiricalCovariance().fit(data).mahalanobis(data)       # 한꺼번에, 제곱된 거리가 나옴

print(pd.DataFrame({"scipy": d_scipy, "sklearn(제곱)": d_sq, "sklearn(√)": np.sqrt(d_sq)}).round(3))

# %%
# 마할라노비스 거리 구하기
import numpy as np
import pandas as pd                                    # ① aspd → as pd
from scipy.spatial.distance import mahalanobis
from sklearn.covariance import EmpiricalCovariance     # ② sklearn_covariance → sklearn.covariance
data = np.array([
    [4, 2, 3],
    [1, 5, 6],
    [7, 8, 9],
    [2, 6, 4],
    [3, 7, 5]
])

df = pd.DataFrame(data, columns=["Feature1", "Feature2", "Feature3"])
print(" 데이터 셋 ")
print(df)
mean_vector = np.mean(data, axis = 0)
cov_matrix = np.cov(data, rowvar = False)
cov_matrix_inv = np.linalg.inv(cov_matrix)

print((cov_matrix @ cov_matrix_inv).round(6))      # 대각선만 1, 나머지 0
distances = [mahalanobis(row, mean_vector, cov_matrix_inv) for row in data]
df["Mahalanobis"] = distances
print(df.round(3))

# %%
# 마할라노비스 거리값을 이용한 분류기
class MahalanobisClassifier:
    def fit(self, X, y):
        self.classes_ = np.unique(y)                                # 클래스 종류
        self.models_ = {}
        for c in self.classes_:
            Xc = X[y == c]                                          # 클래스 c의 점만
            mu = Xc.mean(axis=0)                                    # 중심
            cov = np.cov(Xc, rowvar=False)                          # 공분산 (열이 특성)
            cov = cov + np.eye(cov.shape[0]) * 1e-6                 # 역행렬이 안정되게 대각선에 아주 작은 값
            eigvals, eigvecs = np.linalg.eigh(cov)                  # 고윳값(퍼진 정도), 고유벡터(방향)
            inv_cov = eigvecs @ np.diag(1 / eigvals) @ eigvecs.T    # 공분산의 역행렬
            self.models_[c] = {
                'mean': mu,
                'cov': cov,
                'eigvals': eigvals,
                'eigvecs': eigvecs,
                'inv_cov': inv_cov,
            }
        return self

    def mahalanobis_distance(self, x, model):                  # 점 하나 ~ 클래스 하나의 거리
        diff = x - model["mean"]
        return np.sqrt(diff.T @ model["inv_cov"] @ diff)

    def predict(self, X):
        preds = []
        for x in X:                                                       # 점을 하나씩 꺼내서
            distances = {}                                                # {클래스: 거리}
            for c in self.classes_:
                model = self.models_[c]                                   # 클래스 c의 중심, 역행렬
                distances[c] = self.mahalanobis_distance(x, model)
            preds.append(min(distances, key=distances.get))               # 거리가 가장 작은 클래스
        return np.array(preds)

# %%
# 혈압, 혈당, 생체지표 - 마할라노비스 거리를 기준으로 구성
clf = MahalanobisClassifier().fit(X_train, y_train)
y_pred = clf.predict(X_test)
print("정확도:", round(accuracy_score(y_test, y_pred), 3))      # 0.922

# %%
from scipy.spatial.distance import mahalanobis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
data = pd.read_csv("/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/heart.csv")
data = data.dropna()
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data.drop("target", axis=1))
target = data["target"]

# %%
# data = data[(data["ca"] < 4) & (data["thal"] > 0)].drop_duplicates()     # 선택 사항 결측

# %%
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. 특성과 정답 (스케일링 전 원본)
X = data.drop(columns="target")
target = data["target"]

# 2. 범주형 / 수치형 나누기
cat_cols = [c for c in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
            if c in X.columns]
num_cols = [c for c in X.columns if c not in cat_cols]

# 3. 나누기: scaled_data가 아니라 원본 X
X_train, X_test, y_train, y_test = train_test_split(X, target, test_size=0.2,
                                                    stratify=target, random_state=42)

# 4. 전처리: 수치형은 표준화, 범주형은 원-핫
preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
])
X_train_p = preprocess.fit_transform(X_train)      # 학습 데이터로만 fit
X_test_p = preprocess.transform(X_test)            # 테스트는 transform만
print(X_train_p.shape, X_test_p.shape)             # (242, 22) (61, 22)

# 5. 정상의 중심과 공분산
normal_data = X_train_p[y_train == 1]              # 이 파일은 1이 정상으로 보임
mean_vector = np.mean(normal_data, axis=0)
covariance_matrix = np.cov(normal_data.T) + np.eye(normal_data.shape[1]) * 1e-6
inv_covariance_matrix = np.linalg.inv(covariance_matrix)

# %%
def calculate_mahalanobis(x, mean, inv_cov):      # 점 하나, 중심, 공분산의 역행렬
    return mahalanobis(x, mean, inv_cov)          # 거리 하나 (숫자)

# %%
# 문제: 위 분류기의 문제점을 파악해서 수정
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score

def get_distances(X):
    return np.array([calculate_mahalanobis(x, mean_vector, inv_covariance_matrix) for x in X])

threshold = np.percentile(get_distances(normal_data), 95)     # 학습 데이터의 정상인으로 기준 정하기
test_distances = get_distances(X_test_p)
predictions = (test_distances > threshold).astype(int)        # 1 = 이상(병)
y_abnormal = (y_test == 0).astype(int)                        # 정답도 1 = 이상(병)

print("기준값  :", round(threshold, 3))                                    # 6.77
print("Accuracy:", round(np.mean(predictions == y_abnormal), 3))          # 0.656
print("재현율  :", round(recall_score(y_abnormal, predictions), 3))        # 0.464
print("AUC     :", round(roc_auc_score(y_abnormal, test_distances), 3))   # 0.758
print(confusion_matrix(y_abnormal, predictions))                          # [[27  6] [15 13]]

# %%
# 문제: 위 분류기의 문제점을 파악해서 수정
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score

# ② 이 파일은 target 1이 정상(병 없음)으로 보임
normal_data = X_train_p[y_train == 1]                          # X_train → X_train_p
mean_vector = np.mean(normal_data, axis=0)
covariance_matrix = np.cov(normal_data.T) + np.eye(normal_data.shape[1]) * 1e-6
inv_covariance_matrix = np.linalg.inv(covariance_matrix)

def get_distances(X):
    return np.array([calculate_mahalanobis(x, mean_vector, inv_covariance_matrix) for x in X])

# ① 기준값은 학습 데이터의 정상인 거리로 정함
threshold = np.percentile(get_distances(normal_data), 95)

# ③ 예측과 정답 모두 1 = 이상(병)으로 맞춤
test_distances = get_distances(X_test_p)                       # X_test → X_test_p
predictions = (test_distances > threshold).astype(int)
y_abnormal = (y_test == 0).astype(int)

# ④ 정확도 외에 놓친 환자까지 확인
print("Accuracy:", round(np.mean(predictions == y_abnormal), 3))          # 0.656
print("재현율  :", round(recall_score(y_abnormal, predictions), 3))        # 0.464
print("AUC     :", round(roc_auc_score(y_abnormal, test_distances), 3))   # 0.758
print(confusion_matrix(y_abnormal, predictions))                          # [[27  6] [15 13]]

# %% [markdown]
# (그림: 노트북에 붙인 수식 이미지)

# %%
# 이미지는 마할라노비스 걸리 분류를 사용하여
# 감염 유형(바이러스 또는 박테리아)를 진단하는 방법
# 감염유형
# 바이러스
# 박테리아
# CRP (C-반응 단백질, mg/L):
# 염증을 나타내는 지표
# 수치가 높을수록 염증이 심하다는 것
# PCT (vmfhzkftlxhsls, ug/L)

# %%
# 마할라노비스 거리로 감염 유형(바이러스 / 세균) 구분하기
# CRP (C-반응 단백질, mg/L) : 염증 지표. 높을수록 염증이 심함
# PCT (프로칼시토닌, ug/L)  : 세균 감염에서 주로 크게 오르는 지표
rng = np.random.default_rng(42)
virus = rng.multivariate_normal([15, 0.2], [[36, 0.15], [0.15, 0.01]], 30)       # 연습용 가짜 데이터
bact  = rng.multivariate_normal([90, 3.0], [[400, 12], [12, 1.0]], 30)
df = pd.DataFrame(np.vstack([virus, bact]), columns=["CRP(mg/L)", "PCT(ug/L)"]).clip(lower=0.01)
df["type"] = ["virus"] * 30 + ["bacteria"] * 30

cols = ["CRP(mg/L)", "PCT(ug/L)"]
models = {}
for name, g in df.groupby("type"):                                  # 유형마다 중심과 역행렬
    X = g[cols].values
    models[name] = (X.mean(axis=0), np.linalg.inv(np.cov(X, rowvar=False)))

patient = np.array([60, 1.5])                                       # 새 환자
dist = {name: mahalanobis(patient, mu, inv) for name, (mu, inv) in models.items()}
print({k: round(float(v), 2) for k, v in dist.items()}, "→", min(dist, key=dist.get))
# {'bacteria': 2.33, 'virus': 19.48} → bacteria

# %%
cols = ["CRP(mg/L)", "PCT(ug/L)"]                 # 표의 열 이름과 똑같이
X = df[cols].values
mean_vector = np.mean(X, axis=0)
cov_matrix = np.cov(X, rowvar=False)
cov_matrix_inv = np.linalg.inv(cov_matrix)

df["Mahalanobis Distance"] = [mahalanobis(x, mean_vector, cov_matrix_inv) for x in X]
print(df.head())

# %%
import seaborn as sns

plt.figure(figsize=(8, 6))                                    # 괄호 필수
sns.scatterplot(data=df, x="CRP(mg/L)", y="PCT(ug/L)",
                hue="type",                                   # 유형별 색
                size="Mahalanobis Distance", sizes=(30, 200), # 거리가 클수록 큰 점
                alpha=0.7)
plt.scatter(mean_vector[0], mean_vector[1], marker="X", s=200,
            color="black", label="overall mean")              # 전체 중심
plt.title("CRP vs PCT by infection type")
plt.legend()
plt.show()

# %%
for name, (mu, inv) in models.items():
    df[f"dist_{name}"] = [mahalanobis(x, mu, inv) for x in df[cols].values]

df["pred"] = df[["dist_bacteria", "dist_virus"]].idxmin(axis=1).str.replace("dist_", "")
print(pd.crosstab(df["type"], df["pred"]))
print("정확도:", (df["pred"] == df["type"]).mean())        # 1.0

# %%
# 문제: 새로 입력되는 CRP, PCT를 Viral인지 Bacteria인지 결정하는 프로그램 작성
from scipy.stats import chi2

NAMES = {"virus": "Viral", "bacteria": "Bacteria"}
LIMIT = np.sqrt(chi2.ppf(0.975, df=2))            # 변수 2개일 때 기준: 약 2.72

def classify_infection(crp, pct, models, limit=LIMIT):
    if crp < 0 or pct < 0:
        raise ValueError("CRP와 PCT는 0 이상이어야 합니다.")
    x = np.array([crp, pct])
    dist = {name: mahalanobis(x, mu, inv) for name, (mu, inv) in models.items()}   # 유형별 거리
    result = min(dist, key=dist.get)              # 거리가 가장 작은 유형
    if dist[result] > limit:                      # 가장 가까운 쪽도 멀면 판정 보류
        result = "판정 보류"
    return result, dist

for crp, pct in [(12, 0.15), (95, 3.2), (60, 1.5), (45, 0.6)]:
    result, dist = classify_infection(crp, pct, models)
    print(f"CRP {crp}, PCT {pct} → {NAMES.get(result, result)} "
          f"(virus {dist['virus']:.2f}, bacteria {dist['bacteria']:.2f})")

# %%
# 연습용 가짜 데이터 (실제 환자 값이 아님)
rng = np.random.default_rng(42)
virus = rng.multivariate_normal([15, 0.2], [[36, 0.15], [0.15, 0.01]], 30)
bact  = rng.multivariate_normal([90, 3.0], [[400, 12], [12, 1.0]], 30)

df = pd.DataFrame(np.vstack([virus, bact]), columns=["CRP(mg/L)", "PCT (ug/L)"]).clip(lower=0.01)
df["Infection"] = ["Viral"] * 30 + ["Bacterial"] * 30

print(df.columns.tolist())               # ['CRP(mg/L)', 'PCT (ug/L)', 'Infection']
print(df["Infection"].value_counts())    # 30, 30

# %%
import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis

# 1. 연습용 가짜 데이터 (실제 환자 값이 아님)
rng = np.random.default_rng(42)
virus = rng.multivariate_normal([15, 0.2], [[36, 0.15], [0.15, 0.01]], 30)
bact  = rng.multivariate_normal([90, 3.0], [[400, 12], [12, 1.0]], 30)
df = pd.DataFrame(np.vstack([virus, bact]), columns=["CRP(mg/L)", "PCT (ug/L)"]).clip(lower=0.01)
df["Infection"] = ["Viral"] * 30 + ["Bacterial"] * 30

# 2. 유형별로 나누기   (df = pd.DataFrame(data) 줄은 쓰지 않음!)
cols = ["CRP(mg/L)", "PCT (ug/L)"]
viral_data = df[df["Infection"] == "Viral"][cols]
bacterial_data = df[df["Infection"] == "Bacterial"][cols]
print(viral_data.shape, bacterial_data.shape)              # (30, 2) (30, 2)

# 3. 유형별 중심, 공분산, 역행렬
viral_mean = np.mean(viral_data, axis=0)
viral_cov = np.cov(viral_data, rowvar=False)
viral_inv_cov = np.linalg.inv(viral_cov)

bacterial_mean = np.mean(bacterial_data, axis=0)
bacterial_cov = np.cov(bacterial_data, rowvar=False)
bacterial_inv_cov = np.linalg.inv(bacterial_cov)

# 4. 새 환자 분류
def classify_infection(crp, pct):
    x = np.array([crp, pct])
    d_viral = mahalanobis(x, viral_mean, viral_inv_cov)
    d_bacterial = mahalanobis(x, bacterial_mean, bacterial_inv_cov)
    result = "Viral" if d_viral < d_bacterial else "Bacterial"
    return result, d_viral, d_bacterial

for crp, pct in [(12, 0.15), (60, 1.5)]:
    result, dv, db = classify_infection(crp, pct)
    print(f"CRP {crp}, PCT {pct} → {result} (Viral {dv:.2f}, Bacterial {db:.2f})")

# %%
def calculate_mahalanobis(x, mean, inv_cov):
    return mahalanobis(x, mean, inv_cov)

def diagnose(new_data, limit=2.72):                  # 2.72: 변수 2개일 때 97.5% 기준
    v = calculate_mahalanobis(new_data, viral_mean, viral_inv_cov)
    b = calculate_mahalanobis(new_data, bacterial_mean, bacterial_inv_cov)
    if min(v, b) > limit:
        result = "판정 보류"
    else:
        result = "Viral" if v < b else "Bacterial"
    return round(v, 2), round(b, 2), result

rng = np.random.default_rng(0)                       # 숫자를 바꾸면 다른 환자가 나옴
test = pd.DataFrame({"CRP": rng.uniform(1, 150, 8).round(1),
                     "PCT": rng.uniform(0.05, 6, 8).round(2)})
test[["Viral거리", "Bacterial거리", "예측"]] = [diagnose(x) for x in test[["CRP", "PCT"]].values]
print(test)

# %% [markdown]
# # 문제
# # 마할라노비스 거리를 이용해서 진단하는 프로그램 작성
# # 거리값은 항상 SCALNG을 해야 함
# # 시각화

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import mahalanobis
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. 데이터
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target
df["target_name"] = df["target"].map({0: "malignant", 1: "benign"})   # 악성, 양성
features = ["mean radius", "mean texture"]
X = df[features]
y = df["target_name"]

# 2. 나누기 → 스케일링 (fit은 train에만)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 3. 유형별 중심과 역공분산
labels = ["malignant", "benign"]
models = {}
for name in labels:
    Xc = X_train_s[y_train == name]
    models[name] = (Xc.mean(axis=0), np.linalg.inv(np.cov(Xc, rowvar=False)))

# 4. 진단: 더 가까운 쪽
def diagnose(x_scaled):
    dist = {name: mahalanobis(x_scaled, mean, inv) for name, (mean, inv) in models.items()}
    return min(dist, key=dist.get), dist

pred = np.array([diagnose(x)[0] for x in X_test_s])
print("정확도:", round(accuracy_score(y_test, pred), 3))
print(confusion_matrix(y_test, pred, labels=labels))

# 5. 새 환자: 원래 단위로 받아서 안에서 스케일링
def diagnose_patient(radius, texture):
    x = scaler.transform(pd.DataFrame([[radius, texture]], columns=features))[0]
    result, dist = diagnose(x)
    print(f"radius {radius}, texture {texture} → {result} "
          f"(malignant {dist['malignant']:.2f}, benign {dist['benign']:.2f})")

diagnose_patient(20, 25)
diagnose_patient(12, 16)
diagnose_patient(15, 20)

# 6. 시각화
colors = {"malignant": "tab:red", "benign": "tab:blue"}
xx, yy = np.meshgrid(np.linspace(-2.5, 4.5, 200), np.linspace(-2.7, 4.8, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
D = {}
for name, (mean, inv) in models.items():
    diff = grid - mean
    D[name] = np.sqrt(np.sum(diff @ inv * diff, axis=1)).reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, D["malignant"] < D["benign"], levels=[-0.5, 0.5, 1.5],
             colors=["tab:blue", "tab:red"], alpha=0.12)               # 판정 영역
for name in labels:
    m = (y_test == name).values
    plt.scatter(X_test_s[m, 0], X_test_s[m, 1], c=colors[name], s=25, label=name)
    plt.contour(xx, yy, D[name], levels=[1, 2], colors=colors[name], linewidths=1)   # 거리 1, 2
    plt.scatter(*models[name][0], c=colors[name], marker="X", s=200, edgecolors="black")
wrong = (pred != y_test).values
plt.scatter(X_test_s[wrong, 0], X_test_s[wrong, 1], facecolors="none",
            edgecolors="black", s=90, label="wrong")                   # 틀린 환자
plt.xlabel("mean radius (scaled)")
plt.ylabel("mean texture (scaled)")
plt.legend()
plt.show()

# %% [markdown]
# # 데이터 준비

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, ConfusionMatrixDisplay

cancer = load_breast_cancer()
features = ["worst perimeter", "worst concave points"]        # 그림을 그리려고 2개만 사용
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)[features].values
y = (cancer.target == 0).astype(int)                          # 악성 = 1, 양성 = 0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print(X_train_s.shape, X_test_s.shape)                        # (455, 2) (114, 2)

# %% [markdown]
# # 2. 마할라노비스 분류기

# %%
class MahalanobisClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = {}
        for c in self.classes_:
            Xc = X[y == c]
            self.models_[c] = (Xc.mean(axis=0), np.linalg.inv(np.cov(Xc, rowvar=False)))
        return self

    def distances(self, X):                                   # 유형별 거리 (행: 환자, 열: 유형)
        dist = []
        for c in self.classes_:
            mean, inv = self.models_[c]
            diff = X - mean
            dist.append(np.sqrt(np.sum(diff @ inv * diff, axis=1)))
        return np.column_stack(dist)

    def predict(self, X):
        return self.classes_[self.distances(X).argmin(axis=1)]

# %% [markdown]
# # 3. 네 모델 학습

# %%
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42),
    "Logistic": LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Mahalanobis": MahalanobisClassifier(),
}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    print(f"{name:14s} 정확도 {accuracy_score(y_test, pred):.3f}  재현율 {recall_score(y_test, pred):.3f}")

# %% [markdown]
# # 4. 영역 그리기

# %%
xx, yy = np.meshgrid(np.linspace(-0.05, 1.05, 300), np.linspace(-0.05, 1.05, 300))
grid = np.c_[xx.ravel(), yy.ravel()]

def draw_points(ax, X, y, **kw):
    ax.scatter(*X[y == 0].T, c="tab:blue", s=18, label="benign", **kw)
    ax.scatter(*X[y == 1].T, c="tab:red", s=18, label="malignant", **kw)
    ax.set(xlabel="worst perimeter (scaled)", ylabel="worst concave points (scaled)")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, (name, model) in zip(axes.ravel(), models.items()):
    region = model.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5], colors=["tab:blue", "tab:red"], alpha=0.15)
    draw_points(ax, X_test_s, y_test)
    pred = model.predict(X_test_s)
    wrong = pred != y_test
    ax.scatter(*X_test_s[wrong].T, facecolors="none", edgecolors="black", s=100, label="wrong")
    ax.set_title(f"{name} (acc {accuracy_score(y_test, pred):.3f}, wrong {wrong.sum()})")
axes[0, 0].legend(loc="lower right")
plt.tight_layout()
plt.show()

# %% [markdown]
# # 5. 네 모델의 판단과정

# %%
i = 112                                                       # 네 모델의 답이 갈리는 환자
p = X_test_s[[i]]
print("원래 값:", X_test[i], " 정답:", "malignant" if y_test[i] else "benign")

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

# (1) 의사결정트리: 질문을 따라 내려감
ax = axes[0, 0]
plot_tree(models["Decision Tree"], feature_names=["perimeter", "concave pts"],
          class_names=["benign", "malignant"], filled=True, impurity=False, fontsize=6, ax=ax)
ax.set_title("Decision Tree: yes/no questions")

# (2) 로지스틱: 점수 → 시그모이드 → 확률
ax = axes[0, 1]
logi = models["Logistic"]
z = logi.decision_function(X_test_s)
zz = np.linspace(z.min() - 1, z.max() + 1, 200)
ax.plot(zz, 1 / (1 + np.exp(-zz)), color="gray")
ax.scatter(z, logi.predict_proba(X_test_s)[:, 1], c=np.where(y_test == 1, "tab:red", "tab:blue"), s=18)
zp, pp = logi.decision_function(p)[0], logi.predict_proba(p)[0, 1]
ax.scatter(zp, pp, marker="*", s=350, c="gold", edgecolors="black", zorder=5)
ax.axhline(0.5, ls="--", color="black", lw=1)
ax.set(title=f"Logistic: P(malignant) = {pp:.2f}", xlabel="score z", ylabel="probability")

# (3) KNN: 가까운 5명의 투표
ax = axes[1, 0]
dist, idx = models["KNN"].kneighbors(p)
draw_points(ax, X_train_s, y_train, alpha=0.35)
for j in idx[0]:
    ax.plot([p[0, 0], X_train_s[j, 0]], [p[0, 1], X_train_s[j, 1]], color="black", lw=1)
ax.scatter(*X_train_s[idx[0]].T, c=np.where(y_train[idx[0]] == 1, "tab:red", "tab:blue"),
           s=60, edgecolors="black", zorder=4)
ax.scatter(*p[0], marker="*", s=250, c="gold", edgecolors="black", zorder=5)
r = dist.max() * 2.5
ax.set(xlim=(p[0, 0] - r, p[0, 0] + r), ylim=(p[0, 1] - r, p[0, 1] + r),
       title=f"KNN: malignant votes {y_train[idx[0]].sum()} / 5")

# (4) 마할라노비스: 두 중심까지의 거리
ax = axes[1, 1]
maha = models["Mahalanobis"]
draw_points(ax, X_train_s, y_train, alpha=0.35)
D = maha.distances(grid)
for c, color in [(0, "tab:blue"), (1, "tab:red")]:
    ax.contour(xx, yy, D[:, c].reshape(xx.shape), levels=[1, 2, 3], colors=color, linewidths=1)
    mean = maha.models_[c][0]
    ax.scatter(*mean, marker="X", s=180, c=color, edgecolors="black", zorder=4)
    ax.plot([p[0, 0], mean[0]], [p[0, 1], mean[1]], color=color, ls="--")
ax.scatter(*p[0], marker="*", s=350, c="gold", edgecolors="black", zorder=5)
db, dm = maha.distances(p)[0]
ax.set_title(f"Mahalanobis: benign {db:.2f} vs malignant {dm:.2f}")
plt.tight_layout()
plt.show()

for name, model in models.items():
    print(f"{name:14s} → {'malignant' if model.predict(p)[0] else 'benign'}")

# %% [markdown]
# # 6. 혼동행렬

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, (name, model) in zip(axes, models.items()):
    cm = confusion_matrix(y_test, model.predict(X_test_s))
    ConfusionMatrixDisplay(cm, display_labels=["benign", "malignant"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix

cancer = load_breast_cancer()
X_all = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = (cancer.target == 0).astype(int)                           # 악성 = 1
top10 = ["worst perimeter", "worst radius", "mean concave points", "worst area",
         "worst concave points", "mean perimeter", "mean area", "mean radius",
         "area error", "worst concavity"]                      # 논문 그림 1 순서
groups = {5: top10[:5], 10: top10, 30: list(X_all.columns)}

def build_cnn(n_features):                                     # 논문 그림 2 구조
    model = keras.Sequential([
        layers.Input(shape=(n_features, 1)),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2, padding="same"),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2, padding="same"),
        layers.Flatten(),
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid"),                 # 악성일 확률
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.001),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model

build_cnn(10).summary()                                        # 전체 파라미터 22,561개

# %%
keras.utils.set_random_seed(42)
X_train, X_test, y_train, y_test = train_test_split(
    X_all[top10].values, y, test_size=0.2, random_state=42, stratify=y)
scaler = MinMaxScaler()
X_train_c = scaler.fit_transform(X_train)[..., np.newaxis]     # (455, 10) → (455, 10, 1)
X_test_c = scaler.transform(X_test)[..., np.newaxis]

cnn = build_cnn(10)
history = cnn.fit(X_train_c, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)
pred = (cnn.predict(X_test_c, verbose=0).ravel() >= 0.5).astype(int)
print("정확도", round(accuracy_score(y_test, pred), 3), "재현율", round(recall_score(y_test, pred), 3))
print(confusion_matrix(y_test, pred))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, m in zip(axes, ["loss", "accuracy"]):
    ax.plot(history.history[m], label="train")
    ax.plot(history.history["val_" + m], label="validation")
    ax.set(title=m, xlabel="epoch")
    ax.legend()
plt.tight_layout()
plt.show()

# %%
rows = []
for n, cols in groups.items():
    X = X_all[cols].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(cv.split(X, y), 1):
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        scaler = MinMaxScaler()
        X_tr = scaler.fit_transform(X[tr])[..., np.newaxis]    # fit은 train에만
        X_te = scaler.transform(X[te])[..., np.newaxis]
        model = build_cnn(n)                                   # 겹마다 새 모델
        model.fit(X_tr, y[tr], epochs=100, batch_size=32, verbose=0)
        pred = (model.predict(X_te, verbose=0).ravel() >= 0.5).astype(int)
        rows.append([n, fold, accuracy_score(y[te], pred) * 100,
                     recall_score(y[te], pred) * 100, precision_score(y[te], pred) * 100])
    print(n, "개 특징 완료")
result = pd.DataFrame(rows, columns=["특징 수", "fold", "정확도", "재현율", "정밀도"])
print(result.groupby("특징 수")[["정확도", "재현율", "정밀도"]].mean().round(1))

# %%
from sklearn.ensemble import RandomForestClassifier

def gini_top(X, y, k=10):
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=X.columns)   # 지니 중요도
    return imp.sort_values(ascending=False).head(k)

top = gini_top(X_all, y)                                        # 논문 그림과 비교용
print(top.round(3))
print("논문과 겹치는 특징:", len(set(top.index) & set(top10)), "/ 10")

top[::-1].plot.barh(figsize=(7, 4), title="Gini importance (top 10)")
plt.tight_layout()
plt.show()

# %%
rows = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tr, te) in enumerate(cv.split(X_all, y), 1):
    cols = gini_top(X_all.iloc[tr], y[tr]).index                # test를 보지 않고 특징 선택
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_all.iloc[tr][cols])[..., np.newaxis]
    X_te = scaler.transform(X_all.iloc[te][cols])[..., np.newaxis]
    model = build_cnn(10)
    model.fit(X_tr, y[tr], epochs=100, batch_size=32, verbose=0)
    pred = (model.predict(X_te, verbose=0).ravel() >= 0.5).astype(int)
    rows.append([fold, accuracy_score(y[te], pred) * 100, recall_score(y[te], pred) * 100])
print(pd.DataFrame(rows, columns=["fold", "정확도", "재현율"]).mean().round(1))
