# 2026-12-29 Python 머신러닝·딥러닝 13일차 — 군집 분석: K-means·병합 군집·DBSCAN·GMM
# Drive의 Colab 노트북 05_Clustering(K-mean,DBSCAN).ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, !apt-get)은 주석으로 바꿨어요.
#
# 흐름: iris K-means(K 비교·WSS·실루엣) → 유방암 데이터로 K 자동 선택·임시 정답 분류·진짜 정답 검토
#       → 이미지 벡터 양자화(연꽃·china.jpg·복원 함수) → 원형 이상치 제거 → PCA + K-means
#       → 병합 군집(연결 방법·덴드로그램) → DBSCAN(make_moons·역할 확인) → GMM(AIC·BIC·타원·실루엣)
#
# 사진(flowerimage.jpg, lenaimage.jpg)은 저장소에 없어요. 다른 위치면 DATA_DIR=경로/ 로 지정해요.
import os
DATA_DIR = os.environ.get("DATA_DIR", "/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/")


# %% [markdown]
# # 20261229 박재순 AI파이썬 13회차

# %%
# 한글 폰트 설치·등록 → 테마 설정 (Colab 런타임을 새로 시작할 때마다 실행)
# !apt-get update -qq
# !apt-get install fonts-nanum* -qq

import matplotlib.font_manager as fm
import seaborn as sns

fe = fm.FontEntry(fname='/usr/share/fonts/truetype/nanum/NanumGothic.ttf', name='NanumGothic')
if os.path.exists(fe.fname):                  # 폰트 파일이 있을 때만
    fm.fontManager.ttflist.insert(0, fe)      # 1) 폰트 등록

sns.set_theme(style="whitegrid", font_scale=1.4,       # 2) 테마 + 한글 설정
              rc={"font.family": "NanumGothic", "axes.unicode_minus": False})

# %%
# kmean의 활용 : label 결정, 벡터 양자화, 원형이상치 제거, 대분류
import matplotlib.pyplot as plt
from sklearn import cluster, datasets
import seaborn as sns
iris = datasets.load_iris()
X = iris.data[:, :2]
y_iris = iris.target
km2 = cluster.KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
km3 = cluster.KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
km4 = cluster.KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)

# %%
import pandas as pd
from sklearn.metrics import silhouette_score

fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharex=True, sharey=True)
for ax, km in zip(axes, [km2, km3, km4]):
    ax.scatter(X[:, 0], X[:, 1], c=km.labels_, cmap="viridis", s=30)
    ax.scatter(*km.cluster_centers_.T, c="red", marker="X", s=200, edgecolors="black")   # 중심
    ax.set_title(f"K={km.n_clusters}, WSS={km.inertia_:.1f}")
axes[3].scatter(X[:, 0], X[:, 1], c=y_iris, cmap="viridis", s=30)      # 실제 품종
axes[3].set_title("Actual species")
for ax in axes:
    ax.set(xlabel="sepal length (cm)", ylabel="sepal width (cm)")
plt.tight_layout()
plt.show()

for km in [km2, km3, km4]:
    print(km.n_clusters, round(km.inertia_, 1), round(silhouette_score(X, km.labels_), 3))
print(pd.crosstab(iris.target_names[y_iris], km3.labels_, rownames=["species"], colnames=["cluster"]))

# %%
km3.inertia_   # 각 점과 자기 군집 중심 사이 거리의 제곱합 (WSS), 약 37.05

# %%
d = km3.transform(X)                   # 점마다 중심 3개까지의 거리, (150, 3)
nearest = d.min(axis=1)                # 가장 가까운 중심까지의 거리
print((nearest ** 2).sum())            # km3.inertia_와 같음

for k in range(3):                     # 군집별로 나눠 보기
    print(k, (nearest[km3.labels_ == k] ** 2).sum())

# %%
from sklearn.metrics import silhouette_score, silhouette_samples
silhouette_scores = {
    "K=2" : silhouette_score(X, km2.labels_),
    "K=3" : silhouette_score(X, km3.labels_),
    "K=4" : silhouette_score(X, km4.labels_),
}
print(silhouette_scores)

# %%
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharex=True)
for ax, km in zip(axes, [km2, km3, km4]):
    s = silhouette_samples(X, km.labels_)              # 점마다 실루엣
    start = 0
    for k in range(km.n_clusters):
        sk = np.sort(s[km.labels_ == k])               # 군집별로 정렬
        ax.barh(range(start, start + len(sk)), sk, height=1.0, label=f"cluster {k} (n={len(sk)})")
        start += len(sk) + 5
    ax.axvline(s.mean(), color="red", ls="--")         # 전체 평균
    ax.set(title=f"K={km.n_clusters}, mean={s.mean():.3f}", xlabel="silhouette", yticks=[])
    ax.legend(loc="lower right", fontsize=8)
    print(km.n_clusters, "음수인 점:", (s < 0).sum())
plt.tight_layout()
plt.show()

# %%
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

# %%
# 거리를 쓰는 모델(KNN, K-means, DBSCAN)은 scaling이 필요
def select_best_k(X_train_scaled, k_candidates: range = range(2, 7)):    # 후보 K: 2~6
  scores: dict[int, float] = {}                                          # {K: 실루엣 점수}
  for k in k_candidates:
    km = cluster.KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = km.fit_predict(X_train_scaled)                              # 학습 + 각 점의 군집 번호
    scores[k] = float(silhouette_score(X_train_scaled, labels))          # 전체 평균 실루엣
  best_k = max(scores, key=scores.get)                                   # 점수가 가장 큰 K
  return best_k, scores                                                  # 최적의 K, 모든 K의 점수

# %%
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def model_learn():
  ds = load_breast_cancer()
  X = pd.DataFrame(ds.data, columns=ds.feature_names)
  y_true_audit = pd.Series(ds.target, name="true_label_audit")           # 검토용 진짜 정답
  X_tr, X_te, y_audit_tr, y_audit_te = train_test_split(
      X, y_true_audit, test_size=0.20, stratify=y_true_audit, random_state=42
  )
  scaler = StandardScaler()
  X_tr_scaled = scaler.fit_transform(X_tr)
  X_te_scaled = scaler.transform(X_te)

  # 1. 군집화: 군집 번호를 정답처럼 만들기
  best_k, sil_scores = select_best_k(X_tr_scaled, range(2, 7))
  print("best_k:", best_k, sil_scores)
  kmeans = cluster.KMeans(n_clusters=best_k, n_init=20, random_state=42)
  y_cluster_tr = kmeans.fit_predict(X_tr_scaled)
  y_cluster_te = kmeans.predict(X_te_scaled)

  # 2. 분류: 군집 번호를 맞히도록 학습
  clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  cv_f1 = cross_val_score(clf, X_tr_scaled, y_cluster_tr, cv=cv, scoring="f1_macro")
  print(f"CV F1: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
  clf.fit(X_tr_scaled, y_cluster_tr)
  y_pred_te = clf.predict(X_te_scaled)
  print(confusion_matrix(y_cluster_te, y_pred_te))
  print("\n[Test Classification Report]")
  print(classification_report(y_cluster_te, y_pred_te, digits=4))

  # 3. 검토: 군집이 진짜 정답과 맞는지
  audit_df = pd.crosstab(
      pd.Series(y_cluster_tr, name="cluster_id"),
      y_audit_tr.reset_index(drop=True),
  )
  print("[Audit Crosstab]")
  print(audit_df)

model_learn()

# %%
2*0.9733*0.9865 / (0.9733+0.9865)

# %%
2*0.9744*0.9500 / (0.9744+0.9500)

# %%
def model_learn():
  ds = load_breast_cancer()
  X = pd.DataFrame(ds.data, columns=ds.feature_names)
  y_true_audit = pd.Series(ds.target, name="true_label_audit")           # 0=악성, 1=양성
  X_tr, X_te, y_audit_tr, y_audit_te = train_test_split(
      X, y_true_audit, test_size=0.20, stratify=y_true_audit, random_state=42
  )
  scaler = StandardScaler()
  X_tr_scaled = scaler.fit_transform(X_tr)
  X_te_scaled = scaler.transform(X_te)

  # 1. 군집화
  best_k, sil_scores = select_best_k(X_tr_scaled, range(2, 7))
  print("best_k:", best_k, sil_scores)
  kmeans = cluster.KMeans(n_clusters=best_k, n_init=20, random_state=42)
  y_cluster_tr = kmeans.fit_predict(X_tr_scaled)
  y_cluster_te = kmeans.predict(X_te_scaled)

  # ★ 추가: 군집 번호를 실제 라벨에 맞추기 (train만 보고 정함)
  mapping = pd.crosstab(y_cluster_tr, y_audit_tr.values).idxmax(axis=1)
  print("mapping:", mapping.to_dict())                                   # {0: 1, 1: 0}
  y_cluster_tr = mapping.loc[y_cluster_tr].to_numpy()
  y_cluster_te = mapping.loc[y_cluster_te].to_numpy()

  # 2. 분류: 군집을 맞히도록 학습
  clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  cv_f1 = cross_val_score(clf, X_tr_scaled, y_cluster_tr, cv=cv, scoring="f1_macro")
  print(f"CV F1: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
  clf.fit(X_tr_scaled, y_cluster_tr)
  y_pred_te = clf.predict(X_te_scaled)
  print(confusion_matrix(y_cluster_te, y_pred_te))
  print("\n[Test Classification Report]")                                # 군집과 비교
  print(classification_report(y_cluster_te, y_pred_te, digits=4))

  # 3. 검토: 진짜 정답과 비교
  audit_df = pd.crosstab(
      pd.Series(y_cluster_tr, name="cluster_id"),
      y_audit_tr.reset_index(drop=True),
  )
  print("[Audit Crosstab]")
  print(audit_df)
  print("[Test Audit]")
  print(confusion_matrix(y_audit_te, y_pred_te))
  print(classification_report(y_audit_te, y_pred_te, target_names=ds.target_names, digits=4))

model_learn()

# %%
import matplotlib.pyplot as plt
from sklearn import cluster

image = plt.imread(DATA_DIR + "flowerimage.jpg")
plt.figure(figsize = (5,3))
plt.imshow(image)

# %%
# 이미지의 사이즈를 바이트 사이즈로 계산
print("이미지 바이트 수", image.shape[0] * image.shape[1] * image.shape[2])
print("숫자 개수:", image.size)          # 599427
# 아래 정규화 셀을 먼저 실행하면 float64라서 8바이트, 4,795,416이 나와요
print("숫자 하나의 바이트:", image.itemsize)   # 1 (uint8)
print("전체 바이트:", image.nbytes)       # 599427 = size × itemsize

# %%
# 두번실행금지
x, y ,z = image.shape
image = np.array(image, dtype=np.float64) / 255 # 정규화
image_2d = image.reshape(x*y, z)
image_2d.shape

# %%
kmeans_cluster = cluster.KMeans(n_clusters=16, random_state=42) # 16개의 컬러값으로 군집화
kmeans_cluster.fit(image_2d)
cluster_centers = kmeans_cluster.cluster_centers_
cluster_centers

# %%
cluster_labels = kmeans_cluster.labels_                  # 픽셀마다 대표색 번호
counts = np.bincount(cluster_labels, minlength=16)       # 색마다 픽셀 수
order = counts.argsort()[::-1]                           # 많이 쓰인 순서

plt.figure(figsize=(12, 2))
plt.imshow(cluster_centers[order][np.newaxis])           # (16, 3) → (1, 16, 3)
plt.xticks(range(16), [f"{p:.1f}%" for p in counts[order] / counts.sum() * 100])
plt.yticks([])
plt.show()

print((cluster_centers[order] * 255).round().astype(int))    # 익숙한 0~255 값

# %%
new_image = cluster_centers[cluster_labels].reshape(x, y, z)
plt.figure(figsize=(5, 3))
plt.imshow(new_image)
plt.axis("off")
plt.show()

# %%
new_image = cluster_centers[cluster_labels].reshape(x, y, z)
diff = np.sqrt(((image - new_image) ** 2).sum(axis=2))     # 픽셀마다 원래 색과 대표색의 거리

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(image)
axes[0].set_title("Original")
axes[1].imshow(new_image)
axes[1].set_title("K=16")
axes[2].imshow(diff, cmap="hot")                           # 밝을수록 많이 달라진 곳
axes[2].set_title("Difference")
for ax in axes:
    ax.axis("off")
plt.show()

print((diff ** 2).sum(), kmeans_cluster.inertia_)          # 거의 같은 값

# %%
# vector 양자화
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn import cluster

# 1. 이미지 → 픽셀 표
img = np.array(Image.open(DATA_DIR + "flowerimage.jpg").convert("RGB")) / 255.0     # 0~1로 변환
h, w, c = img.shape
pixels = img.reshape(-1, 3)                                        # (447, 447, 3) → (199809, 3)
print(img.shape, "→", pixels.shape, "색:", len(np.unique(pixels, axis=0)))

# 2. 1만 픽셀만 뽑아 학습 (속도를 위해)
rng = np.random.default_rng(42)
sample = pixels[rng.choice(len(pixels), min(10000, len(pixels)), replace=False)]

# 3. 양자화
def quantize(k):
    km = cluster.KMeans(n_clusters=k, n_init=4, random_state=42).fit(sample)
    labels = km.predict(pixels)                                    # 모든 픽셀의 대표색 번호
    new_img = km.cluster_centers_[labels].reshape(h, w, 3)         # 번호 → 색 → 이미지
    return new_img, km.cluster_centers_, labels

# 4. 비교
fig, axes = plt.subplots(2, 3, figsize=(13, 9))
axes = axes.ravel()
axes[0].imshow(img)
axes[0].set_title("Original")
for ax, k in zip(axes[1:], [2, 4, 8, 16, 64]):
    new_img, centers, labels = quantize(k)
    mse = ((img - new_img) ** 2).mean()                            # 원본과의 차이
    ax.imshow(new_img.clip(0, 1))
    ax.set_title(f"K={k}, MSE={mse:.4f}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()

# %%
from sklearn.datasets import load_sample_image
from sklearn.utils import shuffle
from time import time
import numpy as np
n_colors = 64
china = load_sample_image("china.jpg")
print(type(china))
china = np.array(china, dtype=np.float64) / 255
w, h, d = original_shape = tuple(china.shape)
print(w,h,d)

# %%
import matplotlib.pyplot as plt
from sklearn import cluster
from sklearn.metrics import pairwise_distances_argmin

image_array = china.reshape(w * h, d)                                  # (273280, 3)

# 1. K-means: 1,000개 픽셀로 배우고 전체에 적용
t0 = time()
sample = shuffle(image_array, random_state=0, n_samples=1000)
km = cluster.KMeans(n_clusters=n_colors, random_state=0).fit(sample)
labels = km.predict(image_array)
print(f"K-means: {time() - t0:.2f}초")

# 2. 비교용: 픽셀에서 무작위로 64색 뽑기
random_colors = shuffle(image_array, random_state=0, n_samples=n_colors)
labels_random = pairwise_distances_argmin(random_colors, image_array, axis=0)   # 가장 가까운 색 번호

# 3. 사진으로 되돌려 비교
img_km = km.cluster_centers_[labels].reshape(w, h, d)
img_random = random_colors[labels_random].reshape(w, h, d)
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, im, title in zip(axes, [china, img_km, img_random], ["Original", "K-means (64)", "Random (64)"]):
    ax.imshow(im)
    ax.set_title(f"{title}, MSE={((china - im) ** 2).mean():.5f}")
    ax.axis("off")
plt.tight_layout()
plt.show()

# %%
# 이미지 복원 함수
def recreate_image(codebook, labels, w, h):
  d = codebook.shape[1]                          # 색 개수: 3
  image = np.zeros((w, h, d))                    # 검은 빈 사진
  label_idx = 0                                  # 지금 몇 번째 픽셀인지
  for i in range(w):                             # 줄마다
    for j in range(h):                           # 그 줄의 칸마다
      image[i][j] = codebook[labels[label_idx]]  # 번호 → 대표색
      label_idx += 1
  return image                                   # ★ 모든 반복이 끝난 뒤

# %%
plt.figure(1)
plt.clf()
ax = plt.axes([0, 0, 1, 1])
plt.axis("off")
plt.title("Original (96,615 colors)")
plt.imshow(china)

plt.figure(2)
plt.clf()
ax = plt.axes([0, 0, 1, 1])
plt.axis("off")
plt.title("Vector Quantized (VQ) (64 colors, K-Means)")
plt.imshow(recreate_image(km.cluster_centers_, labels, w, h))    # km: 학습한 모델 이름

plt.show()                                                       # 마지막에 한 번만

# %%
# 이미지를 다운로드해서 양자화한 다음 출력
from io import BytesIO
import numpy as np
import requests
import matplotlib.pyplot as plt
from PIL import Image
from sklearn import cluster
from sklearn.utils import shuffle

# 1. 다운로드 (주소와 파일 경로 모두 가능)
def load_image(src):
  if src.startswith("http"):
    res = requests.get(src, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    res.raise_for_status()                                  # 다운로드 실패 시 오류로 알림
    src = BytesIO(res.content)                              # 받은 바이트를 파일처럼 사용
  img = Image.open(src).convert("RGB")                      # 투명 채널이 있어도 색 3개로
  return np.array(img, dtype=np.float64) / 255

# 2. 복원
def recreate_image(codebook, labels, w, h):
  d = codebook.shape[1]
  image = np.zeros((w, h, d))
  label_idx = 0
  for i in range(w):
    for j in range(h):
      image[i][j] = codebook[labels[label_idx]]
      label_idx += 1
  return image

# 3. 양자화
def quantize_image(image, n_colors=64):
  w, h, d = image.shape
  image_array = image.reshape(w * h, d)
  sample = shuffle(image_array, random_state=0, n_samples=min(5000, w * h))
  model = cluster.KMeans(n_clusters=n_colors, n_init=4, random_state=42).fit(sample)
  labels = model.predict(image_array)
  return recreate_image(model.cluster_centers_, labels, w, h)

# 4. 출력
src = DATA_DIR + "lenaimage.jpg"
photo = load_image(src)
print(photo.shape, "색:", len(np.unique(photo.reshape(-1, 3), axis=0)))

fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
axes[0].imshow(photo)
axes[0].set_title("Original")
for ax, k in zip(axes[1:], [4, 16, 64]):
  result = quantize_image(photo, k)
  ax.imshow(result)
  ax.set_title(f"K={k}, MSE={((photo - result) ** 2).mean():.4f}")
for ax in axes:
  ax.axis("off")
plt.tight_layout()
plt.show()

# %%
# 원형 이상치 제거
from sklearn.datasets import make_blobs
X, label = make_blobs(100, centers = 1)          # 시드가 없어 실행할 때마다 달라요
X.shape

# %%
from sklearn.cluster import KMeans
kmeans = cluster.KMeans(n_clusters=1)
kmeans.fit(X)

# %%
f, ax = plt.subplots(figsize=(7,5))
ax.set_title('원형이상치 제거')
ax.scatter(X[:,0], X[:,1], label="Points")
ax.scatter(kmeans.cluster_centers_[:,0],
           kmeans.cluster_centers_[:,1], label='Centroid', color='r')
ax.legend(loc='best')

# %%
distance = kmeans.transform(X)
print(distance.shape)                      # (100, 1)

np.sort(distance.ravel())                  # 방법 1: (100,)으로 펴서 정렬
#np.sort(distance, axis=0)                  # 방법 2: 세로 방향으로 정렬, (100, 1) 유지

# %%
order = np.argsort(distance.ravel())[::-1]     # 먼 점부터의 위치
top5 = order[:5]                               # 가장 먼 5개
print(top5)
print(distance.ravel()[top5])                  # 그 점들의 거리
print(X[top5])                                 # 그 점들의 좌표

X_clean = np.delete(X, top5, axis=0)           # 5개 제거
print(X_clean.shape)                           # (95, 2)

# %%
print(distance.ravel()[top5][0] == distance.max())     # True면 정상

# %%
center = kmeans.cluster_centers_[0]
dist = kmeans.transform(X).ravel()            # 점마다 중심까지의 거리
limit = np.percentile(dist, 95)               # 가까운 95%까지가 원 안
outlier = dist > limit                        # True면 이상치
X_clean = X[~outlier]                         # ~는 반대: 이상치가 아닌 점만
print("반지름:", round(limit, 2), "이상치:", outlier.sum(), "남은 점:", X_clean.shape)

f, ax = plt.subplots(figsize=(6, 6))
ax.set_title("Circular outlier removal")
ax.scatter(X_clean[:, 0], X_clean[:, 1], label="Points")
ax.scatter(X[outlier, 0], X[outlier, 1], color="r", label="Outliers")
ax.scatter(center[0], center[1], color="k", marker="X", s=150, label="Centroid")
ax.add_patch(plt.Circle(center, limit, fill=False, ls="--", color="r"))    # 경계 원
ax.set_aspect("equal")                        # 원이 찌그러지지 않게
ax.legend(loc="best")
plt.show()

# %%
# 문제 : 이상치의 임계치가 상위 5% 거리로 이상치를 판정한다
# 해당 데이터를 시각화
dist = kmeans.transform(X).ravel()            # 점마다 중심까지의 거리, (100,)
limit = np.percentile(dist, 95)               # 임계치: 상위 5%의 경계
outlier = dist > limit                        # 임계치보다 멀면 이상치
center = kmeans.cluster_centers_[0]
print("임계치:", round(limit, 3), "이상치:", outlier.sum(), "개")

f, axes = plt.subplots(1, 2, figsize=(13, 5.5))
# 왼쪽: 거리의 분포와 임계치
axes[0].hist(dist, bins=20, edgecolor="white")
axes[0].axvline(limit, color="r", ls="--", label=f"95% = {limit:.2f}")
axes[0].set(title="Distance from centroid", xlabel="distance", ylabel="count")
axes[0].legend()

# 오른쪽: 원으로 본 이상치
axes[1].scatter(X[~outlier, 0], X[~outlier, 1], label="Points")
axes[1].scatter(X[outlier, 0], X[outlier, 1], color="r", label="Outliers (top 5%)")
axes[1].scatter(center[0], center[1], color="k", marker="X", s=150, label="Centroid")
axes[1].add_patch(plt.Circle(center, limit, fill=False, ls="--", color="r"))
axes[1].set_aspect("equal")
axes[1].set_title("Circular outlier removal")
axes[1].legend(loc="best")
plt.tight_layout()
plt.show()

# %%
# PCA + Kmeans 결합시 효과
# 메모리와 계산량 감소 크고 변수가 많을수록 유리해요
# 겹치는 변수 정리 상관이 높은 변수들을 한 축으로
# 잡음 감소	작은 분산의 축을 버림
# 시각화	2차원으로 그려 군집을 눈으로 확인
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

digits = load_digits()
X_d, y_d = digits.data, digits.target                    # (1797, 64)

rows = []
for n in [None, 30, 10, 2]:
  if n is None:
    Z, var = X_d, 1.0                                    # PCA 없이
  else:
    pca = PCA(n_components=n, random_state=42)
    Z = pca.fit_transform(X_d)
    var = pca.explained_variance_ratio_.sum()            # 남은 정보의 비율
  km_d = KMeans(n_clusters=10, n_init=20, random_state=42).fit(Z)
  rows.append([n or 64, var, adjusted_rand_score(y_d, km_d.labels_),
               silhouette_score(Z, km_d.labels_), silhouette_score(X_d, km_d.labels_)])
print(pd.DataFrame(rows, columns=["차원", "설명한 분산", "ARI", "실루엣(줄인)", "실루엣(원래)"]).round(3))

# 군집은 30차원에서, 그림은 2차원에서
Z30 = PCA(n_components=30, random_state=42).fit_transform(X_d)
Z2 = PCA(n_components=2, random_state=42).fit_transform(X_d)
km_d = KMeans(n_clusters=10, n_init=20, random_state=42).fit(Z30)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, c, title in zip(axes, [km_d.labels_, y_d], ["K-means clusters (PCA 30)", "Actual digits"]):
  s = ax.scatter(Z2[:, 0], Z2[:, 1], c=c, cmap="tab10", s=12)
  ax.set(title=title, xlabel="PC1", ylabel="PC2")
  fig.colorbar(s, ax=ax)
plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

iris = datasets.load_iris()
X = iris.data                                        # (150, 4)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)                         # (150, 2)
print(pca.explained_variance_ratio_.sum())           # 0.978

kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
kmeans.fit(X_pca)
y_kmeans = kmeans.predict(X_pca)

plt.figure(figsize=(10, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_kmeans, cmap="Set2",
            marker="x", s=100, label="K-means Clusters")
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            c="red", marker="o", s=200, label="Cluster Centers")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.title("PCA + K-Means")
plt.show()

# %%
# Agglomerative clustering (병합 군집, 계층적 군집의 한 종류)
# 상향식 비지도 학습: 점 하나하나가 군집 → 가장 가까운 두 군집을 반복해서 병합
# 탐색적 군집: 덴드로그램을 보고 군집 수를 정할 수 있음
# linkage (연결): 두 군집 사이의 거리를 재는 방법
#   single   : 가장 가까운 두 점의 거리
#   complete : 가장 먼 두 점의 거리
#   average  : 모든 점 쌍의 거리의 평균
#   ward     : 병합할 때 늘어나는 군집 내 제곱합(WSS) (기본값)
# → 어떤 방법이든 이 값이 "가장 작은" 두 군집을 먼저 병합

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram

X_iris, y_iris = datasets.load_iris(return_X_y=True)

# 1. 덴드로그램으로 군집 수 탐색
Z = linkage(X_iris, "ward")
plt.figure(figsize=(9, 5))
dendrogram(Z, truncate_mode="lastp", p=20, color_threshold=10)   # 마지막 20묶음만 표시
plt.axhline(10, color="r", ls="--")                              # 이 높이에서 자르면 3개
plt.title("iris (ward)")
plt.show()

# 2. 연결 방법 비교
for m in ["ward", "complete", "average", "single"]:
  agg = AgglomerativeClustering(n_clusters=3, linkage=m).fit(X_iris)
  print(m, np.bincount(agg.labels_), round(adjusted_rand_score(y_iris, agg.labels_), 3))

# %%
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import dendrogram, ward

X, y = make_blobs(random_state=0, n_samples=12)
linkage_array = ward(X)                      # 병합 과정 기록, (11, 4)
dendrogram(linkage_array)
ax = plt.gca()                               # 지금 그린 그림 가져오기
bounds = ax.get_xbound()                     # 가로축의 왼쪽 끝과 오른쪽 끝
ax.plot(bounds, [7.25, 7.25], "--", c="k")   # 가로 점선
ax.plot(bounds, [4, 4], "--", c="k")
ax.text(bounds[1], 7.25, " 두 개 클러스터", va="center", fontdict={"size": 15})
ax.text(bounds[1], 4, " 세 개 클러스터", va="center", fontdict={"size": 15})
plt.xlabel("샘플 번호")
plt.ylabel("클러스터 거리")
plt.show()

# %%
from scipy.cluster.hierarchy import fcluster
fcluster(linkage_array, t=4, criterion="distance")     # 높이 4에서 자르기, 번호는 1부터

# %%
# DBSCAN
# !pip install mglearn

# %%
# DBSCAN
# 데이터의 형태 따라서 모델 선택
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import mglearn

X, y = make_moons(n_samples=200, noise=0.05, random_state=0)
scaler = StandardScaler()
scaler.fit(X)
X_scaled = scaler.transform(X)
dbscan = DBSCAN(eps=0.5, min_samples=10)
clusters = dbscan.fit_predict(X_scaled)
plt.scatter(X_scaled[:, 0],X_scaled[:,1], c=clusters, s=60, edgecolors='black')
plt.xlabel("특성0")
plt.ylabel("특성1")

# %%
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

models = {
    "K-means": KMeans(n_clusters=2, n_init=10, random_state=42),
    "Agglomerative (ward)": AgglomerativeClustering(n_clusters=2),
    "DBSCAN": DBSCAN(eps=0.5, min_samples=10),
}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, model) in zip(axes, models.items()):
    c = model.fit_predict(X_scaled)
    ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=c, s=60, edgecolors="black")
    ax.set_title(f"{name}, ARI={adjusted_rand_score(y, c):.2f}")
plt.tight_layout()
plt.show()

# %%
import mglearn
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs

X, y = make_blobs(random_state=0, n_samples=12)
print(DBSCAN().fit_predict(X))                              # 기본값
print(DBSCAN(eps=1.5, min_samples=3).fit_predict(X))        # 값을 조절

mglearn.plots.plot_dbscan()                                 # 값 12가지 조합 비교
plt.show()

# %%
import numpy as np
from scipy.spatial.distance import cdist

db = DBSCAN(eps=1.5, min_samples=3).fit(X)
D = cdist(X, X)                                         # 모든 점 사이의 거리, (12, 12)
for i in range(12):
    near = np.where(D[i] <= 1.5)[0]                     # 반경 안의 점 번호
    if i in db.core_sample_indices_:
        role = "Core"
    else:
        role = "Noise" if db.labels_[i] == -1 else "Border"
    print(i, near, len(near), role, "군집", db.labels_[i])

# %%
# GMM : gaussian mixture model
# 확률 분포 기반 모델
# 타원형으로 그룹핑
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

X, y = make_blobs(n_samples=400, centers=3, cluster_std=0.6, random_state=0)
X = X @ np.array([[0.6, -0.6], [-0.4, 0.8]])               # 비스듬히 늘이기

km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
gmm = GaussianMixture(n_components=3, n_init=5, random_state=42).fit(X)
g = gmm.predict(X)                                         # 확률이 가장 큰 군집
proba = gmm.predict_proba(X)                               # 군집별 확률, 행의 합은 1

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, c, name in zip(axes, [km.labels_, g], ["K-means", "GMM"]):
    ax.scatter(X[:, 0], X[:, 1], c=c, s=25)
    ax.set_title(f"{name}, ARI={adjusted_rand_score(y, c):.2f}")
plt.show()

print(gmm.weights_.round(2))                               # 분포별 비중
i = proba.max(axis=1).argmin()                             # 가장 애매한 점
print(i, proba[i].round(3))                                # [0.632 0.001 0.367]

for k in range(1, 7):                                      # 분포 개수 고르기
    print(k, round(GaussianMixture(n_components=k, n_init=5, random_state=42).fit(X).bic(X), 1))

# %%
# aic, bic를 이용하여 모델평가
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X, y = make_blobs(n_samples=400, centers=3, cluster_std=0.6, random_state=0)
X = X @ np.array([[0.6, -0.6], [-0.4, 0.8]])

rows = []
for k in range(1, 8):
    gmm = GaussianMixture(n_components=k, n_init=5, random_state=42).fit(X)
    rows.append([k, gmm.score(X) * len(X), gmm.aic(X), gmm.bic(X)])     # score는 점 하나의 평균 logL
result = pd.DataFrame(rows, columns=["K", "logL", "AIC", "BIC"]).set_index("K")
print(result.round(1))
print("AIC:", result["AIC"].idxmin(), "BIC:", result["BIC"].idxmin())    # 둘 다 3

result[["AIC", "BIC"]].plot(marker="o", figsize=(7, 4.5))
plt.axvline(result["BIC"].idxmin(), color="gray", ls="--")
plt.xlabel("n_components")
plt.title("AIC / BIC (lower is better)")
plt.show()

# %%
import numpy as np
from sklearn.mixture import GaussianMixture

# 1. K마다 AIC, BIC 구하기
k_range = range(1, 8)
aics, bics = [], []
for k in k_range:
    gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=42, n_init=10).fit(X)
    aics.append(gmm.aic(X))
    bics.append(gmm.bic(X))

# 2. 가장 작은 K 고르기
optimal_k_aic = k_range[np.argmin(aics)]
optimal_k_bic = k_range[np.argmin(bics)]                 # 위치(0부터) → 실제 K
print("AIC:", optimal_k_aic, "BIC:", optimal_k_bic)

# 3. 최종 모델
final_k = optimal_k_bic
gmm_final = GaussianMixture(n_components=final_k, covariance_type="full",
                            random_state=42, n_init=10)
gmm_final.fit(X)
print(gmm_final.weights_.round(2))

# %%
# 그룹 시각화
labels_gmm = gmm_final.predict(X)

plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels_gmm, cmap="viridis", s=40, alpha=0.7)
plt.scatter(gmm_final.means_[:, 0], gmm_final.means_[:, 1],
            c="red", marker="X", s=200, edgecolors="black", label="mean")
plt.title(f"GMM clusters (K={final_k})")
plt.legend()
plt.show()

# %%
from matplotlib.patches import Ellipse

confidence = gmm_final.predict_proba(X).max(axis=1)          # 가장 큰 확률

fig, ax = plt.subplots(figsize=(8, 6))
for k in range(final_k):
    m = labels_gmm == k
    ax.scatter(X[m, 0], X[m, 1], s=60 * confidence[m] ** 4, color=f"C{k}",
               alpha=0.6, label=f"cluster {k} (n={m.sum()})")
    lam, V = np.linalg.eigh(gmm_final.covariances_[k])       # 분산과 방향
    angle = np.degrees(np.arctan2(V[1, 1], V[0, 1]))         # 긴 축의 기울기
    for r in [1, 2]:                                         # 거리 1, 2
        ax.add_patch(Ellipse(gmm_final.means_[k], 2 * r * np.sqrt(lam[1]), 2 * r * np.sqrt(lam[0]),
                             angle=angle, fill=False, color=f"C{k}", lw=1.5))
ax.scatter(*gmm_final.means_.T, c="black", marker="X", s=120, label="mean")
ax.set_title(f"GMM clusters (K={final_k})")
ax.legend()
plt.show()

# %%
from sklearn.metrics import silhouette_score
print(round(silhouette_score(X, labels_gmm), 3))      # 0.456

# %%
VI = np.linalg.inv(gmm_final.covariances_.mean(axis=0))          # 평균 공분산의 역행렬
print(silhouette_score(X, labels_gmm, metric="mahalanobis", VI=VI))
