# 2026-12-30 Python 머신러닝·딥러닝 14일차 — 차원 축소: SVD·PCA·다양체 학습(MDS·LLE·Isomap·UMAP)·LDA·ICA
# Drive의 Colab 노트북 06_Decomposition.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# Colab 전용 명령(!pip, !apt-get)은 주석으로 바꿨고, 노트북에 붙인 그림은 뺐어요.
#
# 흐름: 벡터 DB(chromadb) → 고유값·SVD·저차원 복원(추천, 단어-문서) → PCA의 속(공분산·SVD와 비교) → Kernel PCA
#       → MNIST PCA 95% 복원·노이즈 제거 → IncrementalPCA·memmap → HELLO 점 데이터로 MDS·LLE·Isomap·UMAP
#       → LDA(와인) → FastICA(섞인 신호) → 팀과제용 뇌파 데이터 불러오기
#
# 실행하면 현재 폴더에 chroma_db/, hello.png, mnist_compare.png, my_mnist.data(약 188MB)가 생겨요.
# 마지막 셀은 MNE 예제 데이터(약 1.6GB)를 내려받아요.
import os


# %% [markdown]
# # 20261230 박재순 AI파이썬 14회차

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
# !pip install chromadb

# %%
# !pip install "tokenizers<0.23"

# %%
import chromadb
print(chromadb.__version__)
# Vector DB: 임베딩(벡터)을 저장하고 가까운 것을 찾는 DB
# ANN (Approximate Nearest Neighbors): 근사 최근접 이웃 탐색
# HNSW (Hierarchical Navigable Small World): 층이 있는 이웃 그래프로 찾는 ANN 방법

# %%
import chromadb

client = chromadb.PersistentClient(path="chroma_db")      # 폴더에 저장
collection = client.get_or_create_collection(             # 있으면 가져오고 없으면 만들기
    name="my_collection",
    metadata={"hnsw:space": "cosine"}                     # 코사인 거리
)
collection.upsert(                                        # 있으면 덮어쓰고 없으면 추가
    ids=["1", "2", "3"],
    embeddings=[
        [0.1, 0.2, 0.3],
        [0.2, 0.1, 0.4],
        [0.5, 0.7, 0.2],
    ],
    metadatas=[{"name": "A"}, {"name": "B"}, {"name": "C"}]
)
results = collection.query(query_embeddings=[[0.1, 0.2, 0.3]], n_results=2)
print(results["ids"], results["metadatas"], results["distances"])

# %%
import chromadb
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(
    name = "my_collection",
    metadata={"hnsw:space":"cosine"}
)
collection.add(
    ids = ["1", "2", "3"],
    embeddings =[
        [0.1,0.2,0.3],
        [0.2,0.1,0.4],
        [0.5,0.7,0.2],
    ],
    metadatas=[{"name": "A"}, {"name":"B"},{"name":"C"}]
)
results = collection.query(
    query_embeddings=[[0.1,0.2,0.3]],
    n_results=2
)
print(results)

# %%
import numpy as np

# SVD (singular value decomposition): 특잇값 분해
X = np.array([[1, 2], [3, 4], [5, 6]])

U, S, Vt = np.linalg.svd(X)
print("특잇값:", S)                              # [9.5255 0.5143]

eigvals, eigvecs = np.linalg.eigh(X.T @ X)       # 대칭 행렬이라 eigh
print("고유값:", eigvals)                        # [0.2645 90.7355]
print("고유값의 제곱근:", np.sqrt(eigvals[::-1]))  # [9.5255 0.5143] ← 특잇값과 같음

# %%
import numpy as np

A = np.array([[4, 2], [3, 5]])
vals, vecs = np.linalg.eig(A)
print(vals)                       # 2와 7 (0.j가 붙어도 같은 값)

# 2. 손계산을 그대로 옮기기 (2×2 전용)
# λ² − (대각선의 합)λ + (행렬식) = 0을 근의 공식으로 풀어요.
def eig_2x2(A):
    tr = A[0, 0] + A[1, 1]                               # 대각선의 합: 9
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]          # 행렬식: 14
    root = np.sqrt(tr ** 2 - 4 * det)                    # √(81 − 56) = 5
    return (tr + root) / 2, (tr - root) / 2

print(eig_2x2(A))                 # 7.0, 2.0

# 3. 거듭제곱법 (큰 행렬에도 되는 원리)
# 아무 벡터에나 A를 계속 곱하면 가장 많이 늘어나는 방향으로 점점 돌아가요. 그 방향이 가장 큰 고유값의 고유벡터예요.
def power_iteration(A, n_iter=20):
    x = np.ones(A.shape[0])               # 시작 벡터 (1, 1)
    for i in range(n_iter):
        x = A @ x                         # A를 곱하고
        x = x / np.linalg.norm(x)         # 길이를 1로 맞추기
        if i < 5:
            print(i + 1, x.round(4), round(x @ A @ x, 4))
    return x @ A @ x, x                   # 고유값, 고유벡터

lam, vec = power_iteration(A)
print(lam, vec)                           # 7.0 [0.5547 0.8321]

# %%
import numpy as np

eigvals, eigvecs = np.linalg.eigh(X.T @ X)       # 대칭이라 eigh
idx = np.argsort(eigvals)[::-1]                  # 큰 고유값부터의 위치
eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]                        # 고유벡터는 열이라 열을 정렬

U, S, Vt = np.linalg.svd(X)
V = Vt.T.copy()
for i in range(V.shape[1]):
  if np.dot(eigvecs[:, i], V[:, i]) < 0:         # ★ 내적을 구한 뒤 0과 비교
    V[:, i] *= -1                                # 반대 방향이면 뒤집기
print("eigvecs\n", eigvecs)
print("V\n", V)
print("같은가?", np.allclose(eigvecs, V))        # True

# %%
A = np.array([[1,2,3],[4,5,6]])
print(A)
M, N = A.shape

# %%
from scipy import linalg
U, s, Vh = linalg.svd(A) # 켤레전치(Hermitian)
U, s, Vh

# %%
Sig = linalg.diagsvd(s,M,N)
Sig

# %%
U.dot(Sig.dot(Vh)) # 원래의 행렬로 복원

# %%
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import numpy as np
np.random.seed(42)
X_dense = np.random.rand(100,100)
X_dense[:, 2 * np.arange(50)] = 0
print(X_dense)
X = csr_matrix(X_dense)
svd = TruncatedSVD(n_components=5, n_iter=7, random_state=42)
svd.fit(X)
print("분산설명", svd.explained_variance_ratio_)
print(svd.explained_variance_ratio_.sum())
print(svd.singular_values_)

# %%
# 잠재요인 분석
from scipy.linalg import svd
A = np.array([
    [5,3,0,1,4],
    [0,2,4,0,5],
    [3,0,2,5,0],
    [4,5,0,2,0]
])
U , S, VT = svd(A)
Sigma = np.diag(S)
k = 2
A_approx = U[:, :k] @ Sigma[:k, :k] @ VT[:k, :]
print("복원된 사용자-아이템 행렬 : \n", np.round(A_approx,2)) # SVD는 0을 "아직 안 봤다"가 아니라 "0점을 줬다"로 읽음

# %% [markdown]
# (그림 생략)

# %%
import numpy as np
from scipy.linalg import svd

words = ["AI", "ML", "데이터"]
documents = ["문서1", "문서2", "문서3"]
A = np.array([[3, 0, 2],        # AI
              [2, 3, 0],        # ML
              [0, 3, 5]])       # 데이터

print(" === 1. 원본 단어-문서 행렬 (A) === ")
print(A)

# %%
U, s, VT = np.linalg.svd(A)
Sigma = np.diag(s)
print("특이값 (s):", s.round(4))
print("행렬 U (단어-토픽):\n", U.round(4))
print("행렬 VT (토픽-문서):\n", VT.round(4))
# U: 단어 × 토픽 (열이 토픽)
# VT: 토픽 × 문서 (행이 토픽)
# "AI가 문서1에 3번"
# (−0.37)×6.473×(−0.28) + 0.55×3.338×0.89 + 0.75×2.638×0.35
# =        0.67         +      1.63       +      0.69        ≈ 3

# %%
import pandas as pd

print("=== 1. 원본 단어-문서 행렬 (A) ===")
print(pd.DataFrame(A, index=words, columns=documents))

print("\n=== 2. SVD 분해 ===")
U, S, VT = svd(A)
print("특잇값:", S.round(3))                                  # [6.473 3.338 2.638]
print("비율:", (S**2 / (S**2).sum()).round(3))                # [0.698 0.186 0.116]

print("\n=== 3. 주제 2개로 축소 ===")
k = 2
topics = ["주제1", "주제2"]
word_topic = pd.DataFrame(U[:, :k] * S[:k], index=words, columns=topics)
doc_topic = pd.DataFrame(VT[:k].T * S[:k], index=documents, columns=topics)
print(word_topic.round(2))
print(doc_topic.round(2))

print("\n=== 4. 복원한 행렬 ===")
A_approx = U[:, :k] @ np.diag(S[:k]) @ VT[:k]
print(pd.DataFrame(A_approx, index=words, columns=documents).round(2))

# %%
import seaborn as sns
import matplotlib.pyplot as plt
sns.set()
iris = sns.load_dataset("iris")
print(iris.head())
print(iris.shape)
sns.pairplot(iris, hue='species', height=1.5)
X_iris = iris.iloc[:, :4]
from sklearn.decomposition import PCA
model = PCA(n_components = 2)
model.fit(X_iris)
X_2D = model.transform(X_iris)
print(X_2D.shape)
iris['PCA1'] = X_2D[:, 0]
iris['PCA2'] = X_2D[:, 1]
sns.lmplot(x="PCA1", y= "PCA2", hue='species', data=iris, fit_reg=True)
plt.show()

# %%
import pandas as pd
print(model.explained_variance_ratio_.round(3))              # [0.925 0.053]
print(pd.DataFrame(model.components_, index=["PCA1", "PCA2"],
                   columns=X_iris.columns).round(3))

# %%
print(model.singular_values_)            # [25.1   6.013]  특잇값 s
print(model.explained_variance_)         # [4.228 0.243]   s² ÷ (n − 1) = 축마다의 분산(고유값)
print(model.explained_variance_ratio_)   # [0.925 0.053]   s² ÷ (모든 s²의 합) = 비율

# %%
np.random.seed(42)
m = 60
w1, w2 = 0.1, 0.3
noise = 0.1
angles = np.random.rand(m) * 3 * np.pi / 2 - 0.5
X = np.empty((m,3))
X[:, 0] = np.cos(angles) + np.sin(angles)/2 + noise * np.random.randn(m) /2
X[:, 1] = np.sin(angles) * 0.7 + noise * np.random.randn(m) / 2
X[:, 2] = X[:, 0] * w1 + X[:, 1] * w2 + noise * np.random.randn(m)
print("X.shape:", X.shape)

# %%
X[:5, :]

# %%
# 공분산: 각 변수에서 평균을 빼고, 같은 행끼리 곱해서 모두 더한 뒤, n-1로 나눈 값
# 공분산 행렬: 모든 변수 쌍의 공분산을 모은 표 (대각선은 자기 자신과의 공분산 = 분산)
print(X.mean(axis=0)) # 행방향 즉 열평균
X - X.mean(axis=0)

# %%
X_centered = X - X.mean(axis=0)               # 1. 평균 빼기, (60, 3) − (3,)
print(X_centered.mean(axis=0).round(10))      # [0 0 0]  중심이 원점으로 이동

n = X.shape[0]
cov = X_centered.T @ X_centered / (n - 1)     # 2. 곱하고 n − 1로 나누기
print(cov.round(3))
print(np.allclose(cov, np.cov(X, rowvar=False)))      # True

# %%
eigvals, eigvecs = np.linalg.eigh(cov)
print(np.sqrt(np.sum(eigvecs[:, 1] ** 2)))        # 1.0
print(np.linalg.norm(eigvecs, axis=0))            # [1. 1. 1.] 세 개를 한 번에

# %%
print(np.sqrt(cov[1, 1]))                         # 0.405
print(X[:, 1].std(ddof=1))                        # 같은 값

# %%
print(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))     # 약 0.46

# %%
U, D, V_t = np.linalg.svd(X_centered)
print(U.shape, D.shape, V_t.shape)

# %%
U, D, V_t = np.linalg.svd(X_centered, full_matrices=False)
print(U.shape, D.shape, V_t.shape)               # (60, 3) (3,) (3, 3)
print(np.allclose(U @ np.diag(D) @ V_t, X_centered))      # True

# %%
from sklearn.decomposition import PCA # PCA는 SVD 또는 공분산의 고유값 분해로 계산 (데이터 크기에 따라 자동 선택, 결과는 같음)

pca = PCA(n_components=3)
pca.fit(X)                                          # 평균은 PCA가 알아서 빼요
print("singular value :", pca.singular_values_)     # [7.051 2.816 0.752]
print(np.allclose(pca.singular_values_, D))         # True: 직접 구한 D와 같음

# %%
# SVD로 직접 구한 것과 결과가 같다
print("singular vector :\n", pca.components_.T.round(3))
print("V :\n", V_t.T.round(3))
print("같은가?", np.allclose(np.abs(pca.components_), np.abs(V_t)))     # True (부호 무시)

# %%
# Kernel PCA: RBF(방사형 기저 함수) 커널
# 비선형 PCA
import matplotlib.pyplot as plt
from sklearn.decomposition import KernelPCA

kpca = KernelPCA(n_components=2, kernel="rbf", gamma=0.5)
X_kpca = kpca.fit_transform(X)
plt.scatter(X_kpca[:, 0], X_kpca[:, 1], c=angles, cmap="coolwarm", edgecolors="k", alpha=0.7)
plt.title("Kernel PCA")
plt.show()

# %%
from sklearn.datasets import make_circles
Xc, yc = make_circles(300, factor=0.3, noise=0.05, random_state=0)
Z = KernelPCA(n_components=2, kernel="rbf", gamma=2).fit_transform(Xc)
plt.scatter(Z[:, 0], Z[:, 1], c=yc, cmap="coolwarm", edgecolors="k")
plt.show()

# %%
import tensorflow as tf
tf.__version__
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
(train_x, train_y), (test_x, test_y) = mnist.load_data()

# %%
# mnist 데이터에 대해서 PCA를 진행하고 95%를 설명할 수 있는 주성분만 선택 후
# 원본이미지로 복원한 다음 시각화 (노이즈가 제거된 이미지를 출력 )
from sklearn.decomposition import PCA

# 1. 전처리: 이미지 한 장을 한 행으로 펼치고 0~1로 맞추기
X = train_x.reshape(-1, 28 * 28) / 255.0

# 2. 95%를 설명하는 주성분만 선택
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X)
print("주성분 개수:", pca.n_components_)                              # 154
print("설명 비율:", pca.explained_variance_ratio_.sum().round(4))     # 0.9502

# 3. 원래 784차원으로 복원
X_restored = pca.inverse_transform(X_pca)
print(X.shape, X_pca.shape, X_restored.shape)     # (60000, 784) (60000, 154) (60000, 784)

# 4. 시각화: 위는 원본, 아래는 복원
n = 10
fig, axes = plt.subplots(2, n, figsize=(15, 3.5))
for i in range(n):
    axes[0, i].imshow(X[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    axes[0, i].set_title(f"Original: {train_y[i]}", fontsize=9)
    axes[1, i].imshow(X_restored[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    axes[1, i].set_title("Restored", fontsize=9)
    axes[0, i].axis("off")
    axes[1, i].axis("off")
plt.tight_layout()
plt.show()

# %%
import numpy as np

# 1. test 이미지에 노이즈 넣기
X_te = test_x.reshape(-1, 28 * 28) / 255.0
rng = np.random.default_rng(42)
X_noisy = X_te + rng.normal(0, 0.3, X_te.shape)

# 2. 깨끗한 train으로 학습한 pca로 줄였다가 복원 = 노이즈 제거
X_denoised = pca.inverse_transform(pca.transform(X_noisy))

# 3. 시각화
n = 8
rows = [("Original", X_te), ("Noisy", X_noisy), ("Denoised (PCA 95%)", X_denoised)]
fig, axes = plt.subplots(3, n, figsize=(13, 5.5))
for r, (title, data) in enumerate(rows):
    for i in range(n):
        axes[r, i].imshow(data[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[r, i].axis("off")
    axes[r, 0].set_title(title, loc="left")
plt.tight_layout()
plt.show()

# 4. 원본과의 차이 (작을수록 좋음)
print(((X_noisy - X_te) ** 2).mean().round(4))       # 0.09
print(((X_denoised - X_te) ** 2).mean().round(4))    # 0.021

# %%
def show_images(rows, n=10, size=(28, 28), labels=None):
    """rows: {"줄 제목": 이미지 배열}. 한 줄에 n장씩 그린다."""
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 1.4, len(rows) * 1.6),
                             squeeze=False)
    for r, (title, data) in enumerate(rows.items()):
        for i in range(n):
            ax = axes[r, i]
            ax.imshow(data[i].reshape(size), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if r == 0 and labels is not None:
                ax.set_title(labels[i])
        axes[r, 0].text(-3, size[0] / 2, title, ha="right", va="center")
    plt.tight_layout()
    plt.show()

# %%
# 원본과 복원 비교 (정답 숫자도 표시)
show_images({"Original": X, "Restored": X_restored}, labels=train_y)

# 노이즈 제거 비교
show_images({"Original": X_te, "Noisy": X_noisy, "Denoised": X_denoised}, n=8)

# %%
def restore(k):
    pca_k = PCA(n_components=k).fit(X)
    return pca_k.inverse_transform(pca_k.transform(X_te[:10]))

rows = {"Original": X_te}
for k in [10, 50, 154]:
    rows[f"k={k}"] = restore(k)
show_images(rows)

# %%
def make_canvas(left, right, labels, per_digit=5, scale=7, pad=7):
    """숫자 0~9를 한 줄씩, 왼쪽은 left, 오른쪽은 right로 채운 큰 이미지 한 장"""
    cell = 28 * scale + pad * 2                          # 196 + 14 = 210
    canvas = np.full((10 * cell, 2 * per_digit * cell), 0.25)      # 회색 바탕
    for digit in range(10):
        idx = np.where(labels == digit)[0][:per_digit]   # 같은 숫자 5장의 위치
        for j, i in enumerate(idx):
            for side, data in enumerate([left, right]):
                img = data[i].reshape(28, 28).clip(0, 1)
                img = img.repeat(scale, axis=0).repeat(scale, axis=1)   # 7배 확대
                y = digit * cell + pad
                x = (side * per_digit + j) * cell + pad
                canvas[y:y + 28 * scale, x:x + 28 * scale] = img
    mid = per_digit * cell
    canvas[:, mid - 3:mid + 3] = 1                       # 가운데 흰 선
    return canvas

canvas = make_canvas(X, X_restored, train_y)
print(canvas.shape)                                      # (2100, 2100)

plt.figure(figsize=(10, 10))
plt.imshow(canvas, cmap="gray", vmin=0, vmax=1)
plt.title("Original (left)  |  PCA 95% restored (right)")
plt.axis("off")
plt.show()

plt.imsave("mnist_compare.png", canvas, cmap="gray", vmin=0, vmax=1)     # 2100×2100 그대로 저장

# %%
# IncrementalPCA: 데이터를 조금씩 나눠 학습하는 PCA
from sklearn.decomposition import IncrementalPCA

X = train_x.reshape(-1, 28 * 28) / 255.0

n_batches = 100
inc_pca = IncrementalPCA(n_components=154)
for X_batch in np.array_split(X, n_batches):       # 600장씩 100번
    print(".", end="")
    inc_pca.partial_fit(X_batch)                   # 이어서 학습

X_inc_reduced = inc_pca.transform(X)
print("\n", X_inc_reduced.shape)                   # (60000, 154)

# %%
X_recovered_inc_pca = inc_pca.inverse_transform(X_inc_reduced)
X_recovered_inc_pca.shape

# %%
show_images({"Original": X,
             "PCA": X_restored,
             "Incremental": X_recovered_inc_pca}, labels=train_y)

# %%
print(((X - X_restored) ** 2).mean().round(5))               # 0.00335  PCA
print(((X - X_recovered_inc_pca) ** 2).mean().round(5))      # 0.00337  IncrementalPCA

# %%
plt.imshow(X_recovered_inc_pca[0].reshape(28, 28), cmap="gray")
plt.show()

# %%
from sklearn.decomposition import IncrementalPCA

filename = 'my_mnist.data'
m, n = X.shape

# 저장
X_mm = np.memmap(filename, dtype='float32', mode='write', shape=(m, n))
X_mm[:] = X
del X_mm

# 읽기
X_mm = np.memmap(filename, dtype='float32', mode='readonly', shape=(m, n))
print(np.allclose(X_mm[:100], X[:100]))              # True인지 꼭 확인

# 학습
n_batches = 100
batch_size = m // n_batches                          # 600
inc_pca = IncrementalPCA(n_components=154, batch_size=batch_size)
inc_pca.fit(X_mm)
print(inc_pca.explained_variance_ratio_.sum())       # 약 0.95

# %%
# 앞의 10장만 줄였다가 복원 (전체를 하면 메모리를 많이 써요)
X_small = X_mm[:10]
X_mm_restored = inc_pca.inverse_transform(inc_pca.transform(X_small))

show_images({"Original": X, "Restored": X_mm_restored}, labels=train_y)

# %%
import matplotlib.pyplot as plt
import seaborn as sns; sns.set()
import numpy as np

def make_hello(N=1000, rseed=42):
  fig, ax = plt.subplots(figsize=(4, 1))
  fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
  ax.axis('off')
  ax.text(0.5, 0.4, 'HELLO', va='center', ha='center', weight='bold', size=85)
  fig.savefig('hello.png')
  plt.close(fig)

  from matplotlib.image import imread
  data = imread('hello.png')[::-1, :, 0].T
  print("이미지차원", data.shape)

  print(data)
  rng = np.random.RandomState(rseed)
  X = rng.rand(4 * N, 2)
  print("만든 갯수",X.shape)
  print("곱한후의 사이즈",(X * data.shape).shape)
  i, j = (X * data.shape).astype(int).T

  mask = (data[i, j] < 1)
  X = X[mask]
  print("새로운X갯수", X.shape)
  print("원래이미지의 차수 ", data.shape)
  X[:, 0] *= (data.shape[0] / data.shape[1])
  X = X[:N]
  return X[np.argsort(X[:, 0])]

# %%
X = make_hello(1000)
colorize = dict(c=X[:, 0], cmap=plt.get_cmap('rainbow', 5))      # plt.cm.get_cmap → plt.get_cmap
plt.scatter(X[:, 0], X[:, 1], **colorize)
plt.axis('equal')
plt.show()

# %%
print(X.shape)
def rotate(X, angle):
  theta = np.deg2rad(angle)
  R = [[np.cos(theta), np.sin(theta)],
       [-np.sin(theta), np.cos(theta)]]
  print(type(R))
  return np.dot(X,R)
X2 = rotate(X, 20) + 5
plt.scatter(X2[:, 0], X2[:, 1], **colorize)
plt.axis('equal')
plt.show()

# %%
from sklearn.metrics import pairwise_distances
D = pairwise_distances(X)
D2 = pairwise_distances(X2)
print(D.shape)                   # (1000, 1000)
print(np.allclose(D, D2))        # True

# %%
print(D[:5,:5])
print(D2[:5,:5])

# %%
from sklearn.manifold import MDS

model = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
out = model.fit_transform(D)
plt.scatter(out[:, 0], out[:, 1], **colorize)
plt.axis('equal')
plt.show()

print(np.abs(pairwise_distances(out) - D).max())      # 약 0.03: 잘 복원됨

# %%
import sklearn
print(sklearn.__version__)

# %%
rng = np.random.RandomState(10)
C = rng.randn(3,3)
print(np.dot(C, C.T)) # 정방행렬, 대칭행렬, 고유값이 모두 0 이상
e, V = np.linalg.eigh(np.dot(C, C.T))
print("eigenvalue",e)
print("eigenvector",V)
print(np.dot(V[0], V[1]))
print(np.dot(V[:, 0], V[:, 1]))

# %%
def random_projection(X, dimension=3, rseed=42):
    rng = np.random.RandomState(rseed)
    C = rng.randn(dimension, dimension)
    e, V = np.linalg.eigh(np.dot(C, C.T))
    return np.dot(X, V[:X.shape[1]])               # V의 앞 두 행만 사용

X3 = random_projection(X, 3)
print(X3.shape)                                    # (1000, 3)
print(np.allclose(D, pairwise_distances(X3)))      # True: 거리는 그대로

# %%
from mpl_toolkits import mplot3d
ax = plt.axes(projection='3d')
ax.scatter3D(X3[:, 0], X3[:,1], X3[:, 2], **colorize)
ax.view_init(azim=30,elev=30)
plt.show()

# %%
ax = plt.axes(projection='3d')
ax.scatter3D(X3[:, 0], X3[:, 1], X3[:, 2], **colorize)
ax.set_box_aspect(np.ptp(X3, axis=0))      # 세 축의 눈금 간격을 같게
ax.view_init(azim=50, elev=-49)            # HELLO를 정면에서 보기
plt.show()

# %%
model = MDS(n_components=2, random_state=1)
out3 = model.fit_transform(X3)
plt.scatter(out3[:, 0], out3[:, 1], **colorize)
plt.axis('equal')
plt.show()

# %%
def make_hello_s_curve(X):
    t = (X[:, 0] - 2) * 0.75 * np.pi
    x = np.sin(t)
    y = X[:, 1]
    z = np.sign(t) * (np.cos(t) - 1)
    print("X값", np.ptp(x))
    print("Y값", np.ptp(y))
    print("Z값", np.ptp(z))
    return np.vstack((x, y, z)).T

XS = make_hello_s_curve(X)      # S자로 구부린 HELLO, (1000, 3)

# %%
ax = plt.axes(projection='3d')
ax.scatter3D(XS[:,0], XS[:,1], XS[:,2], **colorize)
plt.show()

# %%
ax = plt.axes(projection='3d')
ax.scatter3D(XS[:, 0], XS[:, 1], XS[:, 2], **colorize)
ax.set_box_aspect(np.ptp(XS, axis=0))      # 세 축의 눈금 간격을 같게
ax.view_init(azim=-80, elev=15)            # 옆에서 보기
plt.show()

# %%
from sklearn.manifold import LocallyLinearEmbedding
model = LocallyLinearEmbedding(n_neighbors=100, n_components=2,
                               method='modified', eigen_solver='dense')
out = model.fit_transform(XS)
plt.scatter(out[:, 0], out[:, 1], **colorize)
plt.show()

# %%
# MDS는 비선형에 약하다
model = MDS(n_components=2, random_state=2)
outS = model.fit_transform(XS)
plt.scatter(outS[:, 0], outS[:, 1], **colorize)
plt.axis('equal')
plt.show()

# %%
# LocallyLinearEmbedding 국소 선형 임베딩
# knn graph를 이용해서 비선형 인접관계를 유지하면서 차원축소
from sklearn.manifold import LocallyLinearEmbedding

model = LocallyLinearEmbedding(n_neighbors=100, n_components=2,
                             method='modified', eigen_solver='dense')
outL = model.fit_transform(XS)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].scatter(outS[:, 0], outS[:, 1], **colorize); ax[0].set_title("MDS")
ax[1].scatter(outL[:, 0], outL[:, 1], **colorize); ax[1].set_title("LLE")
plt.show()

# %%
from sklearn.manifold import Isomap
# 이웃을 따라간 거리(측지 거리)로 전체 관계를 지키면서 차원축소

iso_model = Isomap(n_components=2, n_neighbors=15)
X_iso = iso_model.fit_transform(X3)

plt.figure(figsize=(7, 6))
plt.scatter(X_iso[:, 0], X_iso[:, 1], **colorize)
plt.title("Isomap Dimension Reduction", fontsize=14)
plt.axis('equal')
plt.show()

# %%
# UMAP: KNN 그래프 기반. 고차원 그래프와 저차원 그래프의 차이(교차 엔트로피)를 SGD로 줄임
# MDS, t-SNE: 새 데이터에 transform 불가 → 시각화용 (1.6.1 기준)
# LLE, Isomap: transform은 되지만 주로 시각화용
# UMAP: 비선형이면서 transform이 되어 모델의 전처리로도 사용
import umap

umap_model = umap.UMAP(
    n_components=2,
    n_neighbors=15,              # 이웃의 수 (기본값 15)
    min_dist=0.1,                # 점을 얼마나 촘촘히 모을지 (기본값 0.1)
    random_state=42
)
X_umap = umap_model.fit_transform(X3)

plt.figure(figsize=(7, 6))
plt.scatter(X_umap[:, 0], X_umap[:, 1], **colorize)
plt.title("UMAP Dimension Reduction", fontsize=14)
plt.axis('equal')
plt.show()

# %%
X_small = train_x[:5000].reshape(-1, 784) / 255.0
y_small = train_y[:5000]

X_pca50 = PCA(n_components=50, random_state=42).fit_transform(X_small)     # 먼저 50개로
X_u = umap.UMAP(random_state=42).fit_transform(X_pca50)                    # 그다음 2개로

plt.figure(figsize=(8, 6))
plt.scatter(X_u[:, 0], X_u[:, 1], c=y_small, cmap="tab10", s=5)
plt.colorbar()
plt.title("MNIST: UMAP")
plt.show()

# %%
# LDA (Linear Discriminant Analysis): 선형 판별 분석
# 지도학습 분류 모델이면서 차원축소도 지원. 같은 그룹은 모으고 다른 그룹은 멀리 떼는 축을 찾음
# 축의 개수는 최대 (클래스 수 - 1)
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

wine = load_wine()
X_tr, X_te, y_tr, y_te = train_test_split(
    wine.data, wine.target, test_size=0.3, stratify=wine.target, random_state=42)
sc = StandardScaler()
X_tr, X_te = sc.fit_transform(X_tr), sc.transform(X_te)

lda = LinearDiscriminantAnalysis(n_components=2)
Z_tr = lda.fit_transform(X_tr, y_tr)       # ★ y도 넣어요
Z_te = lda.transform(X_te)                 # 차원축소
print(Z_tr.shape)                          # (124, 2)
print(lda.score(X_te, y_te))               # 분류 정확도 0.981 (54개 중 53개)

# %%
# FastICA (독립성분 분석)
from scipy import signal
from sklearn.decomposition import FastICA, PCA
np.random.seed(42)
n_samples = 2000
time = np.linspace(0, 8, n_samples)
s1 = np.sin(2 * time)                # 정현파 (사인파)
s2 = np.sign(np.sin(3 * time))       # 구형파 (사각파, 방형파)
s3 = signal.sawtooth(2*np.pi * time) # 톱니파 (거치파)
S = np.c_[s1, s2,s3]
S += 0.2 * np.random.normal(size=S.shape)
S /= S.std(axis=0)
A = np.array([[1,1,1],[0.5,2,1.0],[1.5,1.0,2.0]])
X = np.dot(S, A.T)

# s1, s2, s3	사인파, 네모파, 톱니파 (찾아야 할 정답)
# np.c_[...]	세 신호를 열로 붙임
# S += 0.2 * ...	잡음 더하기
# S /= S.std(axis=0)	신호마다 크기를 맞춤
# A	섞는 비율. 행이 마이크, 열이 신호
# np.dot(S, A.T)	섞기. 모델에는 X만 줘요

# %%
ica = FastICA(n_components=3, whiten="unit-variance", random_state=42)
S_ = ica.fit_transform(X)               # 되찾은 신호
A_ = ica.mixing_                        # 추정한 섞는 비율
print(np.allclose(X, np.dot(S_, A_.T) + ica.mean_))      # True: 다시 섞으면 X

pca = PCA(n_components=3)
H = pca.fit_transform(X)                # 비교용

import matplotlib.pyplot as plt
fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
names = ["Mixed signals (X)", "True sources (S)", "ICA", "PCA"]
for ax, name, data in zip(axes, names, [X, S, S_, H]):
    ax.set_title(name, loc="left")
    for sig, color in zip(data.T, ["red", "steelblue", "orange"]):
        ax.plot(time, sig, color=color, lw=0.8)
plt.tight_layout()
plt.show()

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import FastICA, PCA

rng = np.random.default_rng(0)
t = np.linspace(0, 8, 2000)
s1 = np.sin(2 * t)                      # 사인파
s2 = np.sign(np.sin(3 * t))             # 네모파
S = np.c_[s1, s2] + 0.1 * rng.normal(size=(2000, 2))
S = S / S.std(axis=0)

A = np.array([[1, 1], [0.5, 2]])        # 섞는 비율
X_mix = S @ A.T                         # 마이크 2개에 녹음된 소리

S_ica = FastICA(n_components=2, whiten="unit-variance", random_state=42).fit_transform(X_mix)
S_pca = PCA(n_components=2).fit_transform(X_mix)

fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
for ax, (title, data) in zip(axes, [("Original", S), ("Mixed", X_mix), ("PCA", S_pca), ("ICA", S_ica)]):
    ax.plot(t, data)
    ax.set_title(title, loc="left")
plt.tight_layout()
plt.show()

# %%
# !pip install "mne[hdf5]"

# %%
import mne
print(mne.__version__)

# %%
# 팀과제
# fastICA를 이용해서 채널 시각화를 진행
# PSD 파워스펙트럼밀도를 계산
# SNR (신호대 잡음비)
# 뇌파의 상태를 분석
# SSVEP (Steady State Visual Evoked Potential) : 정상상태 시각 유발 전위
# 시각움직임에 따른 뇌파신호 변동
from pathlib import Path
import mne
from sklearn.decomposition import FastICA
eeg_data = Path(mne.datasets.sample.data_path())
raw_file = eeg_data / 'MEG' / 'sample' / 'sample_audvis_raw.fif'
raw = mne.io.read_raw_fif(raw_file, preload=True, verbose = False)
picks = mne.pick_types(raw.info, meg=False, eeg=True, exclude = 'bads')[:20]
eeg_data_matrix = raw.get_data(picks=picks)
