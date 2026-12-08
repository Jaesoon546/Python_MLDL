# 2026-12-08 Python 머신러닝·딥러닝 1일차 — NumPy ndarray 기초
# 수업은 Google Colab 노트북으로 진행했고, 셀 단위로 옮겨 적었어요.
# "# %%" 줄이 셀 하나예요 (VS Code·PyCharm에서 셀 단위 실행 가능).
# Colab 전용 매직(%%time)은 .py에서 실행되지 않아서 주석으로 남기고 time 모듈로 바꿨어요.

# ndarray = 단일 데이터 타입(dtype) + 연속 메모리 → 벡터 연산 고속 처리
# 속성: ndim, dtype, shape, strides(order)
# 하위 모듈: linalg(선형대수), random(난수), fft, polynomial, testing, ma(마스킹)
# ufunc(universal function): 산술·수학·비교/논리·비트 연산을 원소별로 적용

# %% 1. axis 방향 평균
import numpy as np
arr = np.array([[1,2,3],[4,5,6]])
print(arr.shape)
print(arr.mean(axis = 0))      # axis=0 → 행 방향으로 접어서 열마다 평균 [2.5 3.5 4.5]

print(np.mean(arr, axis = 0))  # 함수 방식 (결과 동일)
print(np.mean([[1,2,3],[4,5,6]],axis=0))  # 리스트를 넣어도 내부에서 ndarray로 변환

# %% 2. 난수 생성기 (Generator)
rng1 = np.random.default_rng(42)  # 시드 고정 → 재현 가능
print(rng1.random(3))
rng_unseeded = np.random.default_rng()  # 시드 없음 → 실행마다 다름
rng_unseeded.random(3)                  # 노트북 셀의 마지막 줄이 아니라 출력되지 않음

age = rng1.normal(loc=58.0, scale =11.0, size=200)   # 정규분포: 평균 58, 표준편차 11
print(age)
perfusion = rng1.uniform(low=0.1, high=1.5, size=200) # 균등분포: 0.1 ~ 1.5
print(perfusion)

# %% 3. 생성기 객체 출력
rng_unseeded = np.random.default_rng()
rng_unseeded.random(3)
print(rng_unseeded)          # Generator(PCG64) — 난수 값이 아니라 생성기 객체 정보

# %% 4. 반복문으로 합 구하기 (느림)
# %%time  ← Colab cell magic: 셀 실행 시간 측정
# cell magic
# arange ( list(range(인덱스범위)) : for in 문 있어서 ) : 초기값, 한계값, 증강값
# arange -> ndarray를 리턴
# 파이썬하고 numpy는 데이터 타입이 다름
import time
t0 = time.perf_counter()

a = np.arange(10000000)
result = 0
for v in a:
  result += v
print("반복문을 이용한 결과 : ", result)
print(f"걸린 시간: {time.perf_counter() - t0:.3f}초")

# %% 5. 벡터화 연산으로 합 구하기 (빠름)
# %%time
# 벡터화 연산을 지원 : 병렬처리
# 산술함수 , 수학함수, 논리연산자, 관계연산자
# universal function으로 구성
t0 = time.perf_counter()
def numpy_sum_fn():
  return np.sum(a)
print(numpy_sum_fn())
print(f"걸린 시간: {time.perf_counter() - t0:.4f}초")

# %% 6. 함수 중심 vs 데이터(메서드) 중심
# 함수중심, 데이터 중심의 차이
a = np.array([3,1,2])
b = np.sort(a)       # 새 배열 반환, 원본 유지
print(b)

ret = a.sort()       # 원본을 직접 정렬(in-place), None 반환
print(ret)

# %% 7. 함수와 메서드의 매개변수 이름 차이
# 매개변수 이름이 다름
a = np.array([0,5,10])
print(a.clip(min=2, max=8))
print(np.clip(a, a_min=2, a_max=8))   # NumPy 2.1부터는 np.clip(a, min=2, max=8)도 가능

# %% 8. 단위행렬
print(np.eye(5))
print(np.identity(5))

# %% 9. 값을 채워서 만들기
a = np.zeros((2,3))
print(a)
a = np.ones((2,2))
print(a)
a = np.empty((2,2))    # 초기화하지 않음 → 메모리에 남아 있던 값
print(a)
a = np.full((2,3), 7)
print(a)

# %% 10. 구간·난수·대각 행렬
a = np.linspace(0,1,5)       # 개수 기준, 끝값 포함
print(a)
a = np.logspace(0,3,4)       # 10^0 ~ 10^3 로그 간격
print(a)
a = np.random.rand(2,2)      # 균등분포 [0, 1)
print(a)
a = np.random.randn(2,2)     # 표준정규분포
print(a)
a = np.diag([1,2,3])         # 1차원 → 대각행렬
print(a)

# %% 11. ndarray 생성자와 order='F'
first = np.ndarray(shape=(2,2), dtype=float, order='F')  # 초기화 안 됨, 열 우선 저장
first.fill(10)
print(first)

# %% 12. reshape와 ones_like
array = np.arange(10).reshape(5,2)
print("원배열 : \n", array)
b = np.ones_like(array, float)
print("\n동일 사이즈행렬 : \n", b)

# %% 13. 차원 확대·축소
# 면 행 열
e = np.arange(24).reshape(2,3,4)
print(e)
print(e.flatten()) # 1차원 벡터 (행과 열이 없음)
e = np.arange(24).reshape(1,1,1,2,3,4) # 크기가 1인 축을 추가하면 차원 수만 늘고 원소 수(24)는 그대로
print("차원확대")  # 6차원
print(e)
print("차원축소")
e = e.reshape(-1,4)# 나머지 다 (6,4)
print(e)
print(e[1,2])      # 2번째 행, 3번째 열 → 6

# %% 14. 배열 속성
a = np.arange(10)
print(type(a))
print(a.dtype)
print(a.shape)
print(a.ndim)
print("아이템사이즈", a.dtype.itemsize)
print("타입의 이름", a.dtype.type)
print(a.size)
print(a.astype(np.float32))   # 새 배열 반환, a는 그대로 int64
print(a.dtype.itemsize*a.size)  # = a.nbytes (80)

# %% 15. 문제: 2차원 11 ~ 35 데이터 만들기
# 처음 작성: np.arange(25, 10).reshape(5.5)
#  → arange(25, 10)은 빈 배열, reshape(5.5)는 TypeError
a = np.arange(11, 36).reshape(5, 5)
print(a)

# %% 16. 중첩 반복문으로 2차원 리스트 만들기
arr = []

for i in range(6):
  ad = []
  for j in range(6):
    ad.append(i * 10 + j)
  arr.append(ad)
print(arr)

# %% 17. 전치행렬
# arr은 리스트라 .transpose()가 없음 → ndarray로 변환 후 사용
arr = np.array(arr)
print(arr.transpose())
print(arr.T) # 전치행렬

# %% 18. 2차원 인덱싱·슬라이싱
arr2d = np.array([[1,2,3],[4,5,6],[7,8,9]])
print(arr2d.dtype)
print(arr2d)
print(arr2d[:2])
print(arr2d[0])
print(arr2d[0][2])
print(arr2d[0,2])

print(arr2d[:2,1:])
print(arr2d[1,:2])
print(arr2d[2,:1])

arr2d[:2,:1] = 0
print(arr2d)
print(arr2d.ndim)
print(arr2d.strides)

# %% 19. 리스트 연산자 오버로딩
li = [1.0,2.0,3.0]
li2 = li + li      # 이어 붙이기
print(li2)
print(li2*2)       # 반복

# %% 20. ndarray 연산 (원소별 + 스칼라 브로드캐스팅)
# ndarray 다차원 배열 일 때
# 선형대수로 작업
a = np.array([1.0, 2.0, 3.0])
b = 2.0
print(a + a)    # [2. 4. 6.]   원소끼리 더하기
print(a * 2)    # [2. 4. 6.]   원소마다 2를 곱하기
print(a * b)

# %% 21. 원소별 연산과 행렬곱
a = np.array([[1,2],   # 2x2
             [3,4]])
b = np.array([[4,3,4], # 2x3
             [2,1,5]])

print(a+a)       # 차수가 동일하거나 브로드캐스팅이 가능해야 함
print(a*a)

print(a @ b)     # (2x2) @ (2x3) → (2x3)

# %% 22. 브로드캐스팅
a = np.array([[0.0, 0.0, 0.0],
 [10.0, 10.0, 10.0],
  [20.0, 20.0, 20.0],
   [30.0, 30.0, 30.0]])     # 4x3

b = np.array([1.0,2.0,3.0]) # shape (3,) → (1,3)으로 보고 각 행에 더함

print(a+b)
