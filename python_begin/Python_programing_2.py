# 2026-12-09 Python 머신러닝·딥러닝 2일차 — NumPy 인덱싱·수학·선형대수 + Matplotlib 시각화
# 수업은 Google Colab 노트북으로 진행했고, 셀 단위로 옮겨 적었어요.
# "# %%" 줄이 셀 하나예요 (VS Code·PyCharm에서 셀 단위 실행 가능).
# 수업 중 에러가 났던 셀은 고친 코드로 넣고, 원래 코드와 원인을 주석으로 남겼어요.
# Colab 전용 명령(!apt-get)은 주석으로 남겼어요. 나머지는 .py로 그대로 실행돼요.

# Matplotlib 시각화(EDA): 도화지(Figure)와 축(Axes)
# - 정보 표현: 비교 Bar / 추세 Line / 관계 Scatter / 분포 Hist, Boxplot
# - 도식화 방법: 상태기반(plt.plot ...) / 무상태기반(fig, ax = plt.subplots(); ax.plot ...)
# - 구성요소: figure(캔버스), axes(그림 영역), axis(축), spines(경계선), 그래픽 객체와 속성
# - 3계층: Backend Layer / Artist Layer / Scripting Layer(pyplot)
# - 이미지: vector(svg, pdf) / raster(png, jpg: DPI)

import numpy as np
import matplotlib.pyplot as plt

# %% 1. 3차원 배열 인덱싱 (면, 행, 열)
arr3d = np.arange(1,13).reshape(2,2,3)
print(arr3d)
print("첫면은 ", arr3d[0])
print("첫면 첫행은 ",arr3d[0][0])
print("첫면 첫행 첫요소는 ",arr3d[0][0][0])   # arr3d[0, 0, 0]과 같음 (쉼표 방식이 표준)
print(arr3d.ndim)   # 차원
print(arr3d.shape)  # 차수 (축마다 길이)
print(arr3d.dtype)  # 데이터 타입
print(arr3d[:, 0, :])  # 모든 면의 첫 행 → 쉼표 방식에서만 가능

# %% 2. 복사(copy)와 이름표(대입)
# 파이썬은 포인터 변수만 취급 → = 는 복사가 아니라 같은 객체에 이름표 추가
old_values = arr3d.copy()
arr3d[0] = 42
print("값 변경후")
print(arr3d)
print("이전 값으로 복구")
arr3d = old_values.copy()   # old_values 를 그대로 대입하면 둘이 같은 객체가 됨 → 백업 유지하려면 copy
print(arr3d)

# %% 3. 팬시 인덱싱
arr = np.arange(32).reshape((8,4))
print(arr)
print(arr[0,3])
print(arr[0:2, 0:2])
print("조합인덱스")                        # (1,0) (5,3) (7,1) (2,2) 짝지은 좌표 → 1차원
print(arr[[1,5,7,2],[0,3,1,2]])
print("파이프")                            # 두 번째 [[0,3,1]]은 열이 아니라 '행'을 다시 고름
print(arr[[1,5,7,2]][[0,3,1]])
print("팬시")                              # 행 × 열 교차 영역 → 2차원
print(arr[[1,2,5,7]][:,[0,2,3]])
print(arr[np.ix_([1,2,5,7],[0,2,3])])      # 같은 결과를 한 번에

# %% 4. 문제: 그림의 빨강·파랑·주황 칸 고르기
arr = np.arange(6)[:, None] * 10 + np.arange(6)

print(arr[[0,2,5],[2,2,2]])         # 빨간색 → [ 2 22 52]
print(arr[[3,4,5]][:,[0,2,5]])      # 파란색 → 3~5행 × 0,2,5열
print(arr[[0,1,2,3,4],[1,2,3,4,5]]) # 주황색 → [ 1 12 23 34 45]
print(arr[[0,2,5], 2], np.diagonal(arr, 1))  # 더 짧게

# %% 5. 문자열 처리: np.char(예전) vs np.strings(NumPy 2.0+)
# ndarray는 열이름이나 행이름이 없음 - 계산속도를 빠르게 하기위해
arr = np.array(["   Hello  ", "  NumPy   "])
clean_old = np.char.lower(np.char.strip(arr))       # 예전방식 (레거시)
clean_new = np.strings.lower(np.strings.strip(arr)) # 권장 방식

print(clean_old)
print(clean_new)

# %% 6. 불리언 인덱싱 (열이름을 대체하는 boolean indexing)
names = np.array(['Seoul', 'Daejun', 'chungju', 'Seoul',
                  'chungju', 'Daejun','Daejun'])
data = np.random.randn(7,4)
print(data)
print(names=='Seoul')
print(data[names=='Seoul'])
print(data[names=='Seoul',2:])
print(data[names=='Seoul',3])
print(names!='Seoul')
print(~(names=='Seoul'))
mask = (names=='Seoul') | (names=='chungju')   # 배열에는 and/or 대신 & | ~, 조건마다 괄호
print(mask)
print(data[mask])
print(np.isin(names, ['Seoul', 'chungju']))    # 같은 마스크

# %% 7. 문제 2: 첫 번째 열이 0.5보다 큰 행을 선택
print(data[data[:,0] > 0.5])

# %% 8. zip + 리스트 컴프리헨션 (파이썬 3항 연산자)
xarr = np.array([1.1,1.2,1.3,1.4,1.5])
yarr = np.array([2.1,2.2,2.3,2.4,2.5])
cond = np.array([True, False, True, True, False])

print(zip(xarr, yarr, cond))          # 이터레이터 객체 → 값이 안 보임
print(list(zip(xarr, yarr, cond)))
result = [(x if c else y) for x, y, c in
          zip(xarr, yarr, cond)]
print(result)

# %% 9. ndarray의 3항 연산자: np.where
result = np.where(cond, xarr, yarr)
print(result)

# %% 10. 문제: 0보다 크면 2 아니면 -2
arr = np.random.randn(4,4)
print(arr)
print(np.where(arr > 0, 2, -2))

# %% 11. meshgrid: 격자 좌표
x, y = np.meshgrid(
    np.arange(3),
    np.arange(4)
)
print(x, y, sep="\n")   # shape (4, 3): 행 = y 길이, 열 = x 길이

# %% 12. 문제: 둘 다 참 0, cond1만 1, cond2만 2, 그 외 3
cond1 = np.array([1,0,1,1,0,0,1], dtype=bool)
cond2 = np.array([0,1,1,1,0,1,1], dtype=bool)
result = np.where(cond1 & cond2, 0, np.where(cond1, 1, np.where(cond2,2,3)))
print("3항연산자", result)
print(np.select([cond1 & cond2, cond1, cond2], [0, 1, 2], default=3))   # 같은 결과

# %% 13. ravel / reshape(view) vs flatten(copy)
a1 = np.array([[5,6],
               [7,8]])
ra = a1.ravel()
re = a1.reshape(-1)
fl = a1.flatten()
print(ra, re, fl)
a1[0, 0] = 100
print(ra, re, fl)   # ra, re 는 원본과 메모리 공유 → 같이 바뀜, fl 은 그대로

# %% 14. 올림·내림·버림, 계승, 최대공약수
import math
print(np.ceil(1.001))
print(np.floor(1.001))
print(math.factorial(5))   # NumPy에는 factorial 없음
print(np.gcd(10,125))
print(np.trunc(1.001))
print(np.trunc(1.999))
print(max(1,2,3,4))
print(np.max([1,2,3,4]))

# %% 15. 라디안 (반지름이 1일 때 호의 길이, 컴퓨터는 각도 대신 radian)
print(np.pi/2)
theta = np.linspace(0,np.pi, 3)
print("theta     = ", theta)

# %% 16. 삼각함수
print("sin(theta) = ", np.sin(theta)) # 높이/빗변
print("cos(theta) = ", np.cos(theta)) # 밑변/빗변
print("tan(theta) = ", np.round(np.tan(theta),3))  # 높이/밑변, π/2에서 아주 큰 값(부동소수점 오차)

# %% 17. 역삼각함수: 길이의 비 → 각도
x = [-1, 0 , 1]
print("arcsin(x) = ", np.round(np.arcsin(x), 2))
print("arccos(x) = ", np.round(np.arccos(x), 2))
print("arctan(x) = ", np.round(np.arctan(x), 2))

# %% 18. 문제: 직각삼각형의 변 구하기
# 빗변이 5이고 사이각이 60도 → 밑변 = 빗변 × cos
# (처음 작성: theta = np.linspace(np.pi,1) → 개수를 빠뜨려 π~1을 50개로 나눈 배열이 됨)
hyp = 5
theta = np.radians(60)
print("밑변 =", np.round(hyp * np.cos(theta), 2))   # 2.5

# 밑변이 5이고 사이각이 60도 → 빗변 = 밑변 / cos  (곱하면 2.5로 틀림)
base = 5
theta = np.radians(60)
hyp = base / np.cos(theta)      # 빗변 = 5 / 0.5 = 10
print("빗변 =", np.round(hyp, 2))

# 대각선(빗변)이 8이고 사이각이 45도 → 밑변과 높이
# sin θ = 높이 / 빗변,  cos θ = 밑변 / 빗변
hyp = 8
theta = np.radians(45)
base = hyp * np.cos(theta)
ht = hyp * np.sin(theta)
print(np.round(base, 2))
print(np.round(ht, 2))
print(np.isclose(base, ht), base == ht)   # 이론상 같지만 == 는 False (부동소수점)

# %% 19. 지수함수
x = [1,2,3,4,5,6,7,8,9,10]
print("e^x = ", np.exp(x))
print("2^x = ", np.exp2(x))
print("10^x = ", np.power(10,x))   # 정수 power는 10**19부터 경고 없이 넘침 → np.power(10.0, x)

# %% 20. 로그함수
print("ln(x) = ", np.log(x))       # 자연로그 (R의 log와 같음)
print("log2(x) = ", np.log2(x))
print("log10(x) = ", np.log10(x))

# %% 21. 연립방정식: 3*x0 + x1 = 9, x0 + 2*x1 = 8
# (처음 작성: b = np.array([[9,8]]) → shape (1,2)라 ValueError)
a = np.array([[3,1],[1,2]])
b = np.array([9,8])
x = np.linalg.solve(a, b)
print("방정식의 해 =", x)
print(np.allclose(a @ x, b))   # 검산

# %% 22. 연립방정식 3개
# 2x + y + z = 1
# 4x + 3y + 4z = 2
# -4x + 2y + 2z = -6
# (처음 작성: [4,3.4] 쉼표 대신 마침표 → 행 길이가 달라 ValueError)
a = np.array([[2,1,1],[4,3,4],[-4,2,2]])
b = np.array([1,2,-6])
x = np.linalg.solve(a, b)
print("방정식의 해 =", x)   # [ 1. -2.  1.]

# %% 23. 비정방행렬의 역행렬: 의사 역행렬
a = np.random.randn(9,6)
B = np.linalg.pinv(a)   # 의사 역행렬, shape (6, 9)
print(np.allclose(a, np.dot(a, np.dot(B,a))))   # a·B·a = a

# %% 24. 2차 함수 그래프: 극소 1개, 변곡점 없음 (f'' = 6으로 항상 양수)
def my_func(x):
  return 3*x**2 + 2*x + 1
x = np.linspace(-3,3)
y = my_func(x)
plt.plot(x,y)
plt.plot(x,y, 'bo')
plt.xlabel("x", size=14)
plt.ylabel("y", size=14)
plt.grid()
plt.show()

# %% 25. 3차 함수: 극값 2개, 변곡점 1개
x = np.linspace(-3,3)
y = x**3 - 3*x**2 + 2*x +1
plt.plot(x,y)
plt.plot(x,y, 'bo')
plt.xlabel("x", size=14)
plt.ylabel("y", size=14)
plt.grid()
plt.show()

# %% 26. 4차 함수: 극값 3개, 변곡점 2개
# 두 극소가 모두 -1이라 둘 다 전역 최솟값 → 지역해를 보려면 + x 를 더해 대칭을 깸
x = np.linspace(-3,3)
y = x**4 - 4*x**2 + 3
plt.plot(x,y)
plt.plot(x,y, 'bo')
plt.xlabel("x", size=14)
plt.ylabel("y", size=14)
plt.grid()
plt.show()

# 극값·변곡점을 직접 찾기: f' = 0, f'' = 0
p = np.poly1d([1, -3, 2, 1])     # x³ − 3x² + 2x + 1
d1, d2 = p.deriv(), p.deriv(2)
for r in np.sort(d1.roots.real):
    print(round(r, 3), round(p(r), 3), '극대' if d2(r) < 0 else '극소')
print("변곡점 x =", d2.roots)

# %% 27. 한글 폰트 (matplotlib 기본 폰트에 한글 글자가 없음)
# Colab에서만:
# !apt-get update -qq
# !apt-get install fonts-nanum* -qq
import os
import matplotlib.font_manager as fm
nanum = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
if os.path.exists(nanum):
    fe = fm.FontEntry(fname=nanum, name='NanumGothic')
    fm.fontManager.ttflist.insert(0, fe)
# (처음 작성: 'font.famliy' 오타 → KeyError)
plt.rcParams.update({'font.size': 18, 'font.family': 'NanumGothic',
                     'axes.unicode_minus': False})   # 마이너스 기호 깨짐 방지

# %% 28. 설정 확인
print(f"폰트 설정: {plt.rcParams['font.family']}")
print(f"해상도(DPI): {plt.rcParams['figure.dpi']}") # 인쇄물 dot per inch
plt.plot([-1,0,1], [1,0,1])                         # x,y 축 조합해서 출력
plt.title("현재 디렉토리 설정 적용 테스트")
plt.xlabel("X 축 (한글)")
plt.show()

# %% 29. 그림 크기와 저장 해상도
plt.rcParams['figure.figsize'] = (10,6) # 단위 inch
plt.rcParams['font.size'] = 12
plt.rcParams['savefig.dpi'] = 300 # 저장 할 때의 해상도
# 300dpi ->3,000 x 1,800 pix
# 100dpi -> 1,000 x 600 pix

# %% 30. 폰트 파일 로딩 -> ttflist에 등록
# (처음 작성: 명조 이름에 NanumGothic.ttf 경로 → 고딕체가 등록됨)
font_path_myeongjo = '/usr/share/fonts/truetype/nanum/NanumMyeongjo.ttf'
if os.path.exists(font_path_myeongjo):
    fe_myeongjo = fm.FontEntry(fname=font_path_myeongjo, name='MyNanumMyeongjo')
    fm.fontManager.ttflist.insert(0, fe_myeongjo)

# %% 31. 상태기반: 함수로 폰트 바꿔 그리기
# (처음 작성: 매개변수 미사용, 제목에 문자열 그대로, xlabel 두 번, 전역 rcParams 변경)
def draw_with_font(font_name, title_text):
    x = np.linspace(0,10,100)
    y = np.sin(x)
    with plt.rc_context({'font.family': font_name, 'font.size': 15,
                         'axes.unicode_minus': False}):   # with 블록 안에서만 적용
        plt.figure(figsize=(8,4))
        plt.plot(x, y, color='royalblue', linewidth=2)
        plt.title(f"{title_text} ({font_name})")
        plt.xlabel("X축 데이터 (시간)")
        plt.ylabel("Y축 데이터 (진폭)")
        plt.grid(True, alpha=0.3)
        plt.show() # 화면출력

draw_with_font('NanumGothic', "고딕체 적용 테스트")
draw_with_font('MyNanumMyeongjo', "명조체 적용 테스트")

# %% 32. 무상태 기반 + 스타일 비교
# plt.style.use 는 전역 설정을 계속 바꿈(seaborn 스타일이 한글 폰트도 덮어씀) → style.context 사용
x = np.linspace(0,10,100)
y1 = np.sin(x)
y2 = np.cos(x)

def plot_example(style_name):
  with plt.style.context(style_name):
    fig, ax = plt.subplots(figsize=(6, 4))    # figure, axes
    ax.plot(x, y1, label="Sine", linewidth=2)
    ax.plot(x, y2, label="Cosine", linewidth=2)
    ax.set_title(f"Style: {style_name}")
    ax.legend()
    plt.show()

styles = ['ggplot', 'bmh', 'dark_background', 'seaborn-v0_8']

for s in styles:
  plot_example(s)

# %% 33. 열 중심 시각화 (ndarray는 열이름이 없음)
# group은 별도의 처리를 거쳐서 입력 -> 반복해서 시각화하는 것으로 대체
# (처음 작성: size=(50,4).cumsum(...) → 튜플에 cumsum, lable 오타)
rng = np.random.default_rng(42)
data = rng.normal(loc=0, scale=1, size=(50, 4)).cumsum(axis=0)   # 랜덤 워크
col_names = ['Col A', 'Col B', 'Col C', 'Col D'] # 열이름

fig, ax = plt.subplots(figsize=(8, 4))
for j, name in enumerate(col_names):
    # x 값은 행 인덱스가 자동으로 할당
    ax.plot(data[:, j], label=name) # 데이터의 열 하나 = 그래프의 선 하나
ax.set_title("Column-wise Line Plot")
ax.set_xlabel("Row Index (Time / Sample)")
ax.set_ylabel("Value")
ax.legend()
plt.tight_layout()
plt.show()

# 참고: 그룹별 산점도 (마스크 길이 = 데이터 행 수)
rng = np.random.default_rng(42)
n = 60
group = rng.choice(['Seoul', 'Daejeon', 'Chungju'], size=n)
age = rng.normal(50, 12, n).round()
bp = 90 + 0.6*age + rng.normal(0, 8, n)
fig, ax = plt.subplots(figsize=(7, 4))
for g in np.unique(group):
    m = group == g
    ax.scatter(age[m], bp[m], label=f'{g} (n={m.sum()})', alpha=0.8)
ax.set_xlabel('Age')
ax.set_ylabel('Blood pressure')
ax.legend()
plt.show()

# %% 34. 열마다 칸 나누기 (small multiples)
# (처음 작성: eunmerate 오타, 반복문 안에서 axes.plot → ndarray에는 plot 없음)
fig, axes = plt.subplots(nrows=1, ncols=data.shape[1], figsize=(12,3), sharey=True)

for j, ax in enumerate(axes):
  ax.plot(data[:,j], color=f"C{j}")
  ax.set_title(col_names[j])
  ax.set_xlabel("Row")
  if j == 0:
    ax.set_ylabel("Value")

plt.tight_layout()
plt.show()

# %% 35. imshow: 2차원 배열을 이미지로 (meshgrid 활용)
points = np.arange(-5,5,0.01)
xs, ys = np.meshgrid(points, points)
z = np.sqrt(xs**2 + ys**2)

plt.imshow(z, cmap=plt.cm.rainbow)
plt.colorbar()
plt.title(r"$\sqrt{x^2+y^2}$")    # 수식은 raw 문자열(r"...")
plt.show()

z = np.sin(xs) * np.cos(ys)
plt.imshow(z, cmap=plt.cm.rainbow)
plt.colorbar()
plt.title(r"$\sin(x)\cos(y)$")
plt.show()

# %% 36. 위아래로 마주 보는 막대그래프
# (처음 작성: plt.text(x+0.4, ...) → matplotlib 1.x 시절 왼쪽 정렬 기준, 지금은 가운데 정렬)
n = 12
X = np.arange(n)
Y1 = (1-X/float(n)) * np.random.uniform(0.5,1.0,n)
Y2 = (1-X/float(n)) * np.random.uniform(0.5,1.0,n)
plt.bar(X, +Y1, facecolor='#9999ff', edgecolor='white')
plt.bar(X, -Y2, facecolor='#ff9999', edgecolor='white')

for x, y in zip(X, Y1):
    plt.text(x, y + 0.05, f'{y:.2f}', ha='center', va='bottom')   # 위쪽 라벨

for x, y in zip(X, Y2):
    plt.text(x, -y - 0.05, f'{y:.2f}', ha='center', va='top')     # 아래쪽 라벨

plt.ylim(-1.25, +1.25)
plt.show()

# %% 37. 최소제곱법: 점 4개에 직선 맞추기
x = np.array([0,1,2,3])
y = np.array([-1,0.2,0.9,2.1])
A = np.vstack([x, np.ones(len(x))]).T   # 열: [x, 1]
print(A)
m, c = np.linalg.lstsq(A, y, rcond=None)[0]
print(m, c)   # 기울기 1, 절편 -0.95

# %% 38. 노이즈 속에서 직선 찾기: polyfit, poly1d
t = np.arange(0,10,0.01)
y = 2*t + 3
y_noise = y + np.random.randn(len(y))

fp1 = np.polyfit(t, y_noise,1)
print(fp1)
f1 = np.poly1d(fp1)          # 계수 → 함수 객체
print(f1)
y_fit = f1(t)                # 예측값 (np.polyval(fp1, t)와 같음)

plt.figure(figsize=(12, 8))
plt.plot(t, y_noise, label='noise', color='y')
plt.plot(t, y, ls='dashed', lw=3, color='b', label = 'original')
plt.plot(t, f1(t), lw=2, color='r', label='polyfit')
plt.grid()
plt.legend()
plt.show()

# %% 39. 3차식 피팅과 과적합(30차)
x = np.array([0.0,1.0,2.0,3.0,4.0,5.0])
y = np.array([0.0,0.8,0.9,0.1,-0.8,-1.0])
z = np.polyfit(x, y, 3) # 3차 방정식
p = np.poly1d(z)
print(p)
print(p(5.0))

p30 = np.poly1d(np.polyfit(x,y,30))   # RankWarning: 계수 31개 > 점 6개 → 과적합
xp = np.linspace(-2,6,100)
_ = plt.plot(x, y, '.', xp, p(xp), '-', xp, p30(xp), '--')
plt.ylim(-2,2)
plt.show()

# %% 40. 문제: 저장된 데이터를 로딩해서 다항식 피팅, 적합한 차수 선정
np.random.seed(42)
x = np.linspace(-3, 3, 40)
true_y = 0.5*x**3 - 2*x**2 + x + 3
noise = np.random.normal(0,3,size=x.shape)
y = true_y + noise
np.save("x.npy", x)
np.save("y.npy", y)

x = np.load("x.npy")
y = np.load("y.npy")

# 5-겹 교차검증: 학습에 쓰지 않은 데이터로 오차를 재서 차수 선택
k = 5
rng = np.random.default_rng(1)
folds = np.array_split(rng.permutation(len(x)), k)
degrees = range(1, 11)
train_rmse, val_rmse = [], []
for d in degrees:
    tr_err, va_err = [], []
    for i in range(k):
        va = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        pd_ = np.poly1d(np.polyfit(x[tr], y[tr], d))
        tr_err.append(np.mean((pd_(x[tr]) - y[tr])**2))
        va_err.append(np.mean((pd_(x[va]) - y[va])**2))
    train_rmse.append(np.sqrt(np.mean(tr_err)))
    val_rmse.append(np.sqrt(np.mean(va_err)))
best = degrees[int(np.argmin(val_rmse))]
print("교차검증으로 선택한 차수:", best)   # 3

z = np.polyfit(x, y, best)
p = np.poly1d(z)
print(p)
xp = np.linspace(-3, 3, 200)
_ = plt.plot(x, y, '.', xp, p(xp), '-')   # ylim(-4,4)로 자르면 점 40개 중 17개가 화면 밖
plt.show()

# %% 41. 차수별 피팅 비교와 BIC
degrees = [0, 1, 2, 3, 5, 10]
fits = {d: np.poly1d(np.polyfit(x, y, d)) for d in degrees}
n = len(x)
bic = {}
for d, pp in fits.items():
    rss = np.sum((pp(x) - y)**2)
    bic[d] = n * np.log(rss / n) + (d + 1) * np.log(n)
print("BIC 최소 차수:", min(bic, key=bic.get))

styles = {0: ('b:', 'Constant'), 1: ('c-', 'Linear'), 2: ('y-', 'Quadratic'),
          3: ('k-', 'Cubic'), 5: ('g--', 'Order 5'), 10: ('r-.', 'Order 10')}
plt.figure(figsize=(12, 8))
plt.scatter(x, y, s=20, color='gray', label='data')
for d, pp in fits.items():
    fmt, name = styles[d]
    plt.plot(xp, pp(xp), fmt, linewidth=2, label=f'{name} (BIC {bic[d]:.1f})')
plt.xlabel("x", fontsize=14)
plt.ylabel("y", fontsize=14)
plt.title("Polynomial Fitting", fontsize=16)
plt.grid(True)
plt.legend(loc='best', fontsize=12)
plt.show()

# %% 42. 검정: 잔차 진단 (RMSE, 잔차 표준편차, Durbin-Watson, Shapiro-Wilk, AIC)
from scipy import stats
degrees = [0, 2, 3, 5, 10]
models = {deg: np.poly1d(np.polyfit(x, y, deg)) for deg in degrees}
n = len(x)
print(f"{'Deg':>3} | {'k':>2} | {'RMSE':>7} | {'Res STD':>7} | {'DW':>6} | {'SW p-val':>9} | {'AIC':>8}")
print("-" * 62)
residuals_dict = {}
for deg in degrees:                          # [0, 2, 3, 5, 10]
    poly = models[deg]                       # 해당 모델 리턴
    y_hat = poly(x)                          # 예측값
    res = y - y_hat                          # 잔차
    residuals_dict[deg] = res                # 잔차 저장
    k = deg + 1                              # 추정하는 계수 개수 = 차수 + 1
    rss = float(np.sum(res**2))              # 잔차 제곱합
    rmse = float(np.sqrt(np.mean(res**2)))   # root mean square error
    res_std = float(np.std(res, ddof=k)) if n > k else float(np.std(res)) # n-k로 나눈 보정 표준편차
    dw = float(np.sum(np.diff(res) ** 2) / max(rss, 1e-12))  # 2 근처면 자기상관 없음
    _, sw_p = stats.shapiro(res)             # p > 0.05면 정규성 기각 안 함
    aic = n * np.log(max(rss / n, 1e-12)) + 2 * k   # 적합도 + 복잡도 벌점
    print(f"{deg:3d} | {k:2d} | {rmse:7.3f} | {res_std:7.3f} | {dw:6.3f} | {sw_p:9.4f} | {aic:8.2f}")

# %% 43. 2차식 최소제곱법: 열 [x², x, 1]
import numpy.linalg as la
import numpy.random as npr
x = np.linspace(0,2,11)
y = 6*x*x + .5*x + 2 + npr.normal(0,0.6,len(x))
plt.plot(x, y, 'o')
A = np.vstack([x*x, x, np.ones(len(x))]).T

b = la.lstsq(A, y, rcond=None)[0]
print(b)

xi = np.linspace(0,2,200)
yi = b[0]*xi*xi + b[1]*xi + b[2]
plt.plot(xi, yi, 'r-')
plt.show()

# %% 44. 기술통계
scores = np.array([85,92,78,92,65,88,100,72,85,92])
print(f"원본 데이터 : {scores}\n")
print("--- [1] 기초 통계량 ---")
print(f"평균 (mean): {np.mean(scores)}")
print(f"중앙값 (median): {np.median(scores)}")
print(f"최대값 (max): {np.max(scores)}  (인덱스:{np.argmax(scores)})")
print(f"최소값 (min): {np.min(scores)}  (인덱스:{np.argmin(scores)})")
print(f"점수범위 (ptp): {np.ptp(scores)}")
print("--- [2] 분산 및 편차 ---")
print(f"표준편차 (std): {np.std(scores)}")        # ddof=0 (n으로 나눔), R의 sd()는 ddof=1
print(f"분산 (var): {np.var(scores)}")
print("--- [3] 분포 상세 분석 ---")
print(f"1사분위수 (25%): {np.quantile(scores, 0.25)}")
print(f"상위 10% 점수 : {np.percentile(scores, 90)}")
print("--- [4] 고유값 및 빈도 분석 ---")
val, counts = np.unique(scores, return_counts=True)
print(f"등장한 점수들: {val}")
print(f"각 점수별 인원: {counts}")
study_hours = np.array([8,10,7,11,5,9,12,6,8,10])
corr = np.corrcoef(study_hours, scores)[0,1]
print(f"공부시간과 성적간의 상관계수:{corr:.4f}")

# %% 45. 누적합·누적곱, 축별 집계
arr = np.array([[1,2,3],[4,5,6],[7,8,9]])
print("원본\n", arr)
print("누적합(axis=0, 위→아래)=\n", arr.cumsum(0))
print("누적곱(axis=1, 왼쪽→오른쪽)=\n", arr.cumprod(1))
arr = np.random.randn(5,4)
print(arr)
print("배열의 평균=", arr.mean())
print(np.mean(arr))
print("배열의 합계=", arr.sum())
print(np.sum(arr))
print("행별 평균 (axis=1) = ", arr.mean(axis=1))
print("열별 합계 (axis=0) = ", arr.sum(0))

# %% 46. 벡터: 내적, 크기(노름), 코사인 유사도
vec1 = np.arange(5)
vec2 = np.arange(1,6)

print(vec1)
print(vec2)
print(vec1 * vec2)            # 원소별 곱
print(np.sum(vec1 * vec2))    # 내적 = vec1 @ vec2

print(np.sqrt(np.sum(vec1**2))) # 피타고라스  벡터의 크기값
print(np.linalg.norm(vec1))

costheta = (vec1 @ vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
print(costheta)
# -1(두 벡터가 반대방향), 0(직교한다), 1(두 데이터는 방향이 일치)

# %% 47. 행렬 거듭제곱, 그람 행렬, 공분산·상관행렬
A = np.array([[1,2],[3,4]])
print(A)
print(A ** 2) # 요소 거듭제곱
print(A @ A)  # 행렬 거듭제곱 (정방행렬만 가능), 변환의 합성
print(A.T @ A) # 열과 열 사이의 내적 (그람 행렬, 대칭)

X = np.column_stack([study_hours, scores])   # (10, 2): 열 = 변수
Xc = X - X.mean(axis=0)              # 1) 열마다 평균 빼기 (중심화)
cov = Xc.T @ Xc / (len(X) - 1)       # → 공분산 행렬 = np.cov(X, rowvar=False)
Z = Xc / X.std(axis=0, ddof=1)       # 2) 표준편차로 나누기 (표준화)
corr = Z.T @ Z / (len(X) - 1)        # → 상관계수 행렬 = np.corrcoef(X, rowvar=False)
print(cov)
print(corr)

print(A @ A.T) # 행과 행 사이의 내적 (샘플끼리의 유사도)
