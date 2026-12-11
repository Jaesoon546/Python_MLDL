# 2026-12-10 Python 머신러닝·딥러닝 3일차 — pandas (Series, DataFrame, 인덱싱, 집계, 시계열, SQL 연동)
# Drive의 Colab 노트북 03_Pandas.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# 수업 중 에러가 났던 코드는 고친 코드로 넣고, 원인을 주석으로 남겼어요.
# Colab 전용 명령(!pip, !apt-get, input(), Google Drive 경로)은 .py에서도 돌아가게 바꾸고 원래 코드를 주석으로 남겼어요.

# pandas = numpy(ndarray) + dict
# - Series: 이름표(인덱스)가 붙은 1차원 배열, DataFrame: Series를 열로 묶은 표 (Row index + Column index)
# - 함수형 프로그래밍(벡터화 연산), 데이터베이스(group by), 엑셀(pivot table)
# - SQL 대응: SELECT → df[], WHERE → boolean indexing, GROUP BY → groupby(), ORDER BY → sort_values(), JOIN → merge()
# - 저장 포맷: CSV to_csv(), JSON to_json(), Pickle to_pickle(), Parquet to_parquet()
# - 함수 적용: map(원소), apply(행·열), applymap → pandas 2.1부터 DataFrame.map

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %% 0. 버전 확인
# !lsb_release -a
print(pd.__version__)

# %% 1. Series 만들기
courses = pd.Series(["numpy","pandas","scipy",
                     "statsmodels", "scikits","tensorflow","keras","pytorch"])
print(courses)
# scipy -> NumPy 위의 과학계산 라이브러리
# statsmodels -> 회귀분석·시계열 같은 통계 모델링용 (R을 대신)
# scikits -> 머신러닝(scikit-learn: 분류·회귀·군집, 교차검증, 전처리)의 표준
# tensorflow,pytorch,keras -> 딥러닝 프레임워크

# %% 2. 인덱스·키·값
# pandas = ndarray + dict (중복을 허용하고 순서를 보장)
# range(list), arange(ndarray), RangeIndex(index) : 행이름
print(courses.index)
print("Key")
print(courses.keys())      # 메서드라 괄호 필요 (courses.keys 는 함수 자체가 출력됨)
print("Value")
print(courses.values)      # NumPy 배열로 받으려면 courses.to_numpy() 권장
print("type")
print(type(courses))

# %% 3. ndarray 속성
print("타입")
print(courses.dtype) # pandas 2.x: object / pandas 3.0: str
print(courses.shape) # (8, )
print(courses.ndim)  # 1
print(courses.size)  # 8

# %% 4. 요약
print("배열", courses.array)  # 배열로 표현 (pandas 2.x: NumpyExtensionArray, 3.0: StringArray)
print("해더정보")
print(courses.head())         # 앞 5개
print(courses.tail())         # 뒤 5개
print(courses.describe())     # count, unique, top, freq(도수)
courses.info()

# %% 5. 인덱스를 지정한 Series, loc / iloc
ser = pd.Series([20,25,15,10],
                ["Java","Spark","PySpark","Pandas"])
print(ser)
print(ser.index)
print(ser['Spark'])            # 25   이름(라벨)으로
print(ser.loc['Spark'])        # 25   이름으로 (명시적)
print(ser.iloc[1])             # 25   위치(0부터)로 (명시적)  ※ ser[1] 은 pandas 3.0에서 KeyError
print(ser[['Java', 'Pandas']]) # 여러 개: 20, 10
print(ser[ser > 15])           # 불리언 인덱싱: Java 20, Spark 25

# %% 6. 딕셔너리 + index → 라벨로 정렬(alignment)
d = {'a':1, 'b':2, 'c':3}
ser = pd.Series(data = d, index=['a', 'y', 'z'])   # 없는 키(y, z)는 NaN → float64
print(ser)
print(pd.Series(d))                           # a 1, b 2, c 3  (int64)  ← 키가 그대로 인덱스
print(pd.Series(d, index=['c', 'a', 'b']))    # c 3, a 1, b 2  ← 순서만 바꾸기

# %% 7. apply: 원소마다 함수 적용 (NaN도 그대로 NaN)
def cube(x):
  return x**3
ser2 = ser.apply(cube)
print(ser2)
print(ser.apply(lambda x: x ** 3))
print(ser ** 3)               # 벡터화 연산이 더 빠름
print(ser['a'])

# %% 8. 라벨 슬라이스와 위치 슬라이스
data = pd.Series([0.25,0.5,0.75,1.0],
                 index=['a','b','c','d'])
print(data['b'])             # 0.5        라벨로 하나
print(data.iloc[1])          # 0.5        위치로 하나
print(data['a':'c'])         # a, b, c    라벨 슬라이스는 끝(c)을 포함!
print(data.iloc[0:2])        # a, b       위치 슬라이스는 끝 미포함
print(data[data > 0.3])      # b, c, d    불리언 인덱싱
print('a' in data)           # True       딕셔너리처럼 인덱스(키) 검사
print(data.keys())
print(data.values)
print(list(data.items()))

# 실시간으로 데이터 입력 가능 (없는 라벨에 대입하면 추가)
data['e'] = 1.25
print(data)
print(data['a':'c'])  # 라벨 슬라이스: 끝 라벨(c) 포함
print(data[0:2])      # 위치 슬라이스: 끝 위치(2) 제외
print(data[['a', 'e']]) # 리스트로 고르면 Series 형태 유지
data['a'] = 100 # 수정 (float64라 100.0으로 저장)

# %% 9. Series 통계 (pandas 기본: std·var는 n-1, NaN은 건너뜀)
a = np.array([1,2,3,4,5,6,7,8,9])
numbers = pd.Series(a)
print("합계",numbers.sum())
print("중위수",numbers.median())
print("평균",numbers.mean())
print("분산",numbers.var())          # 7.5  (np.var는 6.667: ddof=0)
print("표준편차",numbers.std())
print("결측 제외 개수",numbers.count())
print("기본통계설명",numbers.describe())
print("데이터 곱",numbers.product())  # 9! = 362880
print("상관계수",numbers.corr(pd.Series(a)))   # corr은 다른 Series 하나를 받음 (corr(a, a)는 TypeError)

# %% 10. 문제1: 평균을 수식으로 구해보기
# 1) Series 함수로 수식 그대로
print("평균 (합/개수)", numbers.sum() / numbers.count())   # 45 / 9 = 5.0
# 2) 파이썬 내장 함수
print("평균 (sum/len)", sum(numbers) / len(numbers))
# 3) 반복문으로 직접 더하기
total = 0
for v in numbers:
    total += v
print("평균 (반복문)", total / len(numbers))
print("평균 (mean)", numbers.mean())                      # 비교용

m = numbers.sum() / numbers.count()                        # 평균
var = ((numbers - m) ** 2).sum() / (numbers.count() - 1)   # 표본 분산
std = var ** 0.5                                           # 표준편차
print("분산", var, numbers.var())   # 7.5  7.5
print("표준편차", std, numbers.std())  # 2.7386...  2.7386...

# %% 11. 범위(max - min)를 구하는 세 가지 방법
print("방법1 (max - min):", a.max() - a.min()) # NumPy 메서드 (데이터 중심)
print("방법2 (np.ptp:)", np.ptp(a))            # NumPy 함수 (함수 중심)
print("방법3 (agg)", numbers.agg(lambda x : x.max() - x.min())) # pandas 집계 (데이터 중심)
# agg : aggregate 집계함수 → 여러 통계를 한 번에
print(numbers.agg(['min', 'max', 'mean']))   # min 1.0, max 9.0, mean 5.0

# %% 12. DataFrame: Series를 열로 묶은 표
area = pd.Series({'California': 423967, 'Texas': 695662, 'New York': 141297, 'Florida': 170312, 'Illinois': 149995})
pop = pd.Series({'California': 38332521, 'Texas': 26448193, 'New York': 19651127, 'Florida': 19552860, 'Illinois': 12882135})
data = pd.DataFrame({'area':area, 'pop':pop})
print(data)
print(data['area']) # 열 (대괄호 방식 권장)
print(data.area)    # 속성 방식 ※ data.pop 은 DataFrame.pop 메서드라 열이 아님!

# %% 13. loc / iloc / at / iat
print(data.loc['California'])                         # 행 하나 → Series
print(data.loc[['Texas', 'Florida']])                 # 행 여러 개 → DataFrame
print(data.loc['California', 'pop'])                  # 값 하나: 38332521
print(data.loc['California':'Florida'])               # 행 범위 (끝 포함)
print(data.loc[['Texas', 'Florida'], ['area']])       # 행·열 목록 → DataFrame
print(data.loc[data['pop'] > 20000000, 'area'])       # 조건으로 행 고르고 area 열만
print(data.iloc[0])        # 0행
print(data.iloc[0, 1])     # 0행 1열
print(data.iloc[0:3])      # 0 ~ 2 행 (3 제외)

# %% 14. 파생변수, 전치, 정렬
data['density'] = data['pop'] / data['area']   # 파생변수 추가
print(data)
print(data.T)    # 전치 (열마다 dtype이 섞여 float64로 바뀜)
data['density'] = (data['pop'] / data['area']).round(1)   # 소수 첫째 자리로
print(data.sort_values('density', ascending=False))       # 밀도 높은 순 (ORDER BY)
print(data[data['density'] > 100])                        # 밀도 100 초과 (WHERE)
print(data.iloc[:3, :2])
print(data.loc[:'Illinois',:'pop'])

# %% 15. 문제 2: density > 100 인 'pop', 'density' 열을 출력
print(data.loc[data.density > 100, ['pop', 'density']])
print(data[data['density'] > 100][['pop', 'density']])   # 두 단계로 (결과 같음)
print(data.query('density > 100')[['pop', 'density']])   # query: SQL처럼 문자열 조건

mask = [False, True, True, False, False]     # 위치 기준 불리언 (iloc에는 조건 Series 불가)
print(data.iloc[mask])
print(
    data[
        (data['pop'] > 20000000) &
        (data['area'] > 200000)
    ]
)
print(data.query('pop > 20000000 and area > 200000'))
print(data.at['Texas', 'pop']) # 이름으로 값 하나 (loc의 빠른 버전)
print(data.iat[1,1])           # 위치로 값 하나 (iloc의 빠른 버전)

# %% 16. 정렬
print(data.sort_values('pop'))
print(data.sort_values('pop', ascending=False))              # 인구 많은 순
print(data.sort_values(['density', 'area']))                 # 여러 기준
print(data.sort_values('pop', ascending=False).head(3))      # 상위 3개 (TOP N)
print(data.nlargest(3, 'pop'))                               # 같은 결과, 더 짧게
print(data.sort_index())                                     # 인덱스(주 이름) 알파벳순

# %% 17. reindex: key의 순서를 보장
s = pd.Series(np.random.randn(5), index=['a','b','c','d','e'])
print(s)
print(s.reindex(['e','b','f','d']))                 # 없는 라벨 f는 NaN, a·c는 빠짐
print(s.reindex(['e', 'b', 'f', 'd'], fill_value=0))

# %% 18. 도수분포표
data = np.array(['a','b','c','d','a'])
s = pd.Series(data)
print("시리즈 인덱스", s.index)
print("시리즈 인덱스의 값 ", s.index.values)
print(s.value_counts())
print("상대도수분포표", s.value_counts(normalize=True))
print(s.describe())
print(s.value_counts(ascending=True))   # 적은 순
print(s.value_counts(sort=False))       # 등장 순서 그대로
print(s.value_counts(dropna=False))     # NaN 개수도 함께 셈 (결측 확인용)

# %% 19. 결측과 인덱스 정렬 연산
sdata = {'Ohio':35000 , 'Texas':71000, 'Oregon':16000, 'Utah':5000}
obj3 = pd.Series(sdata)
print(obj3)
states = ['California', 'Ohio', 'Oregon', 'Texas']
obj4 = pd.Series(sdata, index = states)
print(obj4)
print("null이 있는가", pd.isnull(obj4))
print("결측치가 아닌 데이터", pd.notnull(obj4))
print("시리즈 연산결과를 출력", obj3 + obj4)          # 이름으로 짝지어 더함 (한쪽만 있으면 NaN)
print(obj3.add(obj4, fill_value=0))

# %% 20. 벡터화된 문자열 함수 (.str)
print(pd.Series(obj4.index.values).str.upper())
print(pd.Series(obj4.index.values).str.count('a'))   # 대소문자 구분, 인수는 정규표현식
print(obj4.index.str.upper())                        # Index에도 .str이 있음
s = pd.Series(obj4.index.values)
print(s.str.lower())              # 소문자
print(s.str.strip())              # 앞뒤 공백 제거
print(s.str.len())                # 글자 수
print(s.str.contains('O'))        # 포함 여부 → 불리언 마스크
print(s.str.startswith('O'))      # 시작 글자
print(s.str.replace('a', 'A'))    # 치환
print(s.str[:3])                  # 앞 3글자 슬라이스

# %% 21. sales 데이터 (결측 포함)
sales = pd.DataFrame({ "date": pd.to_datetime([ "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04",
                                               "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08" ]),
                       "region": ["서울", "서울", "부산", "부산", "대구", "대구", "서울", "부산"],
                       "product": ["노트북", "마우스", "노트북", "키보드", "마우스", "키보드", "키보드", "마우스"],
                       "unit": [3, 10, 2, 5, 8, 4, 6, np.nan], "price": [1200000, 25000, 1150000, 80000, 24000, 75000, 85000, 26000],
                       "discount": [0.05, 0.00, 0.10, 0.05, np.nan, 0.00, 0.03, 0.02] })
print(sales.head())
print(sales.tail())
sales.info()

# %% 22. 문제 3: 행·열 고르기
print(sales['region'])                                       # region 열만 출력
print(sales.loc[0:1, ['region', 'product', 'unit']])         # 첫·두번째 행 (loc는 끝 포함)
print(sales.loc[sales.region == '서울'])                     # region이 "서울"
print(sales.loc[sales.unit >= 5])                            # unit 5 이상 (NaN 행은 빠짐)
print(sales[(sales['region'] == '부산') & (sales['price'] >= 80000)])   # 부산이면서 80000 이상
print(sales.query("region == '부산' and price >= 80000"))
print(sales[(sales['product'] == '노트북') | (sales['product'] == '키보드')])  # 노트북 또는 키보드
print(sales.loc[sales["product"].isin(["노트북", "키보드"])])
print(sales.query("product in ['노트북', '키보드']"))
print(sales.query("product not in ['노트북', '키보드']"))

# %% 23. 파생변수: 총액, 할인액, 순매출
sales['gross_amount'] = sales['unit'] * sales['price']                  # 총액 = 수량 × 단가
sales['discount_amount'] = sales['gross_amount'] * sales['discount']    # 할인액 = 총액 × 할인율
sales['net_amount'] = sales['gross_amount'] - sales['discount_amount']  # 순매출 = 총액 − 할인액
print(sales)
print(sales.isnull().sum())
print(sales['net_amount'].sum())          # 6,914,700  ← 결측 2행이 조용히 빠진 합계
print(sales['net_amount'].isna().sum())   # 2

# 결측 처리 후 파생변수를 "다시 계산"해야 반영됨
sales['unit'] = sales['unit'].fillna(0)
sales['discount'] = sales['discount'].fillna(0)
sales['gross_amount'] = sales['unit'] * sales['price']
sales['discount_amount'] = sales['gross_amount'] * sales['discount']
sales['net_amount'] = sales['gross_amount'] - sales['discount_amount']
print(sales)
print(sales['net_amount'].sum())          # 7,106,700

print(sales.sort_values("net_amount", ascending=False)) # 내림차순
print(sales.sort_values(["region","net_amount"], ascending=[True, False]))

# %% 24. 등급 파생변수: 3,000,000 이상 A, 500,000 이상 B, 그 외 C
# (처음 작성: sales.agg(lambda x : x >= 3000000 == "A") → 문자열 열에도 비교해서 TypeError)
def grade(v):
    if v >= 3000000:
        return 'A'
    elif v >= 500000:
        return 'B'
    return 'C'
sales['grade'] = sales['net_amount'].apply(grade)
print(sales['grade'])
n = sales['net_amount']
print(np.select([n >= 3000000, n >= 500000], ['A', 'B'], default='C'))   # 벡터화 (결과 같음)
print(pd.cut(n, bins=[-np.inf, 500000, 3000000, np.inf], labels=['C', 'B', 'A'], right=False))

# %% 25. iris: scikit-learn Bunch 데이터
from sklearn.datasets import load_iris
iris = load_iris()
print(type(iris))

# (처음 작성: np.c_([...], columns=...) → np.c_는 대괄호로 사용, columns는 DataFrame 인수)
df = pd.DataFrame(
    data=np.c_[iris['data'], iris['target']],
    columns=iris['feature_names'] + ['target']
)
print(df.head())

iris_bunch = load_iris()                                   # 원본(Bunch)은 이름을 따로
iris = pd.DataFrame(
    data=np.c_[iris_bunch['data'], iris_bunch['target']],
    columns=iris_bunch['feature_names'] + ['target']
)
iris['target'] = iris['target'].astype(int)                # 품종 번호를 정수로
iris.info()

iris.columns = ['SepalLength', 'SepalWidth', "PetalLength", "PetalWidth","Name"]
iris['Name'] = iris['Name'].astype("int32") # 형변환
print(iris.head())
iris.plot()
plt.show()

# %% 26. seaborn pairplot (분석용 시각화 패키지 → EDA)
import seaborn as sns
sns.pairplot(iris.iloc[:,:4], height=2)
plt.show()
iris['Species'] = iris['Name'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
sns.pairplot(iris.drop(columns='Name'), hue='Species', height=2)
plt.show()

# %% 27. 메서드 체이닝 (R의 %>% 와 같은 흐름, 원본은 수정 x)
# (처음 작성: x.PatalLength 오타 → AttributeError)
ax = (
    iris
    .query('SepalLength > 5')                                    # 1) 행 필터
    .assign(
        SepalRatio=lambda x: x.SepalWidth / x.SepalLength,       # 2) 파생변수 두 개
        PetalRatio=lambda x: x.PetalWidth / x.PetalLength,
    )
    .plot(kind='scatter', x='SepalRatio', y='PetalRatio')       # 3) 산점도
)
plt.show()

# (처음 작성: groupby 없이 .agg(이름=(열, 함수)) → AvgSepalLength가 행이 되어 sort_values KeyError)
result = (
    iris.query('SepalLength > 5')
        .assign(SepalRatio=lambda x: x.SepalWidth / x.SepalLength)
        .groupby('Name')
        .agg(
            Count=('Name', 'count'),
            AvgSepalLength=('SepalLength', 'mean'),
            AvgSepalRatio=('SepalRatio', 'mean'),
        )
        .sort_values('AvgSepalLength', ascending=False)    # 내림차순
)
print("분석결과")
print(result.round(3))

# %% 28. 문제: 20세 초과 → ratio = score/age → 도시별 평균
student = pd.DataFrame({ "name": ["Kim", "Lee", "Park", "Choi", "Jung", "Han", "Song", "Lim"],
                        "city": ["Seoul", "Seoul", "Busan", "Busan", "Daegu", "Daegu", "Seoul", "Busan"],
                         "age": [20, 22, 21, 24, 23, 19, 25, 26],
                         "score": [80, 95, 70, 88, 92, 60, 85, 77] })
print(student)

# (처음 작성: Count=('age', 'score', 'ratio') → 튜플은 (열, 함수) 두 개만, TypeError)
result = (
    student.query('age > 20')
        .assign(ratio=lambda x: x.score / x.age)
        .groupby('city')
        .agg(
            Count=('name', 'count'),
            Avgage=('age', 'mean'),
            Avgscore=('score', 'mean'),
            Avgratio=('ratio', 'mean'),
        )
)
print("분석결과")
print(result.round(2))

print(student.groupby('city')['score'].max())                       # 도시별 최고 점수
idx = student.groupby('city')['score'].idxmax()
print(student.loc[idx, ['city', 'name', 'score']])                  # 누가 최고 점수인지

# %% 29. 문제 1~5: 딕셔너리 → DataFrame
data = {'Name':pd.Series(['김하나','이하나','삼하나','사하나','오하나', '육하나','칠하나']),
        'Age':pd.Series([25,26,25,23,30,29,23]),
        'Rating':pd.Series([4.23,3.24,3.98,2.56,3.20,4.6,3.8]) }
df = pd.DataFrame(data)          # 문제 1: 데이터 프레임으로 작성
print(df)
print(type(data))                # 문제 2: <class 'dict'>
print(type(df))                  #         <class 'pandas.DataFrame'>
print(df.dtypes)
print(df.ndim)                   # 문제 3: 2
print(df.shape)                  #         (7, 3)
print(df.size)                   # 문제 4: 21
print(df.values)                 # 문제 5: 값만 (dtype=object)
print("상관계수")
print(df.iloc[:, [1,2]].corr())  # 0.259

# %% 30. 문제: 상관계수를 수식으로 계산 (공분산 / (A표준편차 * B표준편차))
x = df['Age']
y = df['Rating']
dx = x - x.mean()        # 나이 편차
dy = y - y.mean()        # 평점 편차
cov = (dx * dy).sum() / (len(x) - 1)    # 공분산 (n-1로 나눔)
r = cov / (x.std() * y.std())           # 공분산 / (A표준편차 * B표준편차)
print("공분산  :", cov)
print("상관계수:", r)
print("상관계수:", x.corr(y))
print("공분산  :", x.cov(y))

# %% 31. describe의 include
print(df.describe())                         # 숫자 열만
print(df.describe(exclude='number'))         # 문자 열 (수업: include=['object'], pandas 3.0에서는 경고)
print(df.describe(include='all'))            # 모든 열

# %% 32. 문제: frame2
data={'state': ['경기', '강원', '서울', '충북', '인천'], 'year':[2000,2001,2002,2001,2002], 'pop':[1.5,1.7,3.6,2.4,2.9]}
frame2=pd.DataFrame(data, index=['one', 'two', 'three', 'four', 'five'])
print(frame2)

print(frame2['state'])                       # state만 출력
frame2['debt'] = 16.5                        # debt 열 추가 (모든 값 16.5)

def estern(y):                               # 서울이면 True
    if y == '서울':
        return True
    return False
frame2['estern'] = frame2['state'].apply(estern)   # = frame2['state'] == '서울'

# (처음 작성: np.array([...], index=...) → ndarray에는 index가 없어 TypeError)
val = pd.Series([-1.2, -1.5, -1.7], index=['two', 'three', 'five'])
frame2['debt'] = val                         # 이름으로 짝 맞춤, one·four는 NaN

print(frame2[['pop', 'debt']].sum())         # pop 12.1, debt -4.4
print(frame2.describe(include='all'))        # 모든 열 요약
print(frame2['state'].value_counts())        # state 도수분포표
print(frame2.sort_values('year'))            # year 기준 정렬

# %% 33. 시계열: DatetimeIndex, Timedelta, Period
df = pd.DataFrame({"y": [1, 2, 3]},
                  index=pd.to_datetime(["2000-03-31 00:00:00", "2000-05-31 00:00:00", "2000-08-31 00:00:00"]))
print(df)
print(df.axes)
print(df.loc['2000-05'])               # 2000년 5월 데이터 (문자열로 부분 선택)
print(df.loc['2000-04':'2000-06'])     # 4~6월 범위 → 5월 31일 행만
print(df.index.year)                   # [2000, 2000, 2000]
print(df.index.month)                  # [3, 5, 8]
print(df.asfreq('ME'))                 # 매월 말일로 채우기 (빠진 달은 NaN)

df_timedelta = df.copy()
base_date = pd.Timestamp("2000-01-01")
df_timedelta.index = df_timedelta.index - base_date
print(df_timedelta)                          # 90 days, 151 days, 243 days
print(df_timedelta.index.days)
print(base_date + pd.Timedelta(days=90))     # 2000-03-31
print(df.index[1] - df.index[0])             # 61 days
print(df.index.to_series().diff().dt.days)   # [NaN, 61, 92]

df_range = df.reset_index(drop=True)
print(df_range)
print("axes:", df.axes)

df_period = df.copy()
df_period.index = df_period.index.to_period("M")
print(df_period)

# %% 34. 문제: 도시 인구 데이터
data = {"서울" : ["수도권", 9904312, 9631482, 9762546, 9853972, 0.0283],
        "부산" : ["경상권", 3448737, 3393191, 3512547, 3655437, 0.0163],
        "인천" : ["수도권", 2890451, 2632035, 2517680, 2466338, 0.0982],
        "대구" : ["경상권", 2466052, 2431774, 2456016, 2473990, 0.0141]}
columns = ['지역','2018', '2017', '2016', '2015', '2015-2018증가율']

# 위 데이터를 데이터 프레임만들기 (딕셔너리 키가 행 → orient='index')
df = pd.DataFrame.from_dict(data, orient='index', columns=columns)
print(df)

# 2015-2018년 증가율을 %로 변경 (다시 실행하면 또 곱해지니 주의)
df["2015-2018증가율"] = df["2015-2018증가율"] * 100
print(df)

# 2015-2017년의 증가율 = (비교년도 - 기준년도) / 기준년도
# (처음 작성: (2015 - 2017) / 2017 → 기준·비교가 뒤바뀌어 부호가 반대)
df["2015-2017증가율"] = (df["2017"] - df["2015"]) / df["2015"]
df["2015-2017증가율"] = (df["2015-2017증가율"] * 100).round(2)
print(df)

df["growth_level"] = pd.cut(
    df["2015-2017증가율"],
    bins=[-10, 0, 5 , 10],                 # (−10,0] 낮음 / (0,5] 중간 / (5,10] 높음
    labels=["낮음", "중간", "높음"]
)
print(df[["2015-2017증가율", "growth_level"]])

# %% 35. 한글 폰트 + 막대그래프
# Colab에서만:
# !apt-get update -qq
# !apt-get install fonts-nanum* -qq
import matplotlib.font_manager as fm
FONT = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
if os.path.exists(FONT):
    fm.fontManager.ttflist.insert(0, fm.FontEntry(fname=FONT, name='NanumGothic'))
plt.rcParams.update({
    'font.size': 18,
    'font.family': 'NanumGothic',
    'axes.unicode_minus': False,   # 눈금의 마이너스 기호(−)가 네모(□)로 깨지는 경우 방지
})

# (처음 작성: df.plot(x="지역", ...) → x축이 도시가 아니라 권역(수도권·경상권)으로 표시됨)
df["2015-2017증가율"].plot(kind="bar")
plt.title("2015~2017 인구 증가율 (%)")
plt.axhline(0, color="gray", lw=1)      # 0 기준선: 증가/감소 구분
plt.xticks(rotation=0)
plt.show()

# %% 36. MultiIndex (계층적 인덱스)
index = [('California', 2000), ('California', 2010), ('New York', 2000),
  ('New York', 2010), ('Texas', 2000), ('Texas', 2010)]
populations = [33871648, 37253956, 18976457, 19378102, 20851820, 25145561]
pop = pd.Series(populations, index=index)
print(pop)
print(pop[[i for i in pop.index if i[1] == 2010]])   # 튜플 인덱스: 직접 골라야 함

mi = pd.MultiIndex.from_tuples(index)
pop = pop.reindex(mi)
print(pop)
print(pop[:, 2010])           # 모든 주의 2010년
print(pop['Texas'])           # Texas의 모든 연도
print(pop.unstack())          # 안쪽 단계(연도)를 열로 펼치기

# %% 37. 문제: 이름, 국어, 영어, 수학 점수를 입력받아 DataFrame 작성
# (처음 작성: student 변수를 리스트와 input 문자열에 같이 써서 'str' has no attribute 'append')
# Colab에서는 input()으로 받았어요. .py에서도 바로 돌아가게 수업 때 입력한 값을 리스트로 넣었어요.
# line = input("학생의 이름, 국어, 영어, 수학 점수를 입력: ")
inputs = ["김대한, 90,90,90", "김민국,100,90,70", "김만세,96,99,60"]

scores = []     # 점수 [국어, 영어, 수학]를 모을 리스트
names = []      # 이름을 모을 리스트
for line in inputs:
    data = [x.strip() for x in line.split(",")]                  # 쉼표로 나누고 공백 제거
    names.append(data[0])
    scores.append([int(x) for x in data[1:]])                    # 문자 → 정수

df = pd.DataFrame(scores, index=names, columns=["국어", "영어", "수학"])
df['국어'] = pd.to_numeric(df['국어'])       # 문자열로 받았다면 숫자로 변환
df['영어'] = pd.to_numeric(df['영어'])
df['수학'] = pd.to_numeric(df['수학'])
df.info()
print(df.describe())
print(df.iloc[:,:].sum())
print(df.iloc[:,:].mean())
print(type(df.apply(lambda x : x.sum(), axis=0)))

df['합계'] = df.iloc[:,:3].apply(lambda x : x.sum(), axis=1)        # = df.iloc[:, :3].sum(axis=1)
df['평균'] = df.iloc[:,:3].apply(lambda x : x.mean(), axis=1).round(1)

# 등수: 합계로 정렬한 순서의 이름에 1, 2, 3을 붙인 뒤 인덱스로 짝 맞춤
result = df.sort_values(by=['합계'], axis=0, ascending=False)
ser = pd.Series(np.arange(len(df)) + 1, index = result.index)
print(ser)
df["등수"] = ser
print(df)
df['등수_rank'] = df['합계'].rank(ascending=False, method='min').astype(int)   # 동점자는 같은 등수
print(df)

# %% 38. pandasql: DataFrame에 SQL (SQLite)
# !pip install pandasql
import seaborn as sns
tips_df = sns.load_dataset("tips")      # 인터넷 연결 필요
print(tips_df.head())
try:
    from pandasql import sqldf
    run_query = lambda query :  sqldf(query, globals())
    query_1 ="""
    SELECT *
    FROM tips_df
    LIMIT 10;
    """
    result_1 = run_query(query_1)       # category 열은 문자열로 돌아옴
    print(result_1)
except ImportError:
    print("pandasql 미설치: pip install pandasql")

# %% 39. DuckDB: 파일·DataFrame에 바로 SQL
# !pip install duckdb
import duckdb
print(duckdb.sql("SELECT day, COUNT(*) AS n, ROUND(AVG(tip), 2) AS avg_tip "
                 "FROM tips_df GROUP BY day ORDER BY avg_tip DESC").df())

# Colab 경로: /content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/iris.csv
IRIS_CSV = os.environ.get("IRIS_CSV", "/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/iris.csv")
if os.path.exists(IRIS_CSV):
    # iris.csv는 헤더가 없는 파일 → 첫 줄이 열 이름이 되지 않게 header=None
    df = pd.read_csv(IRIS_CSV, header=None,
                     names=["sepal_length", "sepal_width", "petal_length", "petal_width", "species"])
    print(df.head())

    # 대량의 데이터: 파일을 불러오지 않고 바로 SQL (헤더가 없어서 column0, column1 … 로 이름이 붙음)
    result = duckdb.sql(f"""
    SELECT *
    FROM '{IRIS_CSV}'
    ORDER BY column0 DESC
    """).df()
    print(result.head())

    # (처음 작성: read_csv("경로".AUTO_DETECT=TRUE): → 마침표·콜론 오타로 ParserException)
    conn = duckdb.connect()
    conn.sql(f"""
        CREATE OR REPLACE TABLE iris_table AS
        SELECT * FROM read_csv('{IRIS_CSV}', auto_detect = true);
    """)
    print(conn.sql("SHOW TABLES").df())                       # iris_table 생성 확인
    print(conn.sql("SELECT COUNT(*) FROM iris_table").df())   # 150
    print(conn.sql("select * FROM iris_table;"))              # DuckDB 박스 표 (.df() 없이)
else:
    print("iris.csv 경로가 없어서 DuckDB 파일 실습을 건너뜀:", IRIS_CSV)
