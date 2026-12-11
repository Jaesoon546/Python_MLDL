# 2026-12-11 Python 머신러닝·딥러닝 4일차 — 데이터 정제와 전처리 (Data Cleansing & Wrangling)
# Drive의 Colab 노트북 04_DataCleansing.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# 노트북은 셀의 마지막 줄만 보여주므로, 값을 보여주던 줄은 print()로 감쌌어요.
# 수업 중 에러·경고가 났던 코드는 고친 코드로 넣고 원래 코드와 원인을 주석으로 남겼어요.
# Colab 전용 명령(!pip, !apt-get)은 주석, Drive 경로는 실행 폴더의 data/cust_mast.csv로 대체돼요.

# 전처리 4단계: 1.Cleaning(오타·중복·단위) 2.Structuring(merge·concat·melt/pivot)
#              3.Feature Engineering(파생변수·도메인 지식) 4.Optimization(타입 변경·PCA·파일 저장)
# 핵심 원칙: 전처리의 목적은 일반화된 모델
#  - 데이터 누수: 먼저 나누고, 통계량(평균·min·max·분위수)은 train에서만 fit → test는 transform만
#  - 같은 데이터가 train/test에 같이 들어가면 성능이 부풀려짐 (중복 제거는 분할 전)
#  - 미래 정보 금지 (시계열의 bfill 등)
#  - 범주형을 숫자로 넣으면 크기(가중치)가 생김 → one-hot
#  - 학습에 없던 범주, 학습·추론 스크립트의 전처리 차이 → 학습된 인코더·Pipeline으로 저장


# %% [markdown]
# # 20261211 직업훈련 AI파이썬 4회차

# %%
from pandas import Series, DataFrame
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
np.random.seed(0)   # .py에서 결과를 재현하려고 추가 (수업 노트북에는 없음)
df1 = DataFrame({'key' : ['b', 'b','a','c','a','a','b'], 'data1':range(7)})
print(df1)
df2 = DataFrame({'key' : ['a','b','d'], 'data2':range(3)})
print(df2)

# %%
# 열이름 : 공통키를 이용해서 merge
print(pd.merge(df1, df2, how='inner'))                     # 이름이 같은 키를 이용해서
print(pd.merge(df1, df2, on = "key"))                      # 공통키가 여러개인 경우 이름을 지정

print(pd.merge(df1, df2, left_on='key', right_on='key'))   # 열이름이 다른 경우
print(pd.merge(df1, df2, how='outer', indicator=True))     # 공통키를 기준으로 _merge 열: both / left_only / right_only)

# %% [markdown]
# ## concat

# %%
res2 = pd.concat([df1, df2], axis=1, join='inner') # 열로 병합하고 작은 행수를 중심으로
print(res2)

# %%
res2 = pd.concat([df1, df2], axis=1, sort=False)
print(res2)

# %%
x = DataFrame({'v': [1, 2]}, index=['b', 'a'])
y = DataFrame({'w': [3, 4]}, index=['c', 'a'])
print(pd.concat([x, y], axis=1, sort=False))   # b, a, c  (나온 순서 그대로)
print(pd.concat([x, y], axis=1, sort=True))   # a, b, c  (정렬)

# %% [markdown]
# ## join

# %%
data1 = {
    "name" : ["대한", "민국", "만세"],
    "age" : [50,40,30]
}
data2 = {
  "qualified" : [True, False, False]
}

df1 = pd.DataFrame(data1)
df2 = pd.DataFrame(data2)
newdf = df1.join(df2)
print(newdf)

# %% [markdown]
# ## duplicate

# %%
# 중복된 데이터 정리
data = pd.DataFrame({'k1' : ['one'] * 3 + ['two'] * 4,
                    'k2' : [1,1,2,3,3,4,4]})
print(data)
print("중복")
print(data.duplicated())
print(data.drop_duplicates())
# duplicated().sum()	    # 3	중복 행 수 (과제의 "중복 행 수: 0"이 이 코드)
# duplicated(keep='last')	# 0, 3, 5번이 True	마지막을 남기고 앞쪽을 중복으로 표시
# duplicated(keep=False)	# 2번만 False	중복된 행을 모두 True로 → 중복 그룹 전체 확인용
# drop_duplicates(['k1'])	# 0, 3번만 남음	k1 열만 보고 판단 → one·two의 첫 행

# %% [markdown]
# ## apply

# %%
frame = pd.DataFrame((np.random.randn(4,3)),columns=list(['rain', 'income', 'tax']),
                     index = ['seoul', 'daejun', 'incheon','daegu'])
print(frame)
print("absolute함수 적용\n", np.abs(frame))
print(frame.apply(np.ptp, axis = 0))
print(frame.apply(np.ptp, axis = 1))

# %%
f = lambda x: x.max() - x.min()
print("함수 객체의 열로 적용 \n", frame.apply(f, axis = 0))
print("함수 객체의 행으로 적용 \n", frame.apply(f, axis = 1))

# %%
format = lambda x: '%.2f' % x   # 주의: 내장 함수 format()을 덮어씀 → fmt 같은 이름이 안전
# (수업 처음: frame.applymap(format) → pandas 2.x FutureWarning, 3.0 AttributeError → DataFrame.map)
print(frame.map(format))      # DataFrame의 모든 값에 하나씩 적용

# %%
# series에서 모든 요소
print(frame['rain'].map(format))
print(frame['rain'].map(np.ptp))   # 값 하나씩 넣으므로 숫자 하나의 범위 = 0 → 모두 0.0 (에러 없이 틀린 결과)

# %%
print(np.ptp(frame['rain']))
print(frame['rain'].agg(np.ptp))   # Colab: FutureWarning (agg에 np 함수 전달) → 'max'-'min' 또는 np.ptp(Series) 권장
print(frame['rain'].max() - frame['rain'].min())

# %% [markdown]
# ## 문제 1

# %%
# tax 필드에 100을 곱하고 10을 더하는 계산을 해서 파생변수 (tax_a)에 생성(함수를 이용해서 적용)
fmt2 = lambda x: (x * 100) + 10
frame['tax_a'] = fmt2(frame['tax'])
#frame['tax_a'] = frame['tax'].map(fmt2) # 값 하나씩 (0.979, −0.977, …)	4번 (행 수만큼)
print(frame)

# %% [markdown]
# ## 결측치 처리 (replace)

# %%
data = Series([1.,-999.,2.,-999.,-1000.,3.])
print(data)
print("일정데이터를 nan으로 \n",data.replace(-999, np.nan))
print("변경", data.replace([-999,-1000], np.nan))
print("짝으로", data.replace([-999,-1000], [np.nan,0])) # 1:1 매핑
print(data.replace({-999:np.nan, -1000:0})) # key-data 형식

# %%
# x가 Series (열 하나)일 때: 그대로 됨
s = frame['tax']
print(s.clip(lower=s.quantile(.05), upper=s.quantile(.95)))

# (수업 중: DataFrame에 axis 없이 clip → ValueError: Must specify axis=0 or 1)
# 여기서 x는 6번 셀의 DataFrame(v 열)
# x가 DataFrame일 때: 열마다 다른 경계 → axis=1
print(x.clip(lower=x.quantile(.05), upper=x.quantile(.95), axis=1))

# %%
data = pd.Series([1, np.nan, 'hello', None])
print(data)
data.info()   # info()는 직접 출력하고 None을 돌려줌 (print로 감싸면 None이 한 줄 더 찍힘)
print(data.isnull().sum())
print(data[data.notnull()])

# %%
data = data.dropna()
print(data)

# %%
df = pd.DataFrame([[1, np.nan, 2],
                   [2, 3, 5],
                   [np.nan, 4, 6]])
print(df)

# %% [markdown]
# ## dropna

# %%
print(df.dropna())   # 행이 기준이 되어서 삭제
print(df.dropna(axis='columns'))   # 특징 손실

# %%
df[3] = np.nan
print(df)
print(df.dropna(axis='columns', how='all'))   # 모두가 nan일 때

# %% [markdown]
# ## fillna

# %%
print(df.fillna(0))

# %%
# (수업 처음: df.fillna(method='bfill', axis=1) → pandas 3.0 TypeError, 2.x FutureWarning)
# bfill은 항상 '다음 값'으로 채움: axis=1 오른쪽 값, axis=0 아래 값 / 이전 값은 ffill
print(df.bfill(axis=1))   # = fillna(method='bfill', axis=1)
print(df.bfill(axis=0))   # = fillna(method='bfill', axis=0)
print(df.bfill(axis=0).ffill(axis=0))   # 아래 값으로 채우고, 남은 마지막 행은 위 값으로
# "이전 값으로 채우기"는 ffill
# axis=1 채우기는 다른 변수의 값을 가져와

# %% [markdown]
# ## sklearn

# %%
#  sklearn
from sklearn.impute import SimpleImputer
imp = SimpleImputer(missing_values=np.nan, strategy='median')
# fit: 학습 데이터에서 열별 중앙값을 배움
imp.fit([[1,2,3],[np.nan,3,3],[7,6,3]])
X = [[np.nan,2,3],[4,np.nan,6],[10,np.nan,9]]
# transform: 새 데이터 X의 NaN을 배운 값으로 채움
print(imp.transform(X))

# %%
print(imp.statistics_)   # [4. 3. 3.] ← fit 데이터의 열별 중앙값

# %%
from sklearn.impute import KNNImputer
X = [[1,2,np.nan],[3,4,6],[np.nan,6,5],[8,8,7]]
imputer = KNNImputer(n_neighbors=2)
print(imputer.fit_transform(X))

# %% [markdown]
# ## 이상치 제거

# %%
from scipy import stats
df = pd.DataFrame({'key': [1,1,1,1,100,1,1,1,1],
                   'data1' : [1,1,1,1,1,1,1,1,200000]})
z_scores = stats.zscore(df)                       # 열마다 (x − 평균) ÷ 표준편차를 계산
print(z_scores)
abs_z_scores = np.abs(z_scores)                   # 크게 벗어난 정도만 보려고 부호를 없애기
print(abs_z_scores)
filtered_entries = (abs_z_scores < 2).all(axis=1) # 행마다 모든 열이 |z| < 2인지 검사
new_df = df[filtered_entries]                     # 불리언 마스크로 4번 행(key 100)과 8번 행(data1 200000)을 빼고
print(new_df)
print(f"{len(df)}행 → {len(new_df)}행 ({(~filtered_entries).sum()}행 제거)")   # 9행 → 7행 (2행 제거)

# %%
# (수업 처음: z <= 3*std → z 단위와 원래 단위를 섞은 비교, std≈1이라 우연히 비슷해 보임)
df = pd.DataFrame({'Data': np.random.normal(size=200)})
print(df.head())

m, s = df.Data.mean(), df.Data.std()

# 잘못된 비교: z-score(표준편차 단위) <= 3*std(원래 단위)
# print(df[np.abs((df.Data - m) / s) <= (3 * s)])

ok = df[np.abs((df.Data - m) / s) <= 3]      # z 단위끼리 비교
ok2 = df[np.abs(df.Data - m) <= 3 * s]       # 원래 단위끼리 비교
print(len(ok), len(ok2), ok.equals(ok2))     # 두 결과가 같은지 확인
print("이상치\n", df[np.abs((df.Data - m) / s) > 3])

# %%
# 백분위수(1%·99%) 절단 — 데이터와 상관없이 양 끝 약 1%씩(200개 중 4개) 항상 잘림
# (주석의 '4분위수'는 다음 셀의 IQR 규칙)
df = pd.DataFrame({'Data' : np.random.normal(size=200)})
q_low = df.iloc[:,0].quantile(0.01)
q_hi = df.iloc[:,0].quantile(0.99)
print("하한값", q_low)
print("상한값", q_hi)

df_filtered = df[(df.iloc[:,0] < q_hi) & (df.iloc[:,0] > q_low)]
print("정상데이터", len(df_filtered))
print(df_filtered.head())

# %% [markdown]
# # 문제 2

# %%
# 문제 : 이상치 데이터 4개 출력
# (수업 처음: df[~(s <= q_hi) & (s >= q_low)] → ~가 첫 괄호에만 걸려 위쪽 2개만 나옴)
s = df.iloc[:, 0]
normal = (s < q_hi) & (s >= q_low)      # 바로 앞 셀의 정상 조건 그대로
outliers = df[~normal]                  # 전체를 뒤집기
print(len(outliers))                    # 4
print(outliers)

print(outliers['Data'].min() < q_low, outliers['Data'].max() >= q_hi)    # 양쪽에서 나왔는지
print(len(df[normal]) + len(outliers) == len(df))                        # 196 + 4 == 200

# %%
# IQR 이상치 제거 (boxplot 수염과 같은 규칙) — 주의: q_hi, q_low를 덮어씀
IQR = df.iloc[:,0].quantile(0.75) - df.iloc[:,0].quantile(0.25)
q_hi = df.iloc[:,0].quantile(0.75) + 1.5 * IQR
q_low = df.iloc[:,0].quantile(0.25) - 1.5 * IQR
print("하한값", q_low)
print("상한값", q_hi)

df_filtered = df[(df.iloc[:,0] < q_hi) & (df.iloc[:,0] > q_low)]
print("정상데이터", len(df_filtered))
print(df_filtered.head())

# %%
from sklearn.datasets import load_iris
iris = load_iris()
df = pd.DataFrame(iris.data, columns = iris.feature_names)
sample = df.head()
print(sample)

# %%
# 문제 : z점수 정규화 수행 -> 역정규 (원래값 복원 )
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
z = sc.fit_transform(sample)                  # 정규화 (ndarray로 반환)
print(pd.DataFrame(z, columns=sample.columns).round(3))

print(sc.mean_)    # [4.86 3.28 1.4  0.2 ]  ← 배운 평균
print(sc.scale_)   # [0.185 0.232 0.063 1. ] ← 배운 표준편차 (0인 열은 1로)

back = sc.inverse_transform(z)                # 역정규화
print(pd.DataFrame(back, columns=sample.columns))
print(np.allclose(back, sample))              # True

# %% [markdown]
# ## robust

# %%
# robust 정규화
median = df.median()
iqr = df.quantile(0.75) - df.quantile(0.25)
robust_scaled = (df - median) / iqr
print(robust_scaled)
original = (
    robust_scaled * iqr
) + median
print(np.allclose(original, df))   # True: 원래 값 복원

# %%
from sklearn import preprocessing #전처리
df = pd.DataFrame({'Data' : np.random.normal(size=200)})
print(df.describe())
df['X_scale'] = preprocessing.scale(df[['Data']]) # z점수 정규화 (열을 지정해야 재실행해도 (200,2) 에러가 안 남)
print(df)

# %%
# 정규분포 데이터는 Data+1 <= 0인 값(약 16%)이 있어 log가 NaN → RuntimeWarning
# 로그는 양수이고 오른쪽으로 치우친 데이터에 쓰는 변환 (0 포함이면 np.log1p)
df['X_log'] = preprocessing.scale(np.log(df['Data']+1))
print('X_log 결측:', df['X_log'].isna().sum())
# +1의 의미: 0이 포함된 개수 데이터(방문 횟수 등)에서 log(0) = −∞를 피하려고 1을 더함
print(df)

# %%
from sklearn.preprocessing import PowerTransformer
pt = PowerTransformer(method='yeo-johnson')        # 기본으로 표준화까지 함
df['X_yj'] = pt.fit_transform(df[['Data']])        # NaN 없음, inverse_transform 가능

# %%
# 제곱근도 음수에서 NaN → 음수가 있으면 Yeo-Johnson(위 셀)
df['X_sqrt'] = preprocessing.scale(np.sqrt(df['Data']+1))
print('X_sqrt 결측:', df['X_sqrt'].isna().sum())
print(df)

# %%
print(df['Data'].min(), df['Data'].skew())   # 음수가 있나? 치우쳤나?
# 변환을 적용하기 전에 두 가지를 확인하는 습관

# %%
# !pip install mglearn

# %%
try:
    import mglearn
    mglearn.plots.plot_scaling()   # 원본·Standard·MinMax·Robust·Normalizer 비교 그림
    plt.show()
except ImportError:
    print('mglearn 미설치: pip install mglearn')

# %% [markdown]
# 문제 3

# %%
import numpy as np
from sklearn import preprocessing

# 학습 데이터와 새 데이터
X_train = np.array([[1., -1.,  2.],
                    [2.,  0.,  0.],
                    [0.,  1., -1.]])
X_test = np.array([[-1., 1., 0.]])

# 1) z점수 정규화: 함수 vs 클래스
print("=== StandardScaler (z점수) ===")
print("함수 scale():\n", preprocessing.scale(X_train))       # 바로 변환, 기준값 저장 안 함

std_scaler = preprocessing.StandardScaler().fit(X_train)     # fit: 열별 평균·표준편차를 배움
print("평균 mean_:", std_scaler.mean_)
print("표준편차 scale_:", std_scaler.scale_)
X_std = std_scaler.transform(X_train)                        # transform: 배운 값으로 변환
print("train 변환:\n", X_std)
print("test 변환 (train 기준):", std_scaler.transform(X_test))   # test는 transform만
X_std_back = std_scaler.inverse_transform(X_std)             # 역정규화: z * std + mean
print("역정규화 일치:", np.allclose(X_std_back, X_train))

# 2) MinMax 정규화
print("\n=== MinMaxScaler (0~1) ===")
mm_scaler = preprocessing.MinMaxScaler()
X_mm = mm_scaler.fit_transform(X_train)                      # fit + transform (train에만)
print("최솟값 data_min_:", mm_scaler.data_min_)
print("최댓값 data_max_:", mm_scaler.data_max_)
print("범위 data_range_:", mm_scaler.data_range_)            # max - min
print("train 변환:\n", X_mm)
print("test 변환 (0~1 밖 가능):", mm_scaler.transform(X_test))

# 3) MinMax 역정규화: 두 가지 방법
X_back1 = mm_scaler.inverse_transform(X_mm)                          # sklearn
X_back2 = X_mm * mm_scaler.data_range_ + mm_scaler.data_min_         # 공식 x = x' * (max - min) + min
print("역정규화:\n", X_back1)
print("inverse_transform 일치:", np.allclose(X_back1, X_train))
print("공식 일치:", np.allclose(X_back2, X_train))

# %% [markdown]
# ## 범주화

# %%
df = pd.DataFrame({'value': np.random.randint(0,100,20)})
print(df.shape)
labels = ["{0} - {1}".format(i, i+9) for i in range(0,100,10)]
print(labels)
# (수업 처음: pd.qcut(df.value, 10, labels=labels))
#  - qcut은 '개수'가 같게 나눠서 '0 - 9' 같은 값 범위 라벨과 맞지 않음
#  - 같은 값이 겹치면 ValueError: Bin edges must be unique
# → 순위로 나누는 qcut에는 순위 라벨, 값 범위 라벨은 다음 셀의 pd.cut
df['group'] = pd.qcut(df.value.rank(method='first'), 10, labels=[f'D{i}' for i in range(1, 11)])
print(df.head(20))

# %%
import seaborn as sns
# matplotlib 그룹입력이 없음 seaborn은 r의 ggplot과 같음
# (수업 처음: bins=10 → 데이터 범위(최소~최대)를 10등분해서 그룹 경계와 어긋남)
sns.displot(df, x='value', hue='group', element='step', bins=range(0, 101, 10))
plt.show()

# %%
g = sns.displot(df, x='value', hue='group', element='step',
                bins=range(0, 101, 10), height=4, aspect=1.6)
g.set(xticks=range(0, 101, 10))           # 눈금을 구간 경계에 맞춤
g.set_axis_labels('value', '개수')
plt.show()

# %%
# 레이블 숫자 = bins숫자 - 1
# 0, 10, 20, 30
labels = [f"{i} - {i+9}" for i in range(0,100,10)]
df['group'] = pd.cut(df.value, bins=range(0, 101, 10), right=False, labels=labels)
print(df.head(20))

# %%
# category 범주형 데이터 타입 지원
s = pd.Series(['a','b','c','a'], dtype='category')
print(s)

# %%
o = pd.Series(['low', 'high', 'mid'],
              dtype=pd.CategoricalDtype(['low', 'mid', 'high'], ordered=True))
print(o.sort_values())   # low, mid, high  (알파벳순 아님)
print(o > 'low')   # [False, True, True]  크기 비교 가능

# %%
df = pd.DataFrame({'A' : ['a', 'b','c','a'], "C":[10,20,30,40]})
df["B"] = df["A"].astype('category')
df.info()

# %%
# 범주별로 출력
import matplotlib.pyplot as plt
print(sns.__version__)
sns.catplot(data=df, x='B', y='C', kind='bar')   # 막대 = 범주별 평균 (a: 25)
plt.show()

# %%
ages = [20,22,25,27,21,24,37,31,61,45,41,32]
bins = [18,25,35,60,100]
cats = pd.cut(ages, bins)
print("범주화한 데이터", cats)

# %%
print("code", cats.codes) # 그룹번호
print("범주의 종류는", cats.categories) # bins 카테고리
print("범주별로 카운트 한 결과\n", cats.value_counts())   # (수업 처음: pd.value_counts(cats) → pandas 3.0에서 제거)          # Categorical의 메서드

# %% [markdown]
# ## one-hot encoding

# %%
df= pd.DataFrame({'key':['b','b','a','c','a','b','c','d'], 'data1':range(8)})
print(df)
print(pd.get_dummies(df['key']))
dummies=pd.get_dummies(df['key'], prefix='key')
print(dummies)
# [[ ]] 원본을 유지
df_with_dummy = df[['data1']].join(dummies)
print(df_with_dummy)

# %%
dummies_int = pd.get_dummies(df['key'], prefix='key', dtype=int)
print(dummies_int)
df_with_dummy_int = df[['data1']].join(dummies_int)
print(df_with_dummy_int)

# %%
import pandas as pd
# Colab: /content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/cust_mast.csv
CUST_CSV = os.environ.get("CUST_CSV", "/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/cust_mast.csv")
if not os.path.exists(CUST_CSV):
    CUST_CSV = "data/cust_mast.csv"    # 실행 폴더의 data/ (Drive와 같은 구조)
df = pd.read_csv(CUST_CSV)
print(df.shape)

# %%
print(df.head())

# %%
df_nunique = df.nunique()
print(df_nunique)

# %% [markdown]
# ## 문제 4

# %%
# 문제 : 7개 시도의 인원분포를 확인 (도수 분포표 value_count)
df['pref'] = df['pref'].astype('category')
print(df['pref'].value_counts(normalize=True) * 100)

# %%
vc = df['pref'].value_counts()
print(pd.DataFrame({'인원': vc, '비율(%)': (vc / vc.sum() * 100).round(1)}))

# %%
# matplotlib는 한글을 지원하지 않음
import matplotlib.pyplot as plt
# !apt-get update -qq                   # !apt-get 설치 명령어
# !apt-get install fonts-nanum* -qq     # 폰트 설치

import matplotlib.font_manager as fm
fe = fm.FontEntry(
    fname=r'/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
    name='NanumGothic'
)
if os.path.exists(fe.fname):
    fm.fontManager.ttflist.insert(0, fe)
plt.rcParams.update({
    'font.size': 18,
    'font.family': 'NanumGothic',
    'axes.unicode_minus': False,   # 눈금의 마이너스 기호(−)가 네모(□)로 깨지는 경우 방지
})

# %%
(df['pref'].value_counts(normalize=True) * 100).plot.bar(ylabel='구성비')
plt.show()

# %%
ratio = df['pref'].value_counts(normalize=True) * 100
ratio.index = ratio.index.str.replace('광역시', '').str.replace('특별시', '')   # 인천, 대전, 서울 …

ax = ratio.plot.bar(ylabel='구성비(%)', xlabel='시도', rot=0, figsize=(9, 4.5))
ax.bar_label(ax.containers[0], fmt='%.1f', padding=2)   # 막대와 라벨 사이 간격
ax.set_title('시도별 고객 구성비')
ax.margins(y=0.12)                                        # 위쪽 여유 12%
plt.tight_layout()
plt.show()

# %%
print(pd.crosstab(df["pref"], df["gender"]))

# %%
print(pd.crosstab(df.pref, df.gender, margins=True))   # 합계 행·열 (All)
print((pd.crosstab(df.pref, df.gender, normalize='index') * 100).round(1))   # 시도별 성비 (%)

# %%
import seaborn as sns
plt.figure(figsize=(15,4))
sns.countplot(data=df, x="gender", hue="age")   # 나이 61개가 각각 막대 → 읽기 어려움 (다음 셀에서 연령대로)
plt.show()

# %%
# pd.cut으로 연령대
df['age_group'] = pd.cut(df['age'], bins=range(10, 91, 10), right=False,
                         labels=[f'{i}대' for i in range(10, 90, 10)])

plt.figure(figsize=(10, 4))
sns.countplot(data=df, x='age_group', hue='gender')
plt.show()

# %%
print(df.groupby("pref", observed=True)["age"].count())   # (수업: observed 생략 → category groupby FutureWarning)

# %%
print(df.groupby('pref', observed=True)['age'].agg(['count', 'mean', 'median', 'min', 'max']).round(1))

# %%
sns.boxplot(data=df, x = "pref", y="age")
plt.show()

# %%
ax = sns.boxplot(data=df, x='pref', y='age', color='lightgray')
sns.stripplot(data=df, x='pref', y='age', size=2, alpha=0.3, ax=ax)
plt.show()

# %%
plot_df = df.assign(시도=df['pref'].astype(str).str.replace('광역시', '').str.replace('특별시', ''))

plt.figure(figsize=(10, 4.5))
ax = sns.boxplot(data=plot_df, x='시도', y='age', color='lightgray', showfliers=False)
sns.stripplot(data=plot_df, x='시도', y='age', size=2, alpha=0.3, jitter=0.3, ax=ax)
ax.set_ylabel('나이')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 문자열 처리

# %%
text_test = pd.Series(['sky', 'blue', 'earth', 'happy'])
print(text_test.str.upper())

# %%
print(text_test.str.lower())

# %%
print(text_test.str.len())

# %%
print(text_test.str.startswith('e'))

# %%
print(text_test.str.split('a'))

# %%
print(df['email'].str.split('@').str[1])               # 이메일 도메인 → example.com
print(df['email'].str.split('@', expand=True))         # 아이디 / 도메인 두 열로
print(df['customer_id'].str[:2])                       # ID 앞 두 글자 (IK, TS, AS …)
print(df['pref'].str.replace('광역시', ''))            # 앞 그래프에서 쓴 이름 줄이기
print(df['registration_date'].str.split(' ').str[0])   # 날짜 부분만 (2019-01-01)

# %% [markdown]
# ## 정규 표현식

# %%
import re # regular expression
# 검색시 패턴 검색
text = "에러 1122 : 레퍼런스 오류\n 에러 1033: 아그먼트 오류"
regex = re.compile("에* 1033") # 패턴을 생성 — *는 "앞 글자 0번 이상"이라 ' 1033'만 찾음
mo = regex.search(text)        # 검색
if mo != None:
  print(mo.group())

# %%
print(re.search("에러 1033", text).group())        # '에러 1033'  (그대로 쓰기)
print(re.search(r"에러 \d+", text).group())        # '에러 1122'  (첫 번째 에러 번호)
print(re.findall(r"에러 (\d+)", text))             # ['1122', '1033']  (모든 에러 번호)
print(re.findall(r"에러 (\d+)\s*:\s*(\S+)", text)) # [('1122', '레퍼런스'), ('1033', '아그먼트')]

# %%
text = "문의사항이 있으면 032-232-3245 으로 연락주시기 바랍니다. 123-222-2222"
regex = re.compile(r'(\d{3})-(\d{3}-\d{4})')

matchobj = regex.findall(text)
print(matchobj)

# %%
print(["-".join(x) for x in matchobj])

# %%
#join과 split은 서로 반대
print("032-232-3245".split("-"))   # ['032', '232', '3245']
print("-".join(['032', '232', '3245']))   # '032-232-3245'

# %%
print(re.findall(r'\d{3}-\d{3}-\d{4}', text))   # 그룹 없음 → ['032-232-3245', '123-222-2222']

# %%
print(re.findall(r'\d{3}-\d{3}-\d{4}', text))   # 그룹 없음 → ['032-232-3245', '123-222-2222']
print([m.group() for m in regex.finditer(text)])   # 그룹 유지 + 전체 문자열

# %%
s = pd.Series(['연락처 032-232-3245', '010-1234-5678 문의'])
print(s.str.extract(r'(\d{2,3})-(\d{3,4}-\d{4})'))   # 0열: 지역/식별번호, 1열: 나머지

# %%
print(s.str.extract(r'(?P<area>\d{2,3})-(?P<num>\d{3,4}-\d{4})'))   # 열 이름까지 지정
