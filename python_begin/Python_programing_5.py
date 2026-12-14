# 2026-12-14 Python 머신러닝·딥러닝 5일차 — 데이터 요약과 탐색 (Summarization & EDA)
# Drive의 Colab 노트북 05_Summarization.ipynb를 셀 단위로 옮겼어요. "# %%" 줄이 셀 하나예요.
# 노트북은 셀의 마지막 줄만 보여주므로, 값을 보여주던 줄은 print()로 감쌌어요.
# 수업 중 에러·경고가 났던 코드는 고친 코드로 넣고 원래 코드와 원인을 주석으로 남겼어요.
# Colab 전용 명령(!pip, !apt-get)은 주석, Drive 데이터는 없으면 실행 폴더의 data/에서 읽어요(DATA_DIR로 지정 가능).
#
# 흐름: accessor(.cat·.dt) → 구간화(cut·qcut)·분포(hist·KDE) → MultiIndex(xs·stack·swaplevel)
#       → groupby(agg·transform·filter)·이동평균 → Wide↔Long(melt·stack/unstack)
#       → crosstab·카이제곱 검정 → pivot·pivot_table(sales-funnel·tips) → scipy.stats(분포·신뢰구간·상관·ANOVA·회귀)
#       → 웹 표 수집(BeautifulSoup) → 311 민원 데이터 과제


# %% [markdown]
# # 20261214 직업훈련 AI파이썬 5회차

# %%
# 한글 폰트 설치·등록 → 테마 설정 (Colab 런타임을 새로 시작할 때마다 실행)
# !apt-get update -qq
# !apt-get install fonts-nanum* -qq

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

fe = fm.FontEntry(fname='/usr/share/fonts/truetype/nanum/NanumGothic.ttf', name='NanumGothic')
if os.path.exists(fe.fname):                  # .py: 폰트 파일이 있을 때만 (없으면 한글이 □로 나옴)
    fm.fontManager.ttflist.insert(0, fe)      # 1) 폰트 등록

# Drive 데이터 폴더 (없으면 실행 폴더의 data/)
DATA_DIR = os.environ.get('DATA_DIR', '/content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/')
if not os.path.isdir(DATA_DIR):
    DATA_DIR = 'data/'

# .py를 그림 창 없이(Agg) 실행하면 show()가 그림을 닫지 않아 다음 그래프가 이전 축에 겹침 → 닫아 줌 (Colab에는 필요 없음)
if plt.get_backend().lower() == 'agg':
    _show = plt.show
    plt.show = lambda *a, **k: (_show(*a, **k), plt.close('all'))

sns.set_theme(style="whitegrid", font_scale=1.4,       # 2) 테마 + 한글 설정
              rc={"font.family": "NanumGothic", "axes.unicode_minus": False})

# %%
import os
print(os.path.exists('/usr/share/fonts/truetype/nanum/NanumGothic.ttf'))   # True면 설치됨

# %%
# Accessor 객체
# to_numpy => ndarray로 변경 (행이름과 열이름이 없음)
import pandas as pd
s_cat = pd.Series(["A","B","C"], dtype = "category")
print(type(s_cat.array))     # array로 데이터를 참조
print(s_cat.array.categories)

# print(s_cat.array)        # Categorical: 값 + 범주 정보 유지
# print(s_cat.to_numpy())   # ['A' 'B' 'C'] ndarray(object): 범주 정보 없음, 인덱스 없음
# print(s_cat.cat.codes)    # 0, 1, 2: 범주 번호 (Series, 인덱스 유지)

# %%
s_dt = pd.Series(pd.to_datetime([ # 문자 -> 날짜
    "2026-01-31 09:23:10",
    "2026-03-15 14:47:05",
    "2026-12-14 05:41:00",
]))
print("연/월/요일번호:", s_dt.dt.year.tolist(), s_dt.dt.month.tolist(), s_dt.dt.dayofweek.tolist())
print("월초 여부 :", s_dt.dt.is_month_start.tolist())
s_seoul = s_dt.dt.tz_localize("Asia/Seoul")           # 그리니치 천문대를 기준
print(s_seoul)

print("요일:", s_dt.dt.day_name().tolist())           # ['Saturday', 'Sunday', 'Monday']
print("UTC:", s_seoul.dt.tz_convert("UTC").tolist())  # 서울 시각에서 9시간 빼기

# %%
dt_idx = pd.date_range("2026-01-10", periods=3, freq="ME")
print("month:", dt_idx.month.tolist())  # index에서는 dt를 사용하지 않음
print("year:", dt_idx.year.tolist())

# %%
import numpy as np
np.random.seed(42)
df = pd.DataFrame(
    {
        "Age" : np.random.randint(10,80,15),
        "income" : np.random.randint(100, 10000, 15),
        "Score" : np.random.randint(40,100,15),
        "BMI" : np.round(np.random.uniform(15,35,15),1)
    }
)
print(df)

# %%
age_bins = [0,18,34,64,120]
age_labels = ["청소년", "청년", "중년","노년"]
df["Age_Group"] = pd.cut(df["Age"], bins = age_bins, labels = age_labels, right = True)

# %%
df["income_Group"] = pd.qcut(df["income"], q=4,
                             labels=["저소득", "중저소득","중고소득","고소득"])

# %%
score_bins = [0,59,69,79,89,100]
score_labels = ["F","D","C","B","A"]
df["Grade"] = pd.cut(df["Score"],bins = score_bins, labels = score_labels, right = True)

# %%
bmi_bins = [0,18.5,24.9,29.9,100]
bmi_labels = ["저체중", "정상", "과체중", "비만"]
df["BMI_Group"] = pd.cut(df["BMI"],bins = bmi_bins, labels = bmi_labels, right = False)   # 18.5 → 정상 (right=True였다면 18.5가 저체중으로 들어감)
print(df)

# %%
plt.figure(figsize=(7,5))
plt.hist(
    df["Score"],
    bins=20
    )
plt.title("성적histo")
plt.xlabel("Score")
plt.ylabel("도수")
plt.show()

# %%
plt.figure(figsize=(7, 5))
plt.hist(df["Score"], bins=range(40, 101, 10), edgecolor='white')
plt.title("성적 히스토그램")
plt.xlabel("Score")
plt.ylabel("도수")
plt.xticks(range(40, 101, 10))
plt.show()

# %%
plt.figure(figsize=(7, 5))
sns.kdeplot(data = df, x="Score", fill=True)
plt.title("KDE Plot of Score")
plt.show()

# %%
plt.figure(figsize=(7, 5))
sns.kdeplot(data=df, x="Score", fill=True, cut=0)                # 데이터 범위(42~99)에서 곡선을 자름
sns.rugplot(data=df, x="Score", height=0.05)                     # 실제 데이터 위치를 눈금으로 표시
plt.title("KDE Plot of Score")
plt.show()

# %%
data = {'col1':[0,1,2,3,4], 'col2':[5,6,7,8,9],
        'level0':['A','A','A','B','B'],
        'level1':['X','X','Y','Y','Z'],
        'level2':['a','a','b','c','a']}
df = pd.DataFrame(data=data)
print(df)

# %%
# 계층적 인덱스
df = df.set_index(['level0', 'level1', 'level2'])
print(df)

# %%
print(df.xs(key=('A', 'X')))

# %%
print(df.loc['A'])                     # 첫 단계가 A인 행 3개 → 남은 인덱스: level1, level2
print(df.loc[('A', 'X')])              # A·X인 행 2개 → 남은 인덱스: level2
print(df.xs('a', level='level2'))      # 안쪽 단계(level2)가 a인 행만 → (A,X)×2, (B,Z)
print(df.index.names)                  # ['level0', 'level1', 'level2']

# %%
print(df.xs(('A', 'X'), drop_level=False))                  # 고른 단계도 남김 → 3단계 인덱스 그대로
print(df.xs('Y', level='level1'))                           # 가운데 단계만: level1이 Y인 행 → (A,b), (B,c)
print(df.xs(('A', 'a'), level=['level0', 'level2']))   # 떨어진 두 단계를 동시에: level0=A, level2=a

# %%
print(df.stack())
# key 데이터 형태로

# %%
print(df.swaplevel())

# %%
print(df.swaplevel(0, 2))                                   # 번호로: level0 ↔ level2
print(df.swaplevel('level0', 'level2'))                     # 이름으로 (같은 결과)
print(df.reorder_levels(['level2', 'level0', 'level1']))    # 세 단계 이상을 한 번에 원하는 순서로

# %%
print(df.droplevel(axis=0, level=0))

# %%
arrays = [['학교1', '학교1', '학교1', '학교1', '학교2', '학교2', '학교3', '학교3'],
          [  '1반',   '2반',   '1반',   '2반',   '1반',   '2반',   '1반',  '2반']]

index = pd.MultiIndex.from_arrays(arrays, names=['first', 'second'])
df = pd.DataFrame({'합격': [1, 1, 1, 1, 2, 2, 3, 3],
                   '등수': np.arange(8)},
                  index=index)
print(df)

# %%
print(df.groupby(level='first').sum())               # 학교별 합계: 학교1 합격 4 / 등수 6, 학교2 4 / 9, 학교3 6 / 13
print(df.groupby(level=['first', 'second']).sum())   # 중복된 (학교1, 1반)이 합쳐져서 6행으로
print(df.groupby(level='second').mean())             # 반별 평균 (학교 구분 없이)

# %%
grouped = df.groupby(level=0) # 학교별
print(grouped)
print(grouped.sum())   # 집계함수

# %%
print(df.groupby(level=1).sum()) # 반별

# %%
print(df.groupby(level=[0,1]).sum())

# %%
# second 범주별 (catplot 범주형 시각화)
sns.catplot(x = 'second', y = '합격', kind='bar', data=df)
plt.title("반별 합격 데이터")
plt.show()

# %%
# hue='second' 그룹별
sns.catplot(x = 'first', y = '합격', hue='second',kind='bar', data=df)
plt.title("학교별 반별 합격 데이터")
plt.show()

# %%
sns.catplot(data=df, x='first', y='합격', hue='second', kind='bar', estimator='sum', errorbar=None)
plt.title("학교별 반별 합격 데이터")
plt.show()

# %%
# 시계열 데이터
print(type(pd.date_range('10/1/1999', periods=1100)))   # DatetimeIndex (수업 처음: 이 type 객체를 index로 넘겨서 에러)

# %%
index = pd.date_range('1999-10-01', periods=1100)
ts_origin = pd.Series(np.random.normal(0.5, 2, 1100), index=index)
print(ts_origin.shape)
print(ts_origin.head())
print(ts_origin.index)

# %%
ts = ts_origin.rolling(window=100, min_periods=100).mean().dropna()
# rolling은 과거만
# min_periods=100: 값이 100개 모일 때까지는 평균을 내지 않고 NaN으로
# .dropna(): 그 NaN 99개 -> 1100 − 99 = 1001개가 남고, 첫 날짜가 100번째 날인 2000-01-08
print(ts.shape)  # 1100 -> (1001,) : 99개 사라짐
print(ts.head())
print(ts.tail())

# %%
# 인덱스 : Datetimeindex
grouped = ts.groupby(lambda x : x.year)
print(grouped.mean())

# %%
transformed = ts.groupby(lambda x : x.year) .transform(lambda x : (x - x.mean()) / x.std())
print(transformed)

# g = ts.groupby(ts.index.year)
# transformed = (ts - g.transform('mean')) / g.transform('std')

# %%
compare = pd.DataFrame({'Original' : ts_origin, "Transformed":transformed})
compare.plot()   # 원래 값(±2 흔들림)에 묻혀 변환 결과가 잘 안 보임 → 다음 셀에서 칸을 나눔
plt.show()

# %%
compare = pd.DataFrame({'Rolling(100)': ts, 'Transformed': transformed})
compare.plot(subplots=True, figsize=(10, 6))     # 위아래 두 칸으로 나눠 각자 축 범위로
plt.show()

# %%
ts = ts_origin.rolling(window=20, min_periods=20).mean().dropna()
print(ts.shape)
print(ts.head())

# %%
transformed2 = ts.groupby(lambda x : x.year) .transform(lambda x : (x - x.mean()) / x.std())
print(transformed2)

# %%
# 데이터 독립변수 / 종속변수
# 시계열 데이터 -> (자체내에 독립변수와 종속변수)
# 고주파 -> 저주파 (이동평균법): window가 클수록 더 매끄러움 (표준편차 ≈ σ/√window)
compare = pd.DataFrame({'Original' : ts_origin, "Transformed2":transformed2, "Transformed":transformed})
compare.plot()
plt.show()

# %%
pd.DataFrame({'window=100': transformed, 'window=20': transformed2}).plot(figsize=(10, 4), alpha=0.8)
plt.axhline(0, color='gray', lw=1)
plt.show()

# %%
compare[['Transformed2', 'Transformed']].plot(figsize=(10, 4), alpha=0.8)   # 변환 결과끼리만
plt.axhline(0, color='gray', lw=1)
plt.show()

compare.plot(subplots=True, figsize=(10, 7), sharex=True)                  # 세 칸으로 나눠 각자 y축
plt.show()

# %%
# 그룹별 합계가 2가 넘는 데이터만 출력
sf = pd.Series([1,1,2,3,3,3])
print(sf.groupby(sf).filter(lambda x: x.sum() > 2))

# %%
rng = np.random.RandomState(0)
df = pd.DataFrame({'key': ['1반', '2반', '3반', '1반', '2반', '3반'],
                   '국어': rng.randint(80, 100, 6),
                   '수학': rng.randint(90, 100, 6)},
                   columns = ['key', '국어', '수학'])
print(df)

# %%
# 반별로 최솟값, 중위수, 최대값을 구하기
print(df.groupby('key').min())
print(df.groupby('key').median())
print(df.groupby('key').max())

# %%
# 과목별 집계
print(df.groupby('key').agg(['min', 'median', 'max']))

# %%
print(df.groupby('key')['국어'].min())
print(df.groupby('key').agg(국어최저=('국어', 'min'), 수학최고=('수학', 'max')))

# %%
def filter_func(x):
    return x['수학'].std() > 1     # 수학 점수의 표준편차가 1점보다 큰 반만 (반 전체 단위)
print(df.groupby('key').filter(filter_func))

# %%
g = df.groupby('key')['수학']
z = (df['수학'] - g.transform('mean')) / g.transform('std')    # 반 안에서의 z점수
print(df[z.abs() <= 1])

# %%
# melt 녹이다
df = pd.DataFrame(
    {
        "dept": ["Cardio", "Cardio", "Neuro", "Neuro"],
        "stage": ["pre", "post", "pre", "post"],
        "sbp": [145.0, 130.0, 138.0, 128.0],
        "hr": [78.0, 72.0, 74.0, 70.0],
    }
)
print(df)

# %%
vc_long = (
    df["dept"]
    .value_counts()
    .reset_index(name="count")
    .melt(id_vars='dept', value_vars=["count"],var_name='metric', value_name='val')
)
print(vc_long)

# %%
summary = df.groupby('dept').agg(count=('sbp', 'size'), sbp_mean=('sbp', 'mean'), hr_mean=('hr', 'mean')).reset_index()
print(summary.melt(id_vars='dept', var_name='metric', value_name='val'))

# %%
# 2개의 범주형 변수
ct_long = (
    pd.crosstab(df["dept"], df["stage"])
    .reset_index()
    .melt(id_vars="dept", var_name="stage", value_name="n")
)
print(ct_long)

# %%
print(pd.crosstab(df['dept'], df['stage']).stack().reset_index(name='n'))

# %%
print(df.stack())
# 열 이름(stage)이 인덱스 단계가 되고, reset_index로 열로 내려와
# stack은 행 단위로 펼쳐서 진료과별로 묶인 순서

# %%
dfs = df.stack()
print(dfs.unstack())

# %%
s2 = df.set_index(['dept', 'stage']).stack()   # 숫자 열만 녹음 → dtype float64 유지
print(s2.unstack())

# %%
df=pd.DataFrame({'key1': ['영업부', '영업부', '관리부', '관리부', '영업부'],
                 'key2'   : ['남', '여', '남', '여', '남'],
                 'data1'  : np.random.randn(5),
                 'data2'  : np.random.randn(5)})
print(df)

# %%
print(df.stack())
print(df.melt())

# %%
# 부서별 합계
print(df.groupby('key1')[['data1', 'data2']].sum())

# %%
# 성별 합계
print(df.groupby('key2')[['data1', 'data2']].sum())

# %%
print(df.groupby(['key1', 'key2'])[['data1', 'data2']].sum().unstack())

# %%
print(df.groupby(['key1', 'key2'])[['data1', 'data2']].mean().unstack())

# %%
res = df.groupby(['key1', 'key2'])[['data1', 'data2']].sum().unstack()
print(res['data1'])                   # data1만: 부서 × 성별 표
print(res[('data2', '여')])           # 특정 열 하나 (Series)
print(res.xs('남', axis=1, level=1))  # 성별이 남인 열만 (data1, data2)

print(res.unstack())
print(res.stack(future_stack=True))

# %%
import seaborn as sns
flights = sns.load_dataset("flights")
print(flights.head())

# %%
flights['passengers'].groupby(flights['year']).sum().plot.bar() # 막대그래프
plt.show()

# %%
flights['passengers'].groupby(flights['month']).sum().plot() # 선그래프
plt.show()

# %%
flights.pivot(index='month', columns='year', values='passengers').plot(figsize=(10, 5), legend=False)
plt.show()

# %%
import seaborn as sns
planets = sns.load_dataset("planets")
print(planets.head())

# %%
planets_number_df = planets[['method', 'number']]
# (수업 처음: planets_number_df.plot(kind='pie', theme=..., labels=..., values=...) → plotly식 인자라 pandas에서 에러)
# pandas 파이는 Series 하나(이름=조각, 값=크기)로 → 다음 셀처럼 method별 합계를 먼저 구함

# %%
method_count = planets.groupby('method')['number'].sum().sort_values(ascending=False)
method_count.plot(kind='pie', autopct='%.1f%%', figsize=(7, 7), ylabel='')
plt.title('발견 방법별 행성 수')
plt.show()

# %%
# 상위 3개 + 나머지는 '기타'로 묶기 (작은 조각이 많으면 파이가 읽기 어려움)
# (수업 노트북에서 pie_data를 만든 셀이 지워져 있어 다시 추가)
pie_data = pd.concat([method_count.head(3), pd.Series({'기타': method_count.iloc[3:].sum()})])
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
pie_data.plot.pie(ax=axes[0], autopct='%.1f%%', ylabel='')
axes[0].set_title('발견 방법 비율 (상위 3 + 기타)')

method_count.sort_values().plot.barh(ax=axes[1])
axes[1].set_title('발견 방법별 행성 수')
axes[1].set_xlabel('number 합계')
axes[1].set_ylabel('')
plt.tight_layout()
plt.show()

# %%
print(planets.apply(pd.unique))
# planets.apply(pd.unique): 열별 고유값 목록

# %%
print(planets.nunique())
# planets.nunique(): 열별 고유값 개수

# %%
# 공전주기
print(planets.groupby('method')['orbital_period'].median())

# %%
# groupby('method').count(): 방법별·열별 결측이 아닌 값의 수   # (수업 노트북: # 없이 써서 SyntaxError → 주석 처리)
print(planets.groupby('method').count())

# %%
df = pd.DataFrame({'A' : ['일반', '일반', '특수', '예외'] * 6,
                   'B' : ['서울', '대구', '부산'] * 8,
                   'C' : ['건조', '건조', '건조', '우기', '우기', '우기'] * 4,
                   'D' : np.random.randn(24),
                   'E' : np.random.randn(24)})
print(df)

# %%
print(df.nunique())

# %%
print(df.apply(pd.unique))

# %%
print(df.iloc[:, :3].apply(pd.unique))   # 3개의 열에 대해서 범주 확인

# %%
for col in ['A', 'B', 'C']:
    print(df[col].value_counts().to_dict())
# {'일반': 12, '특수': 6, '예외': 6}
# {'서울': 8, '대구': 8, '부산': 8}
# {'건조': 12, '우기': 12}

# %%
# 운송종류, 날씨
# crisstab 디폴트가 도수
print(pd.crosstab(df.A, df.C, margins=True, normalize=True))

# %%
print(pd.crosstab(df.A, df.C, normalize='index'))

# %%
print(pd.crosstab([df['A'], df['B']], df.C, margins=True))   # 행에 두 변수 → MultiIndex 행, 계층인덱스 생성

# %%
# index, columns, values 중복이 있으면 집계함수 적용
print(pd.crosstab(df.A, df.B, df.D, aggfunc=[np.mean]))

# %%
d = {
    'Name':['영구','일구','이구','삼구','사구','오구', '영구','일구','일구','이구','삼구','사구'],
    'Exam':['중간고사','중간고사','중간고사','중간고사','중간고사','중간고사', '기말고사','기말고사','기말고사','기말고사','기말고사','기말고사'],
    'Subject':['수학','수학','수학','과학','과학','과학',  '수학','수학','수학','과학','과학','과학'],
    'Result':['Pass','Pass','Fail','Pass','Fail','Pass','Pass','Fail','Fail','Pass','Pass','Fail'],
    'Jumsu' : [ 100,80,50,70.,55,80,100,40,50,100,80,30]

}
df = pd.DataFrame(d,columns=['Name','Exam','Subject','Result','Jumsu'])
print(df)

# 저장하고 로딩하시요
os.makedirs(DATA_DIR, exist_ok=True)
df.to_csv(DATA_DIR + "jumsu.csv", index=False, header=False, encoding="UTF-8")
df = pd.read_csv(DATA_DIR + "jumsu.csv",  names=['Name','Exam','Subject','Result','Jumsu'],
                 encoding='utf-8')
print(df)

# %%
# 문제 : 과목별로 패스 여부 숫자를 확인
print(pd.crosstab(df.Subject, df.Result, margins=True))   # 개수

# %%
print((pd.crosstab(df.Subject, df.Result, normalize='index') * 100).round(1))   # 과목별 비율(%)

# %%
print(df.groupby('Subject')['Result'].value_counts().unstack())

# %%
# 문제 : 과목별로 대분류하고 시험별로 소분류된 패스 여부를 카운트하고 합계를 출력
print(pd.crosstab([df['Subject'], df['Exam']], df['Result'], margins=True))

# %%
ct = pd.crosstab([df['Subject'], df['Exam']], df['Result'])
ct['합계'] = ct.sum(axis=1)                  # 행 합계 열
print(ct.groupby(level='Subject').sum())   # 과목별 소계

# %%
df['Exam'] = pd.Categorical(df['Exam'], categories=['중간고사', '기말고사'], ordered=True)

# %%
print(pd.crosstab([df['Subject'], df['Exam']], df['Result'], margins=True))

# %%
# 문제 : 과목별로 기말고사와 중간고사의 점수 평균
# 1) crosstab: values + aggfunc
print(pd.crosstab(df['Subject'], df['Exam'], values=df['Jumsu'], aggfunc='mean').round(2))

# # 2) pivot_table: 값 집계에 더 자연스러움, 전체 평균까지
# pd.pivot_table(df, index='Subject', columns='Exam', values='Jumsu',
#                aggfunc='mean', margins=True).round(2)

# 3) groupby → unstack
print(df.groupby(['Subject', 'Exam'])['Jumsu'].mean().unstack().round(2))

# %%
# 다음 데이터의 교차표(R), 인접테이블(python)
from scipy import stats
df = pd.DataFrame({
    "성별": ["남성", "여성", "남성", "여성", "남성"],
    "만족도": ["만족", "만족", "불만족", "불만족", "만족"]
})
print(df)

# %%
ct = pd.crosstab(df['성별'], df['만족도'])
print(ct)

# %%
# 성별로 만족도 차이가 없다 : 귀무가설
# 성별로 만족도 차이가 있다 : 대립가설
chi2, p , dof, excepted = stats.chi2_contingency(ct)
print("카이제곱 통계량:", chi2) # (관측도수 - 기대도수)^2 / 기대도수 -> 카이제곱  χ² = Σ (O − E)² / E
print("p-값:", p)               # 카이제곱 분포는 자유도에 따라서 분포도가 다름
print("자유도:", dof)
print("기대치:",excepted)

# %%
# χ² = Σ (O − E)² / E
O = ct.to_numpy()                                  # 관측도수 [[2, 1], [1, 1]]
E = stats.contingency.expected_freq(O)             # 기대도수 [[1.8, 1.2], [1.2, 0.8]]
chi2_manual = ((O - E) ** 2 / E).sum()
print(chi2_manual)                                 # 0.1389

# %%
print(stats.chi2_contingency(ct, correction=False))   # 통계량 0.1389, p = 0.709

# %%
print("Fisher p-값:", stats.fisher_exact(ct).pvalue)   # 1.0

# %%
alpha = 0.05
print("귀무가설 기각" if p < alpha else "귀무가설 기각 못함 (차이가 있다고 할 근거 부족)")

# %%
# pivot
data = {
    "도시": [  "서울", "서울", "서울", "부산", "부산", "부산", "인천", "인천"   ],
    "연도": [  "2015", "2010", "2005", "2015", "2010", "2005", "2015", "2010"    ],
    "인구": [  9904312, 9631482, 9762546, 3448737, 3393191, 3512547, 2890451, 2632035  ],
    "지역": [  "수도권", "수도권", "수도권", "경상권", "경상권", "경상권", "수도권", "수도권"    ]
}
df1 = pd.DataFrame(data)
print(df1)

# %%
# pivot은 중복 x
#df1.pivot(index='도시', columns='지역', values='인구')

# %%
print(df1.pivot(index='도시', columns='연도', values='인구'))

# %%
# 1) 연도별 도시 인구: 지역 → 도시 계층으로, 연도를 열로
print(df1.pivot_table(index=['지역', '도시'], columns='연도', values='인구', aggfunc='sum', margins=True))

# %%
# 2) 지역별 연도별 합계
print(df1.pivot_table(index='지역', columns='연도', values='인구', aggfunc='sum'))

# %%
path = DATA_DIR + 'sales-funnel.xlsx'   # Colab: /content/drive/MyDrive/대전바이오융합/python/Numpy_Pandas_mldl/data/sales-funnel.xlsx
df = pd.read_excel(path)
print(df.head())

# %%
print(df['Status'].unique())

# %%
print(df.dtypes)

# %%
df['Status'] = pd.Categorical(df['Status'],
                              categories=['won', 'pending', 'presented', 'declined'], ordered=True)
df['Product'] = df['Product'].astype('category')
print(df.dtypes)

# %%
# pd.pivot_table(df, index=["Name"], columns=['Manager'], values=['Price'])
# 중복된것을 고려하지 않음
# index가 Name이라 고객사(Account 이름)별로 나왔어요. 사원은 Rep 열

# %%
# 매니저별 사원 매출 현황
print(pd.pivot_table(df, index=['Manager', 'Rep'], values='Price', aggfunc=['sum', 'count']))

# %%
print(df['Manager'].unique())

# %%
# 팀장별 제안 금액 합계
# 중복 고려
print(pd.pivot_table(df, index=['Manager'], values='Price', aggfunc=['sum']))

# %%
# pivot_table은 index, columns, values를 구분
# (수업 처음: aggfunc=['mean', 'len'] → 'len' 문자열은 에러, 함수 len 또는 'count')
print(pd.pivot_table(df, index=['Name'], columns=['Manager'], values=['Price', 'Quantity'],
               aggfunc=['mean', len], fill_value=0, margins=True))

# %%
print(pd.pivot_table(df, index=['Manager', 'Name'], values=['Price', 'Quantity'],
               aggfunc={'Price': 'sum', 'Quantity': 'sum'}, margins=True))

# %%
# index를 multi
print(pd.pivot_table(df, index=['Manager', 'Rep'], values=['Price'],
               aggfunc=['sum']))

# %%
res = pd.pivot_table(df, index=['Manager', 'Rep'], values='Price', aggfunc='sum')
print(res.loc['Fred Anderson'])   # Fred 팀 사원만
print(res.groupby(level='Manager').sum())   # 팀장별 소계 (235,000 / 287,000)
print(res.sort_values('Price', ascending=False))   # 사원 매출 순위
print(res['Price'].unstack())   # 팀장 × 사원 표 (NaN이 많아짐 → 계층 관계라서)

# %%
# index, values 둘다 multi , null 고려
print(pd.pivot_table(df, index=['Manager', 'Rep'], columns=['Product'], values=['Price', 'Quantity'],
               aggfunc=['mean', len], fill_value=0, margins=True, observed=True))

# %%
mean_tbl = pd.pivot_table(df, index=['Manager', 'Rep'], columns='Product', values='Price',
                          aggfunc='mean', observed=True)              # 거래 없는 칸 = NaN
cnt_tbl  = pd.pivot_table(df, index=['Manager', 'Rep'], columns='Product', values='Price',
                          aggfunc='count', fill_value=0, observed=True)  # 건수만 0으로 채움

# %%
print(mean_tbl)

# %%
print(cnt_tbl)

# %%
table = pd.pivot_table(df, index=['Manager', 'Status'], columns=['Product'], values=['Price', 'Quantity'],
               aggfunc={'Quantity':len, "Price":["sum", "mean"]}, fill_value=0, observed=False)
# (수업 중: 여기에 margins=True → dict 안에 리스트 aggfunc와 같이 쓰면 'The name None occurs multiple times' 에러)
print(table)

# %%
print(table.query("Manager == ['Debra Henley']"))

# %%
print(table.query("Status == ['pending','won']"))   # 인덱스 단계 이름(Status)으로도 query 가능

# %%
cpu_sales_sum = table[("Price", "sum", "CPU")]
cpu_sales_by_mgr = cpu_sales_sum.groupby(level="Manager").sum()

# %%
plt.figure(figsize=(12,8))
sns.heatmap(table['Quantity'], annot=True, cmap='YlGnBu')
plt.title("매니저,상태, 상품별 갯수")
plt.show()

# %%
status_tbl = pd.pivot_table(df, index=['Manager', 'Status'], columns='Product', values='Quantity',
                            aggfunc='count', fill_value=0, observed=False)
plt.figure(figsize=(8, 6))
sns.heatmap(status_tbl, annot=True, cmap='YlGnBu', fmt='d')
plt.title('매니저·상태·상품별 거래 건수')
plt.show()

# %%
ax = cpu_sales_by_mgr.plot(kind = "bar", color="skyblue", figsize=(6,4))
ax.set_title("Manager별 CPU 판매액 합계", fontsize=14)
ax.set_xlabel("Manager")
ax.set_ylabel("CPU Sales (SUM)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# %%
ax = cpu_sales_by_mgr.plot(kind='bar', color='skyblue', figsize=(6, 4))
ax.set_title('Manager별 CPU 제안 금액 합계', fontsize=14)
ax.set_xlabel('')
ax.set_ylabel('금액')
ax.bar_label(ax.containers[0], fmt='{:,.0f}')      # 막대 위에 205,000 / 260,000
ax.yaxis.set_major_formatter('{x:,.0f}')           # 1e5 대신 천 단위 쉼표
ax.margins(y=0.12)                                 # 값 라벨이 들어갈 위쪽 여백
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# %%
sns.barplot(x = "Manager", y = "Price", hue="Status", data=df)
plt.title("매니저별 상태별 평균가격")
plt.show()

# %%
ax = sns.barplot(data=df, x='Manager', y='Price', hue='Status', errorbar=None, estimator='sum')
sns.stripplot(data=df, x='Manager', y='Price', hue='Status', dodge=True,
              palette='dark:black', size=5, legend=False, ax=ax)
# (수업: stripplot에 hue와 color='black'을 같이 → seaborn FutureWarning, palette='dark:black'이 같은 효과)
plt.title('매니저별 상태별 제안 금액 합계 (점: 개별 거래)')
plt.show()

# %%
plt.figure(figsize=(6,6))
sns.boxplot(data=df, x="Manager", y="Price")
plt.title("매니저 별 판매 가격 분포", fontsize=14)
plt.xlabel("Manager")
plt.ylabel("Price")
plt.tight_layout()
plt.show()

# %%
ax = sns.boxplot(data=df, x='Manager', y='Price', color='lightgray', showfliers=False)
sns.stripplot(data=df, x='Manager', y='Price', hue='Status', size=7, ax=ax)
plt.show()

# %%
tips = sns.load_dataset("tips")
print(tips.tail())

# %%
tips['tip_pct'] = tips['tip'] / tips['total_bill'] * 100
print(tips.head())

# %%
print(tips.dtypes)

# %%
# 남녀 간에 담배피는 경우와 팁과 관련이 있는지 확인
print(tips.groupby(["sex", "smoker"], observed=True)[["tip"]].agg(lambda x : x.max() - x.min()))

# %%
print(tips.groupby(['sex', 'smoker'], observed=True)['tip'].agg(['count', 'mean', 'median', 'min', 'max']))

# %%
tips['tip_pct'] = tips['tip'] / tips['total_bill'] * 100
print(tips.groupby(['sex', 'smoker'], observed=True)['tip_pct'].agg(['mean', 'median']))

# %%
pivot_table = tips.pivot_table(index=['sex'], columns=['smoker'], values = 'tip',
                               aggfunc='mean',   # (수업: np.mean → pandas 2.x FutureWarning, 문자열 'mean' 권장)
                               margins=False, fill_value=0)
print(pivot_table)

# %%
tip_pivot = tips.pivot_table(index='sex', columns='smoker', values='tip',
                             aggfunc='mean', observed=True)
print(tip_pivot.round(2))

# %%
# 각행의 값을 열의 합계의 비율로 나누어 주면 기대치
# 문제 : 팁의 비율이 요일과 점심/저녁여부, 인원수에 따라 어떤 영향을 받는지 확인
# 유의미한 차이가 있는지 카이제곱 분석 실행
from scipy import stats

# 1) 팁 비율 → 범주
tips['tip_pct'] = tips['tip'] / tips['total_bill'] * 100
tips['tip_level'] = pd.cut(tips['tip_pct'], bins=[0, 12, 18, 100], right=False,
                           labels=['낮음(<12%)', '보통(12~18%)', '높음(18%+)'])

# 2) 인원수는 1·5·6명이 4~5건뿐 → 묶어서 칸마다 표본 확보
tips['size_grp'] = pd.cut(tips['size'], bins=[0, 2, 3, 10], labels=['1~2명', '3명', '4명+'])

# 3) 변수마다 교차표 + 카이제곱 검정
for col in ['day', 'time', 'size_grp']:
    ct = pd.crosstab(tips[col], tips['tip_level'])
    r = stats.chi2_contingency(ct)
    print(f"[{col}]")
    print((pd.crosstab(tips[col], tips['tip_level'], normalize='index') * 100).round(1))
    print(f"카이제곱 {r.statistic:.2f}, p-값 {r.pvalue:.4f}, 자유도 {r.dof}, "
          f"기대도수 5 미만 칸 {(r.expected_freq < 5).sum()}개\n")

# %%
from scipy import stats

tips['tip_pct'] = tips['tip'] / tips['total_bill'] * 100
tips['tip_level'] = pd.cut(tips['tip_pct'], bins=[0, 12, 18, 100], right=False,
                           labels=['낮음(<12%)', '보통(12~18%)', '높음(18%+)'])
tips['size_grp'] = pd.cut(tips['size'], bins=[0, 2, 3, 10], labels=['1~2명', '3명', '4명+'])

for col in ['day', 'time', 'size_grp']:
    table = tips.pivot_table(index=col, columns='tip_level', values='tip',
                             aggfunc='count', fill_value=0, observed=True)
    r = stats.chi2_contingency(table)
    print(f"[{col}] 카이제곱 {r.statistic:.2f}, p-값 {r.pvalue:.4f}")
    print(table, '\n')

# %%
print(tips.pivot_table(index=['time', 'size_grp'], columns='tip_level', values='tip',
                 aggfunc='count', fill_value=0, observed=True))

# %%
print(tips.pivot_table(index='day', columns='time', values='tip_pct',
                 aggfunc=['mean', 'count'], observed=True).round(1))

# %%
print(tips.pivot_table(index='size_grp', columns='time', values='tip_pct', aggfunc='median', observed=True).round(1))

# %%
ct = pd.crosstab(tips['time'], tips['tip_level'])
row = ct.sum(axis=1)                 # 행 합계: Lunch 68, Dinner 176
col = ct.sum(axis=0)                 # 열 합계: 낮음 47, 보통 119, 높음 78
N = ct.values.sum()                  # 전체 244

expected = pd.DataFrame(np.outer(row, col / N), index=ct.index, columns=ct.columns)
print(expected.round(2))

# %%
chi2 = ((ct - expected) ** 2 / expected).sum().sum()     # 6.637 (scipy와 같음)
print(chi2)

# %%
# 정리문제
# 1. 흡연자의 비율
# 2. 요일별 평균 팁
# 3. Dinner, Lunch 중 어느쪽이 매출이 더 큰지 확인
# 4. 매출액에 대해서 tip 비융를 계산
# 5. 성별과 흡엽 여부의 교차표를 작성
print(tips.head())

# %%
# 1. 흡연자의 비율
print((tips['smoker'].value_counts(normalize=True) * 100).round(1), '\n')

# %%
# 2. 요일별 평균 팁
print(tips.groupby('day', observed=True)['tip'].mean().round(2), '\n')

# %%
# 3. Dinner, Lunch 중 어느쪽이 매출이 더 큰지 확인
print(tips.groupby('time', observed=True)['total_bill'].agg(['sum', 'mean', 'count']).round(2), '\n')

# %%
# 4. 매출액에 대해서 tip 비융를 계산
print(tips['tip_pct'].describe().round(2))
print(round(tips['tip'].sum() / tips['total_bill'].sum() * 100, 2))

# %%
# 5. 성별과 흡엽 여부의 교차표를 작성
print(pd.crosstab(tips['sex'], tips['smoker'], margins=True))

# %%
# 6. 어떤 요일(day(의 매출(total_bill)이 가장 높은지
print(tips.groupby("day", observed=True)["total_bill"].sum().sort_values(ascending=False))

# %%
# iris 통계
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from scipy import stats
iris = load_iris()
df = pd.DataFrame(
    iris.data,
    columns=["sepal_length", "sepal_width", "petal_length", "petal_width"]
)
df["species"] = pd.Categorical.from_codes(
    iris.target,
    iris.target_names
)
print(df.head())

# %%
x = df["sepal_length"]
print("평균: ", x.mean())
print("분산: ", x.var())
print("표준편차: ", x.std())
print("왜도: ", stats.skew(x))
print("첨도: ", stats.kurtosis(x))
print("표준오차 SEM: ", stats.sem(x))
print("변동계수: ", stats.variation(x))
print("scipy describe: ", stats.describe(x))

# %%
# R : 확률밀도함수(dnorm-pdf), 누적확률(pnor-cdf), 분위수(확률:qnorm-ppf), rnorm(랜덤수 발생-rvs)

# %%
mu, sigma = stats.norm.fit(x) # 정규분포
print("\n추정 평균:", mu)
print("추정 표준편차:",sigma)

# %%
value = 6.0 # 확률변수의 값 (pdf가 돌려주는 것이 그 점의 밀도 높이)
pdf_value = stats.norm.pdf(value, loc=mu, scale=sigma)
print("\nPDF", pdf_value)

# %%
# 누적확률
cdf_value = stats.norm.cdf(value, loc=mu, scale=sigma)
print("CDF P(X <= 6.0):", cdf_value)

# %%
sf_value = stats.norm.sf(value, loc=mu, scale=sigma)
print("SF = 0.425: 6.0 cm보다 클 확률", sf_value)

# %%
# ppf에는 값이 아니라 확률(0~1)을 넣음 (수업 중: ppf(6.0) → nan)
q_95 = stats.norm.ppf(0.95, loc=mu, scale=sigma)
print("95% 분위수:", q_95)      # 7.2008

# %%
sample = stats.norm.rvs(loc=mu, scale=sigma, size=10, random_state=42)
print("정규분포 난수", sample)

# %%
n = len(x)
sem = stats.sem(x)
ci_95 = stats.t.interval(
    confidence=0.95,
    df=n-1,
    loc=x.mean(),
    scale=sem
)
print("\n95% 신뢰구간:", ci_95)

# %%
corr, pvalue = stats.pearsonr(df["petal_length"], df["petal_width"])

print("Petal Length 와 Petal Width 상관분석")
print("상관계수:", corr)
print("p-value", pvalue)

# %%
r = stats.pearsonr(df['petal_length'], df['petal_width'])
print(r.confidence_interval(0.95))   # 0.949 ~ 0.973

# %%
sns.scatterplot(data=df, x='sepal_length', y='sepal_width', hue='species')
plt.show()

# %%
# ANOVA test
setosa = df[df["species"] == "setosa"]["petal_length"]
versicolor = df[df["species"] == "versicolor"]["petal_length"]
virginica = df[df["species"] == "virginica"]["petal_length"]

f_stat, pvalue = stats.f_oneway(setosa, versicolor, virginica)
print("ANOVA 결과")
print("F-statistic:", f_stat)
print("p-value", pvalue)

# %%
groups = [g['petal_length'] for _, g in df.groupby('species', observed=True)]
print(stats.f_oneway(*groups))

# %%
x = df["petal_length"]
y = df["petal_width"]

result = stats.linregress(x, y)
print("slope:", result.slope)
print("intercept:", result.intercept)
print("rvalue:", result.rvalue)
print("pvalue:", result.pvalue)
print("stderr:", result.stderr)

# %%
sns.regplot(data=df, x='petal_length', y='petal_width', scatter_kws={'s': 15})   # 전체 직선 + 95% 신뢰대
sns.lmplot(data=df, x='petal_length', y='petal_width', hue='species')           # 품종별 직선
plt.show()

# %%
#!pip install BeautifulSoup4

# %%
import pandas as pd
from bs4 import BeautifulSoup
import requests
class HTMLParser:
    def parse_url(self, url):
        response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
        response.raise_for_status()
        response.encoding = response.apparent_encoding
        soup = BeautifulSoup(response.text, "html.parser")
        results = []
        for table in soup.find_all('table'):
            name = table.get('summary') or table.get('id')
            try:
                results.append((name, self.parse_html_table(table)))
            except Exception as e:
                print(f"[건너뜀] {name}: {e}")      # 한 표가 실패해도 나머지는 계속
        return results
    def parse_html_table(self, table):
        n_columns = 0
        n_rows=0
        column_names = []
        for row in table.find_all('tr'):
            td_tags = row.find_all('td')
            if len(td_tags) > 0:
                n_rows+=1
                if n_columns == 0:
                    n_columns = len(td_tags)
            th_tags = row.find_all('th')
            if len(th_tags) > 0 and len(column_names) == 0:
                for th in th_tags:
                    column_names.append(th.get_text())
        if len(column_names) > 0 and len(column_names) != n_columns:
            raise Exception("컬럼 타이틀이 컬럼 숫자와 맞지 않는다. ")
        columns = column_names if len(column_names) > 0 else range(0,n_columns)
        df = pd.DataFrame(columns = columns,index= range(0,n_rows))
        row_marker = 0
        for row in table.find_all('tr'):
            column_marker = 0
            columns = row.find_all('td')
            for column in columns:
                re_text=column.get_text().replace("\n",'')
                re_text=re_text.replace("\t",'')
                re_text=re_text.replace("\r",'')
                df.iloc[row_marker,column_marker] = re_text
                column_marker += 1
            if len(columns) > 0:
                row_marker += 1
        for col in df:
            try:
                df[col] = df[col].str.replace(',', '').astype(float)
            except (ValueError, AttributeError):
                pass
        return df

# %%
url = 'https://www.koreabaseball.com/Record/TeamRank/TeamRankDaily.aspx'
parser = HTMLParser()
try:
    tables = parser.parse_url(url)
except Exception as e:          # .py: 네트워크가 없거나 막히면 건너뜀
    print('[KBO 수집 건너뜀]', type(e).__name__, e)
    tables = []
for name, t in tables:
    print(name, t.shape)

rank = next((t for name, t in tables if name and '순위' in name), None)
print(rank)

# %%
try:
    from IPython.display import display
except ImportError:
    display = print
if tables:
    url = 'https://www.koreabaseball.com/Record/TeamRank/TeamRankDaily.aspx'
    print(url)
    hp = HTMLParser()
    tables = hp.parse_url(url)   # (첫 셀과 같은 요청)

    name, df = tables[0]   # (수업: id, df → 내장 함수 id를 덮어씀)
    print(df.dtypes)
    display(df.style.hide(axis='index').format({
        '승률': '{:.3f}',
        '게임차': '{:.1f}'
    }))

# %%
if tables:
    # 데이터 자체를 정수로 바꾸기
    int_cols = ['순위', '경기', '승', '패', '무']
    df[int_cols] = df[int_cols].astype(int)
    display(df.style.hide(axis='index').format({'승률': '{:.3f}', '게임차': '{:.1f}'}))

# %%
import pandas as pd
df = pd.read_csv(DATA_DIR + "services.csv", dtype={'Incident Zip': 'string'})   # 우편번호 열이 숫자·문자 섞여 DtypeWarning → 문자열로 지정
print(df.head())

# %%
df.info(memory_usage='deep')

# %%
print(df.isna().sum())

# %%
print(df.nunique())

# %%
# 311 서비스에서 불평
# complaint type
# 자치구별로 Borough
# 문제1 : 불평의 종류(중복되지않는)와 불평의 종류별 개수를 출력
# 문제2 : 불평의 상위 10개를 출력 (sort_values)
# 문제3 : 불평의 상위 10개를 bar형태로 출력
# 문제4 : 거주지별 불평의 갯수
# 문제5 : 거주지와 불평의 크로스 테이블을 생성
# 문제6 : 불평의 종류별로 카운트한 내용을 kde로 출력 (seaborn)
# 문제7 : 소음불평(Noise-Street/Sidewalk)이 많은 지역을 확인
# 문제8 : 소음불평이 전체 불평에서 차지하는 비율 출력

# %%
# 문제1 : 불평의 종류(중복되지않는)와 불평의 종류별 개수를 출력
import numpy as np
complaints = df['Complaint Type']

# 문제1: 불평의 종류(중복 없이)와 종류별 개수
print("불평 종류 수:", complaints.nunique())
print(complaints.unique()[:10])                 # 고유값 일부
counts = complaints.value_counts()
print(counts)

# %%
# 문제2 : 불평의 상위 10개를 출력 (sort_values)
top10 = counts.sort_values(ascending=False).head(10)
print(top10)

# %%
# 문제3 : 불평의 상위 10개를 bar형태로 출력
ax = top10.sort_values().plot.barh(figsize=(8, 5), color='skyblue')
ax.bar_label(ax.containers[0], fmt='{:,.0f}')
ax.set_title('불평 상위 10개'); ax.set_xlabel('건수'); ax.set_ylabel('')
plt.tight_layout(); plt.show()

# %%
# 문제4 : 거주지별 불평의 갯수
print(df['Borough'].value_counts())

# %%
# 문제5 : 거주지와 불평의 크로스 테이블을 생성
print(pd.crosstab(complaints, df['Borough']).loc[top10.index])   # 상위 10개만

# %%
# 문제6 : 불평의 종류별로 카운트한 내용을 kde로 출력 (seaborn)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.kdeplot(x=counts.values, fill=True, cut=0, ax=axes[0])
axes[0].set_title('불평 종류별 건수 분포'); axes[0].set_xlabel('건수')
sns.kdeplot(x=np.log10(counts.values), fill=True, ax=axes[1])
axes[1].set_title('불평 종류별 건수 분포 (log10)'); axes[1].set_xlabel('log10(건수)')
plt.tight_layout(); plt.show()

# %%
# 문제7 : 소음불평(Noise-Street/Sidewalk)이 많은 지역을 확인
noise = df[complaints == 'Noise - Street/Sidewalk']
print(noise['Borough'].value_counts())

# %%
# 문제8 : 소음불평이 전체 불평에서 차지하는 비율 출력
ratio = (complaints == 'Noise - Street/Sidewalk').mean() * 100
print(f"Noise - Street/Sidewalk 비율: {ratio:.2f}%")
all_noise = complaints.str.contains('Noise', case=False)
print(f"소음 관련 전체 비율: {all_noise.mean() * 100:.2f}% ({all_noise.sum():,}건)")
