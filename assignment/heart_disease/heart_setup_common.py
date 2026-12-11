# 2026-12-10 과제 · 3-1차 프로젝트 공통 초기 세팅: UCI Heart Disease (Cleveland)
# Drive의 Colab 노트북 heart_setup_colab.ipynb에서 팀 공통 부분(0. 환경, 1. 로딩, 2. 결측·DuckDB, 3. 공통 탐색 함수, 5. 저장)만 옮겼어요.
# "4. 파트별 작업 공간"은 팀원별 작업이라 넣지 않았고, 파트별 분석은 heart_full_analysis.py(합본)에 정리돼 있어요.


# %% [markdown]
# # 3-1차 프로젝트: UCI Heart Disease (Cleveland) 공통 초기 세팅
#
# **모든 팀원이 이 노트북을 위에서부터 순서대로 먼저 실행합니다.** (`런타임 > 모두 실행`)
#
# | 섹션 | 내용 |
# |---|---|
# | 0 | 패키지 설치, 한글 폰트, import |
# | 1 | 데이터 다운로드 → 원본 로딩(`df_raw`) → 정제 로딩(`df`) |
# | 2 | 결측치 확인, DuckDB 등록 |
# | 3 | 공통 탐색 함수 (`explore`, `plot_cols`) |
# | 4 | 파트별 작업 공간 (1번 ~ 5번) |
#
# **역할 배분**
#
# | 파트 | 담당 | 변수 |
# |---|---|---|
# | 1번 | 총괄 | 로딩, `info()` 해석, 결측 `?` 처리, 최종 종합표 |
# | 2번 | 인구·증상 | `age`, `sex`, `cp`, `exang` |
# | 3번 | 혈압·혈액 | `trestbps`, `chol`, `fbs` |
# | 4번 | 심전도·운동부하 | `restecg`, `thalach`, `oldpeak`, `slope` |
# | 5번 | 영상·타깃 | `ca`, `thal`, `num` |
#
# > 세팅 셀(섹션 0~3)은 수정하지 말고, 본인 파트 섹션에서만 작업해 주세요.

# %% [markdown]
# ## 0. 환경 세팅

# %%
# 0-1. 패키지 설치 + 한글 폰트 설치 (코랩에서만 실행됨)
import sys
IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB:
    # !pip -q install duckdb
    # !apt-get -qq install -y fonts-nanum > /dev/null
    print('설치 완료')
else:
    print('코랩이 아닌 환경: 설치 단계 건너뜀 (numpy, pandas, matplotlib, duckdb가 필요합니다)')

# %%
# 0-2. import + 한글 폰트 + 출력 옵션
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import duckdb

# 한글 폰트 등록 (런타임 재시작 없이 바로 적용)
FONT_PATH = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
if os.path.exists(FONT_PATH):
    fm.fontManager.addfont(FONT_PATH)
    plt.rc('font', family='NanumGothic')
else:
    print('나눔고딕을 찾지 못했습니다. 그래프의 한글이 깨질 수 있어요.')
plt.rc('axes', unicode_minus=False)   # 마이너스 기호 깨짐 방지

# pandas 출력 옵션
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', '{:.2f}'.format)

print('numpy', np.__version__, '| pandas', pd.__version__,
      '| matplotlib', mpl.__version__, '| duckdb', duckdb.__version__)

# %%
# 0-3. 한글 폰트 확인용 그래프 (한글이 네모로 나오면 0-1, 0-2를 다시 실행)
plt.figure(figsize=(4, 2))
plt.plot([-1, 0, 1], [1, 0, 1])
plt.title('한글 폰트 테스트: 심장질환 데이터')
plt.show()

# %% [markdown]
# ## 1. 데이터 로딩
#
# - 원본 파일: `processed.cleveland.data` (헤더 없음, 쉼표 구분, 결측치는 `?`로 표기)
# - 원본 그대로 읽은 `df_raw`와, 결측을 NaN으로 바꾸고 dtype을 정리한 `df` 두 개를 만듭니다.

# %%
# 1-1. 데이터 다운로드
import urllib.request, zipfile, io

DATA_DIR = 'data'
DATA_PATH = os.path.join(DATA_DIR, 'processed.cleveland.data')
os.makedirs(DATA_DIR, exist_ok=True)

URL_FILE = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
URL_ZIP  = 'https://archive.ics.uci.edu/static/public/45/heart+disease.zip'

def download_data():
    if os.path.exists(DATA_PATH):
        print('이미 파일이 있습니다:', DATA_PATH)
        return
    try:                                   # 방법 1: 파일 직접 다운로드
        urllib.request.urlretrieve(URL_FILE, DATA_PATH)
        print('다운로드 완료 (직접 링크)')
        return
    except Exception as e:
        print('직접 링크 실패:', e)
    try:                                   # 방법 2: UCI zip에서 꺼내기
        with urllib.request.urlopen(URL_ZIP) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        with open(DATA_PATH, 'wb') as f:
            f.write(z.read('processed.cleveland.data'))
        print('다운로드 완료 (zip)')
        return
    except Exception as e:
        print('zip 다운로드 실패:', e)
    if IN_COLAB:                           # 방법 3: 직접 업로드
        from google.colab import files
        print('processed.cleveland.data 파일을 직접 업로드해 주세요.')
        up = files.upload()
        name = list(up.keys())[0]
        with open(DATA_PATH, 'wb') as f:
            f.write(up[name])
    else:
        raise FileNotFoundError(f'{DATA_PATH} 에 파일을 직접 넣어 주세요.')

download_data()
print('파일 크기:', os.path.getsize(DATA_PATH), 'bytes')

# %%
# 1-2. 파일 첫 5줄을 그대로 확인 (헤더가 없고, 정수도 63.0처럼 소수로 저장돼 있음)
with open(DATA_PATH) as f:
    for _ in range(5):
        print(f.readline().rstrip())

# %%
# 1-3. 14개 컬럼 이름 (UCI 문서 기준 순서)
COLUMNS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']

# 파트별 담당 변수
PARTS = {
    '2번_인구증상':     ['age', 'sex', 'cp', 'exang'],
    '3번_혈압혈액':     ['trestbps', 'chol', 'fbs'],
    '4번_심전도운동부하': ['restecg', 'thalach', 'oldpeak', 'slope'],
    '5번_영상타깃':     ['ca', 'thal', 'num'],
}
assert sorted(sum(PARTS.values(), [])) == sorted(COLUMNS[:])  # 14개 모두 배분됐는지 확인

# %%
# 1-4. 원본 그대로 로딩 (결측 '?' 처리 전) → 1번 파트의 info() 비교용
df_raw = pd.read_csv(DATA_PATH, header=None, names=COLUMNS)
print(df_raw.shape)
df_raw.info()

# %%
# 1-5. '?'가 들어 있는 컬럼과 개수 확인
q_count = (df_raw.astype(str) == '?').sum()
print(q_count[q_count > 0])

# %%
# 1-6. 정제 로딩: '?' → NaN, 기본 dtype 정리
df = pd.read_csv(DATA_PATH, header=None, names=COLUMNS, na_values='?')

# 결측이 없고 값이 모두 정수인 컬럼은 int64로 변환 (예: 63.0 → 63)
for col in df.columns:
    s = df[col]
    if s.notna().all() and np.allclose(s, s.round()):
        df[col] = s.astype('int64')
# 결측이 있는 컬럼(ca, thal)은 NaN 때문에 float64로 남습니다.
# 필요하면 df[col].astype('Int64') (대문자 I, 결측 허용 정수)로 바꿀 수 있어요.

print(df.shape)
df.info()

# %%
# 1-7. 원본 vs 정제 dtype 비교표
print(pd.DataFrame({'df_raw': df_raw.dtypes.astype(str), 'df': df.dtypes.astype(str),
              '결측수': df.isna().sum(), '고유값수': df.nunique()}))

# %%
print(df.head())

# %% [markdown]
# ## 2. 결측치 확인 · DuckDB 등록

# %%
# 2-1. 결측치 요약
na = df.isna().sum()
print('결측 있는 컬럼:')
print(na[na > 0])
print('\n결측이 하나라도 있는 행:')
print(df[df.isna().any(axis=1)])

# %%
# 2-2. DuckDB에 DataFrame을 'heart' 테이블로 등록 → SQL로 조회 가능
con = duckdb.connect()          # 메모리 DB
con.register('heart', df)

def sql(q):
    """SQL 결과를 DataFrame으로 반환"""
    return con.execute(q).df()

print(sql('SELECT COUNT(*) AS 전체행, COUNT(ca) AS ca_비결측, COUNT(thal) AS thal_비결측 FROM heart'))

# %%
# 2-3. DuckDB 예시: 테이블 구조 확인
print(sql('DESCRIBE heart'))

# %% [markdown]
# ## 3. 공통 탐색 함수
# 모든 파트가 같은 형식으로 출력하도록 함수를 공통으로 씁니다.

# %%
def explore(cols, max_unique=10):
    """변수별 dtype, 결측, 값 범위, describe(), value_counts()를 한 번에 출력"""
    for col in cols:
        s = df[col]
        print('=' * 60)
        print(f'[{col}]  dtype={s.dtype}  결측={s.isna().sum()}  고유값={s.nunique()}  '
              f'범위=({s.min()} ~ {s.max()})')
        print('-' * 60)
        print(s.describe().to_string())
        if s.nunique() <= max_unique:          # 값 종류가 적으면 value_counts도 출력
            print('-' * 60)
            print('value_counts (결측 포함):')
            print(s.value_counts(dropna=False).sort_index().to_string())
    print('=' * 60)


def plot_cols(cols, max_unique=10):
    """값 종류가 적으면 막대그래프, 많으면 히스토그램"""
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3))
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols):
        s = df[col]
        if s.nunique() <= max_unique:
            s.value_counts(dropna=False).sort_index().plot.bar(ax=ax, color='steelblue')
            ax.set_ylabel('빈도')
        else:
            ax.hist(s.dropna(), bins=20, color='steelblue', edgecolor='white')
            ax.set_ylabel('빈도')
        ax.set_title(col)
    plt.tight_layout()
    plt.show()

print('explore(), plot_cols(), sql() 준비 완료')

# %% [markdown]
# ## 5. 최종 취합 (1번)
#
# ### int64로 저장됐지만 실제로는 범주형·순서형인 변수 종합표
#
# | 변수 | 저장 dtype | 실제 타입 | 근거 (코드 의미) | 담당 |
# |---|---|---|---|---|
# |  |  |  |  |  |

# %%
# 정제 데이터 저장 (다른 노트북에서 재사용할 때)
df.to_csv('heart_cleveland_clean.csv', index=False)
print('저장 완료: heart_cleveland_clean.csv')
