# 2026-12-10 과제 · 3-1차 프로젝트 전체 분석(합본): UCI Heart Disease, Cleveland 303명
# Drive의 Colab 노트북 heart_full_analysis.ipynb를 .py로 옮겼어요. "# %%" 줄이 셀 하나이고,
# 마크다운 해석 셀은 주석으로 넣었어요. 노트북의 표 출력(display, Styler)은 print로 바꿨어요.
# 실행: 같은 폴더의 data/processed.cleveland.data 를 쓰고, 없으면 UCI에서 내려받아요.


# %% [markdown]
# # 3-1차 프로젝트 전체 분석(합본 및 정리): UCI Heart Disease, Cleveland 303명
#
# **목적:** 과제 4단계를 14개 변수 전체에 대해 한 번에 수행한 기준 분석입니다. 파트별 결과와 비교·검증하는 용도로 씁니다.
#
# | 과제 단계 | 노트북 섹션 |
# |---|---|
# | ① 임상 변수명의 실제 의미 정리 | 2. 변수 사전 |
# | ② dtype·값 범위·단위 대조 | 3. 포맷·단위 검증 |
# | ③ `info()`, `describe()`, `value_counts()` 출력 한 줄 해석 | 1, 4. 기술통계 해석 |
# | ④ int64로 저장된 범주형·순서형 코드 구분 | 6. 종합표 |
# | (근거 보강) 질환군 vs 정상군 비교 | 5. `groupby`·교차표 |
# | 결론 | 7. 핵심 발견 |
#
# - 기준 데이터: `processed.cleveland.data` (UCI 공식 파일), 변수 정의는 `heart-disease.names` 기준
# - 변수명·함수(`df_raw`, `df`, `explore()`, DuckDB `heart` 테이블)는 공통 세팅 노트북과 같습니다.
# - 타깃 이진화: `target = (num > 0)`, 즉 0 = 정상, 1 = 질환(혈관 직경 50% 초과 협착)

# %% [markdown]
# ## 0. 환경 세팅

# %%
import sys
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    # !pip -q install duckdb
    # !apt-get -qq install -y fonts-nanum > /dev/null
    print('설치 완료')
else:
    print('코랩이 아닌 환경: 설치 단계 건너뜀')

# %%
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import duckdb
from scipy import stats

FONT_PATH = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
if os.path.exists(FONT_PATH):
    fm.fontManager.addfont(FONT_PATH)
    plt.rc('font', family='NanumGothic')
plt.rc('axes', unicode_minus=False)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', '{:.2f}'.format)

# 그래프 공통 색: 정상(0) 파랑, 질환(1) 주황
C_NORMAL, C_DISEASE = '#257de0', '#f47230'
print('numpy', np.__version__, '| pandas', pd.__version__, '| duckdb', duckdb.__version__)

# %% [markdown]
# ## 1. 데이터 로딩과 `info()` 해석
# 원본 그대로(`df_raw`)와 정제본(`df`)을 둘 다 만들어 dtype이 어떻게 달라지는지 봅니다.

# %%
import urllib.request, zipfile, io
DATA_DIR = 'data'
DATA_PATH = os.path.join(DATA_DIR, 'processed.cleveland.data')
os.makedirs(DATA_DIR, exist_ok=True)
URL_FILE = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
URL_ZIP  = 'https://archive.ics.uci.edu/static/public/45/heart+disease.zip'

def download_data():
    if os.path.exists(DATA_PATH):
        print('이미 파일이 있습니다:', DATA_PATH); return
    try:
        urllib.request.urlretrieve(URL_FILE, DATA_PATH); print('다운로드 완료 (직접 링크)'); return
    except Exception as e:
        print('직접 링크 실패:', e)
    try:
        with urllib.request.urlopen(URL_ZIP) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        with open(DATA_PATH, 'wb') as f:
            f.write(z.read('processed.cleveland.data'))
        print('다운로드 완료 (zip)'); return
    except Exception as e:
        print('zip 다운로드 실패:', e)
    if IN_COLAB:
        from google.colab import files
        up = files.upload()
        with open(DATA_PATH, 'wb') as f:
            f.write(up[list(up.keys())[0]])

download_data()
with open(DATA_PATH) as f:
    for _ in range(3):
        print(f.readline().rstrip())

# %% [markdown]
# > **파일 포맷 한 줄 해석:** 헤더가 없는 쉼표 구분 텍스트이고, `63.0`, `1.0`처럼 정수 값도 소수점 형태로 기록돼 있습니다. 컬럼명은 `.names` 문서의 순서로 직접 붙여야 합니다.

# %%
COLUMNS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']
df_raw = pd.read_csv(DATA_PATH, header=None, names=COLUMNS)
df_raw.info()

# %%
# '?' 결측 표기 위치
q_count = (df_raw.astype(str) == '?').sum()
print(q_count[q_count > 0])
print('중복 행 수:', df_raw.duplicated().sum())

# %%
df = pd.read_csv(DATA_PATH, header=None, names=COLUMNS, na_values='?')
for col in df.columns:
    s = df[col]
    if s.notna().all() and np.allclose(s, s.round()):
        df[col] = s.astype('int64')
df['target'] = (df['num'] > 0).astype('int64')   # 분석용 이진 타깃 (원본 컬럼 아님)
df.info()

# %%
print(pd.DataFrame({'df_raw dtype': df_raw.dtypes.astype(str),
              'df dtype': df[COLUMNS].dtypes.astype(str),
              '결측수': df[COLUMNS].isna().sum(),
              '고유값수': df[COLUMNS].nunique()}))

# %% [markdown]
# **`info()` 한 줄 해석**
#
# - **`df_raw.info()`**: 303행 × 14열, non-null은 모두 303이라 결측이 없어 보이지만 착시입니다. 정수 값이 `63.0`처럼 저장돼 11개 컬럼이 **float64**, `ca`·`thal`은 `?` 문자 때문에 **object(문자열)**, 소수점 없이 기록된 `num`만 **int64**입니다.
# - **결측의 정체**: `?`가 `ca` 4건, `thal` 2건 있습니다(행 기준 6명, 2.0%). `na_values='?'`로 읽어야 비로소 non-null이 299, 301로 드러납니다. 중복 행은 없습니다.
# - **`df.info()`**: 결측 없는 정수 컬럼 12개가 int64로, 실제 소수값인 `oldpeak`과 NaN을 가진 `ca`·`thal`이 float64로 남습니다.
# - **핵심 함정**: int64는 "정수로 저장됐다"는 뜻일 뿐입니다. `sex`, `cp`, `thal` 같은 값은 숫자처럼 보이지만 크기나 평균에 의미가 없는 **코드**라, 6장에서 따로 구분합니다.
# - **결측 처리 방침**: 6행(2%)만 해당하고 결측 행끼리 특별한 패턴이 없어(아래 셀) 분석 시 해당 변수만 제외(pairwise)하고, 모델링 단계에서는 최빈값 대체 또는 행 삭제를 고려합니다.

# %%
print(df[df[['ca', 'thal']].isna().any(axis=1)])

# %% [markdown]
# ## 2. 변수 사전: 임상 의미·단위·정상 기준
#
# | 변수 | 임상 의미 | 단위 / 코드 | 정상·참고 기준 | 심장병과의 연결 |
# |---|---|---|---|---|
# | `age` | 나이 | 세 | - | 나이가 들수록 동맥경화가 누적되는 대표적 비교정 위험인자 |
# | `sex` | 성별 | 1 = 남, 0 = 여 | - | 폐경 전 여성은 에스트로겐의 혈관 보호 효과로 발병이 늦음 |
# | `cp` | 흉통 유형 | 1 전형적 협심증, 2 비전형적 협심증, 3 비협심성 통증, 4 무증상 | - | 협심증은 심근 허혈의 증상. 단, 이 데이터에서는 4(무증상)의 질환율이 가장 높음(5장) |
# | `trestbps` | 입원 시 안정 시 수축기 혈압 | mmHg | 정상 < 120, 고혈압 ≥ 130(1기)·≥ 140(2기) | 고혈압은 혈관벽 손상과 동맥경화를 가속 |
# | `chol` | 혈청 총콜레스테롤 | mg/dl | 바람직 < 200, 경계 200~239, 높음 ≥ 240 | LDL이 혈관벽에 쌓여 관상동맥을 좁힘 |
# | `fbs` | 공복혈당 120 mg/dl 초과 여부 | 1 = 초과, 0 = 이하 | 현재 당뇨 기준은 ≥ 126 | 당뇨는 혈관 내피 손상을 일으키는 위험인자 |
# | `restecg` | 안정 시 심전도 | 0 정상, 1 ST-T 이상(0.05 mV 초과), 2 좌심실 비대(Estes 기준) | 0 | 좌심실 비대는 장기간 고혈압의 흔적 |
# | `thalach` | 운동부하검사 중 최대 심박수 | bpm | 예측 최대 ≈ 220 − 나이 | 허혈이 있으면 증상·ST 변화로 운동을 일찍 멈춰 최대 심박이 낮아짐 |
# | `exang` | 운동 유발 협심증 | 1 = 있음, 0 = 없음 | 0 | 운동으로 산소 수요가 늘 때 흉통이 생기면 협착을 시사 |
# | `oldpeak` | 안정 대비 운동 후 ST 분절 하강 | mm (= 0.1 mV) | 0 / 1 mm 이상이면 허혈 양성 | 심내막하 허혈의 심전도 지표 |
# | `slope` | 최대 운동 시 ST 분절 기울기 | 1 상승, 2 평탄, 3 하강 | 1(상승)은 정상 반응 | 평탄·하강형 ST는 허혈에 특이적 |
# | `ca` | 형광투시로 조영된 주요 혈관 수 | 0~3 (개) | 0 | 칼슘·협착이 보이는 혈관 수, 질환 범위를 반영 |
# | `thal` | 탈륨 심근관류 스캔 결과 | 3 정상, 6 고정 결손, 7 가역 결손 | 3 | 7은 운동 시에만 혈류 부족(허혈), 6은 이미 괴사된 반흔(과거 심근경색) |
# | `num` | 관상동맥 조영술 진단 | 0 = 협착 < 50%, 1~4 = 협착 > 50% | 0 | 예측 대상. 1~4의 등급 의미는 문서에 명시가 없어 보통 0 vs 1+ 이진화 |
#
# > 출처: UCI `heart-disease.names`. `trestbps`는 문서상 "on admission to the hospital"이므로 긴장 상태의 측정값일 수 있습니다.

# %% [markdown]
# ## 3. 포맷·단위 검증
# 각 변수의 **허용 코드 집합**(범주형)과 **임상적으로 가능한 범위**(연속형)를 정의하고, 데이터가 그 안에 있는지 자동 점검합니다.

# %%
VALID_CODES = {'sex': {0, 1}, 'cp': {1, 2, 3, 4}, 'fbs': {0, 1}, 'restecg': {0, 1, 2},
               'exang': {0, 1}, 'slope': {1, 2, 3}, 'ca': {0, 1, 2, 3},
               'thal': {3, 6, 7}, 'num': {0, 1, 2, 3, 4}}
# 생리적으로 가능한 넓은 범위 (벗어나면 입력 오류 의심)
PLAUSIBLE = {'age': (18, 100, '세'), 'trestbps': (70, 250, 'mmHg'), 'chol': (100, 700, 'mg/dl'),
             'thalach': (50, 220, 'bpm'), 'oldpeak': (0, 10, 'mm')}

rows = []
for col, codes in VALID_CODES.items():
    obs = set(df[col].dropna().astype(int))
    rows.append([col, '범주 코드', sorted(codes), sorted(obs), sorted(obs - codes) or '없음',
                 int(df[col].isna().sum())])
for col, (lo, hi, unit) in PLAUSIBLE.items():
    s = df[col]
    bad = s[(s < lo) | (s > hi)]
    rows.append([col, f'연속 ({unit})', f'{lo}~{hi}', f'{s.min()}~{s.max()}',
                 bad.tolist() or '없음', int(s.isna().sum())])
check = pd.DataFrame(rows, columns=['변수', '유형', '허용 범위/코드', '관측 범위/코드', '범위 밖 값', '결측'])
print(check)

# %%
# 연속형 소수점 자리 점검: 소수값이 있는 변수는 oldpeak뿐인지
for col in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']:
    frac = (df[col] % 1 != 0).sum()
    print(f'{col:9s} 소수값 {frac:3d}개  예: {df[col][df[col] % 1 != 0].unique()[:5]}')
# 0이 결측 대용으로 쓰였는지 (다른 병원 데이터셋에서 chol=0이 흔함)
print('\nchol == 0:', (df['chol'] == 0).sum(), '| trestbps == 0:', (df['trestbps'] == 0).sum())

# %% [markdown]
# **검증 결과 해석**
#
# - **범주 코드:** 9개 범주형 변수 모두 문서에 정의된 코드만 나타나고, 정의되지 않은 값은 없습니다. `ca`는 0~3만 있어 일부 Kaggle 버전에 있는 `ca = 4`(오류값)가 없습니다. `thal`은 3·6·7처럼 **연속되지 않는 코드**라 숫자 연산을 하면 안 된다는 점이 포맷상 드러납니다.
# - **연속형 단위:** 5개 변수 모두 생리적으로 가능한 범위 안입니다. `oldpeak`만 0.1 단위 소수(mm, 0.1 mV 해상도)이고 나머지는 정수로 측정돼 단위 표기와 일치합니다.
# - **0 결측 대용 없음:** `chol = 0`이 없습니다. 같은 UCI의 Switzerland 데이터는 `chol = 0`이 결측을 뜻하므로, 데이터를 합칠 때는 다시 점검해야 합니다.
# - **결측:** `ca` 4건, `thal` 2건(`?`)이 전부입니다.

# %%
# 연속형 이상치: IQR 1.5배 규칙으로 후보를 뽑고, 임상적으로 판단
def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    return s[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)]

for col in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']:
    o = iqr_outliers(df[col])
    print(f'{col:9s} {len(o)}개: {sorted(o.tolist())}')

# %%
# 극단값 환자의 전체 프로필 확인
print(df.loc[[df['chol'].idxmax(), df['thalach'].idxmin(), df['oldpeak'].idxmax(), df['trestbps'].idxmax()], COLUMNS])

# %%
# 최대 심박수 vs 연령 예측 최대 심박(220 - 나이)
df['hr_pct'] = df['thalach'] / (220 - df['age'])
print('예측 최대 심박 대비 달성률:')
print(df['hr_pct'].describe().round(2).to_string())
print('\n예측치(100%)를 넘은 환자 수:', (df['hr_pct'] > 1).sum(), f"({(df['hr_pct'] > 1).mean():.1%})")

# %% [markdown]
# **이상치 판단 (오류인가, 실제 환자인가)**
#
# | 변수 | IQR 이상치 | 극단값 | 판단과 근거 |
# |---|---|---|---|
# | `trestbps` | 9개 (172~200) | 200 mmHg | **실제값.** 2기 고혈압·고혈압성 긴급 상황에서 가능한 수치. 200인 56세 여성은 `restecg = 2`(좌심실 비대)로 장기 고혈압과 일관됨 |
# | `chol` | 5개 (394~564) | 564 mg/dl | **실제값.** 가족성 고콜레스테롤혈증에서 가능. 564인 67세 여성은 `num = 0`으로, 콜레스테롤 하나만으로 질환이 결정되지 않음을 보여줌 |
# | `thalach` | 1개 (71) | 71 bpm | **실제값으로 보되 주의.** 67세 남성, 무증상, `num = 2`. 베타차단제 복용(원 76개 변수 중 `prop`, 이 데이터에는 없음)이나 심박 반응 부전으로 설명 가능 |
# | `oldpeak` | 5개 (4.2~6.2) | 6.2 mm | **실제값.** 6.2인 환자는 `slope = 3`(하강), `ca = 3`, `num = 3`으로 중증 허혈 소견이 서로 일관됨 |
# | `age` | 없음 | 29~77세 | 정상 범위 |
#
# - `thalach`가 예측 최대치(220 − 나이)를 넘은 환자가 66명(21.8%)이지만, 이 공식은 개인차가 ±10~12 bpm이라 **오류가 아닙니다.**
# - 결론: 범위 밖 값은 0건, 통계적 이상치는 모두 다른 임상 변수와 앞뒤가 맞아 **삭제하지 않고 유지**합니다.

# %% [markdown]
# ## 4. 기술통계 해석 (`describe()`, `value_counts()`)

# %%
CONT = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
desc = df[CONT].describe().T
desc['skew'] = df[CONT].skew()
print(desc)

# %%
print('수축기 혈압 ≥ 140 mmHg:', f"{(df['trestbps'] >= 140).mean():.1%}")
print('수축기 혈압 ≥ 130 mmHg:', f"{(df['trestbps'] >= 130).mean():.1%}")
print('콜레스테롤 ≥ 240 mg/dl:', f"{(df['chol'] >= 240).mean():.1%}")
print('콜레스테롤 < 200 mg/dl:', f"{(df['chol'] < 200).mean():.1%}")
print('oldpeak = 0 (ST 하강 없음):', f"{(df['oldpeak'] == 0).mean():.1%}")
print('oldpeak ≥ 1 mm (허혈 양성 기준):', f"{(df['oldpeak'] >= 1).mean():.1%}")

# %% [markdown]
# **`describe()` 한 줄 해석 (연속형)**
#
# - **`age`**: 평균 54.4세(29~77), 왜도 −0.2로 거의 대칭입니다. 관상동맥질환 호발 연령인 50~60대 중심 집단입니다.
# - **`trestbps`**: 평균 131.7 mmHg로 고혈압 1기 기준(130)을 넘고, 140 이상이 32%입니다. 입원 시 측정이라 긴장으로 인한 상승도 섞였을 수 있습니다.
# - **`chol`**: 평균 246.7 mg/dl로 '높음' 기준(240)을 넘고, 절반 이상(51%)이 240 이상입니다. 오른쪽 꼬리(왜도 1.1)는 564 같은 극단값 때문입니다.
# - **`thalach`**: 평균 149.6 bpm, 왼쪽으로 치우침(왜도 −0.5)입니다. 낮은 쪽 꼬리가 운동을 일찍 멈춘 환자, 즉 허혈 의심군입니다.
# - **`oldpeak`**: 중앙값 0.8 mm, 33%가 0으로 **0에 몰린 오른쪽 치우침 분포**(왜도 1.3)입니다. 평균(1.04)보다 중앙값이 대표값으로 적절합니다.

# %%
CAT = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal', 'num']
vc = {c: df[c].value_counts(dropna=False).sort_index() for c in CAT}
print(pd.concat(vc, names=['변수', '코드']).rename('n').to_frame().assign(
    비율=lambda t: (t['n'] / len(df) * 100).round(1)).T)

# %% [markdown]
# **`value_counts()` 한 줄 해석 (범주형)**
#
# - **`sex`**: 남성 206명(68%)으로 남성 편중. 성별 비교 시 표본 불균형을 감안해야 합니다.
# - **`cp`**: 4(무증상)가 144명(47.5%)으로 가장 많고 1(전형적 협심증)은 23명(7.6%)뿐입니다. 증상이 아니라 다른 이유로 검사에 의뢰된 환자가 많다는 뜻입니다.
# - **`fbs`**: 1(공복혈당 > 120)이 45명(14.9%)입니다.
# - **`restecg`**: 0(151명)과 2(148명)가 비슷하고 **1(ST-T 이상)은 4명(1.3%)뿐**이라, 교차분석 시 칸 빈도가 너무 작습니다(카이제곱 기대빈도 < 5). 분석에 따라 1과 2를 '비정상'으로 합치는 것을 고려합니다.
# - **`exang`**: 1이 99명(32.7%)입니다.
# - **`slope`**: 1 상승(142)과 2 평탄(140)이 대부분, 3 하강은 21명(6.9%)입니다.
# - **`ca`**: 0이 176명(58%), 값이 커질수록 줄어듭니다. 결측(NaN) 4건.
# - **`thal`**: 3 정상 166, 7 가역 결손 117, 6 고정 결손 18명. 결측 2건. 코드가 3·6·7로 띄엄띄엄해 평균(4.73)은 의미가 없습니다.
# - **`num`**: 0이 164명(54.1%), 1~4가 139명(45.9%)으로 이진화하면 **클래스가 거의 균형**입니다. 반면 4는 13명뿐이라 5등급 분류는 어렵습니다.

# %%
# DuckDB로 같은 내용 교차 확인 (SQL 활용 예시)
con = duckdb.connect()
con.register('heart', df)
print(con.execute('''
SELECT num, COUNT(*) AS n, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct,
       ROUND(AVG(age), 1) AS 평균나이, ROUND(AVG(thalach), 1) AS 평균최대심박
FROM heart GROUP BY num ORDER BY num
''').df())

# %% [markdown]
# ## 5. 근거 보강: 질환군 vs 정상군 비교
# `target`(0 정상, 1 질환)으로 나눠 각 변수가 실제로 질환과 얼마나 관련되는지 확인합니다. 연속형은 평균·중앙값과 Mann-Whitney U 검정, 범주형은 코드별 질환율과 카이제곱 검정을 씁니다.

# %%
g = df.groupby('target')[CONT].agg(['mean', 'median']).T.unstack()
g.columns = ['정상_평균', '정상_중앙값', '질환_평균', '질환_중앙값']
g['차이(질환-정상)'] = g['질환_평균'] - g['정상_평균']
g['MWU p값'] = [stats.mannwhitneyu(df.loc[df.target == 0, c], df.loc[df.target == 1, c]).pvalue for c in CONT]
g['p<0.05'] = g['MWU p값'] < 0.05
print(g)

# %% [markdown]
# **해석 (연속형)**
#
# - **가장 강한 차이는 운동부하 지표**입니다. 질환군은 `thalach`가 평균 19 bpm 낮고(139 vs 158), `oldpeak`가 1 mm 높습니다(1.6 vs 0.6). 협착된 관상동맥은 운동 시 늘어난 산소 수요를 감당하지 못해 ST가 내려가고 운동을 일찍 멈추기 때문입니다.
# - **`age`**: 질환군이 평균 4세 많습니다(56.6 vs 52.6).
# - **`trestbps`**는 평균 5 mmHg 차이로 유의하지만 중앙값은 둘 다 130으로 같아 효과는 작습니다.
# - **`chol`**은 평균 9 mg/dl 차이로 경계선 수준(p ≈ 0.04)입니다. 콜레스테롤이 장기 위험인자인 것은 맞지만, **이미 검사 대상으로 선별된 환자 사이에서는** 진단을 가르는 힘이 약합니다. 또한 복약(스타틴) 정보가 없다는 한계도 있습니다.

# %%
rows = []
for c in ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']:
    ct = pd.crosstab(df[c], df['target'])
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    for code_, r in ct.iterrows():
        rows.append([c, int(code_), int(r.sum()), round(r[1] / r.sum() * 100, 1), p, round(exp.min(), 1)])
rate = pd.DataFrame(rows, columns=['변수', '코드', 'n', '질환율(%)', '카이제곱 p', '최소 기대빈도'])
print('전체 질환율:', f"{df.target.mean():.1%}")
print(rate)

# %% [markdown]
# **해석 (범주형, 전체 질환율 45.9% 기준)**
#
# - **`cp` 역설:** 4(무증상)의 질환율이 **72.9%** 로 가장 높고, 1(전형적 협심증)은 30.4%로 오히려 낮습니다. 이 데이터는 일반 인구가 아니라 **이미 혈관조영술을 받으러 온 환자**라는 선택 편향이 있고, 무증상인데 검사를 받았다는 것은 다른 객관적 이상 소견이 있었다는 뜻입니다. 당뇨·고령 환자에게 흔한 **무증상(무통성) 허혈**도 원인입니다. 따라서 `cp`는 숫자 크기순이 아니라 **명목형**으로 다뤄야 합니다.
# - **`ca`:** 0 → 1 → 2 → 3으로 갈수록 질환율이 26 → 68 → 82 → 85%로 **단조 증가**해 순서형 성질이 데이터로 확인됩니다.
# - **`thal`:** 정상(3) 22% vs 고정 결손(6) 67%, 가역 결손(7) 76%. 관류 결손 자체가 허혈의 직접 증거입니다.
# - **`exang`:** 운동 유발 협심증이 있으면 77% vs 없으면 31%.
# - **`slope`:** 상승(1) 25% vs 평탄(2) 65%, 하강(3) 57%. 평탄·하강형이 허혈 소견이지만 하강이 평탄보다 낮아 **완전한 단조 관계는 아닙니다**(하강형 n = 21로 적음).
# - **`sex`:** 남성 55% vs 여성 26%.
# - **`fbs`:** 49% vs 45%로 **차이 없음**(p = 0.78). 120 mg/dl라는 옛 기준과, 당뇨 환자가 이미 치료 중일 가능성이 원인으로 보입니다.
# - **`restecg`:** 유의하지만 코드 1의 기대빈도가 1.8로 카이제곱 가정(≥ 5)을 어깁니다. 1을 2와 합쳐 다시 보는 것이 안전합니다.

# %%
fig, axes = plt.subplots(1, 5, figsize=(18, 3.4))
for ax, col in zip(axes, CONT):
    data = [df.loc[df.target == 0, col], df.loc[df.target == 1, col]]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color='black'))
    for patch, c in zip(bp['boxes'], [C_NORMAL, C_DISEASE]):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.set_xticks([1, 2]); ax.set_xticklabels(['정상', '질환'])
    ax.set_title(col); ax.grid(axis='y', alpha=0.3)
fig.suptitle('연속형 변수 분포: 정상(num=0) vs 질환(num≥1)', y=1.03)
plt.show()

# %%
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for ax, col in zip(axes.ravel(), ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']):
    r = df.groupby(col)['target'].agg(['mean', 'size'])
    x = np.arange(len(r))
    ax.bar(x, r['mean'] * 100, color=C_DISEASE, width=0.6)
    ax.axhline(df.target.mean() * 100, color='gray', ls='--', lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f'{int(k)}\n(n={n})' for k, n in zip(r.index, r['size'])])
    ax.set_ylim(0, 100); ax.set_title(f'{col}: 코드별 질환율(%)')
    for xi, v in zip(x, r['mean'] * 100):
        ax.text(xi, v + 2, f'{v:.0f}', ha='center', fontsize=9)
fig.suptitle('범주형 변수 코드별 질환율 (점선 = 전체 45.9%)', y=1.01)
plt.show()

# %%
# 순서형 후보와 num의 순위상관 (Spearman)
num_like = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca', 'slope', 'num']
corr = df[num_like].corr(method='spearman')['num'].drop('num').sort_values(key=abs, ascending=False)
print(corr.round(2).to_frame('num과의 Spearman ρ'))

# %% [markdown]
# > `num`(0~4 협착 정도)과의 순위상관은 `ca`(0.53) > `oldpeak`(0.46) > `thalach`(−0.44) 순으로 강하고, `chol`(0.11)은 약합니다. 혈관조영·운동부하 같은 **검사 결과 변수**가 콜레스테롤·혈압 같은 **위험인자 변수**보다 진단과 더 밀접하다는 것이 일관되게 나타납니다.

# %% [markdown]
# ## 6. 종합표: 숫자로 저장됐지만 실제로는 범주형·순서형인 변수

# %%
TYPE = {
    'age': ('연속형', '세, 정수'), 'trestbps': ('연속형', 'mmHg'), 'chol': ('연속형', 'mg/dl'),
    'thalach': ('연속형', 'bpm'), 'oldpeak': ('연속형', 'mm, 소수 1자리'),
    'sex': ('이진(명목)', '1 남 / 0 여'), 'fbs': ('이진(명목)', '1 = 공복혈당 > 120'),
    'exang': ('이진(명목)', '1 = 운동 유발 협심증'),
    'cp': ('명목형', '1~4 흉통 유형, 크기 순서 없음'), 'restecg': ('명목형', '0 정상 / 1 ST-T / 2 LVH'),
    'thal': ('명목형', '3 / 6 / 7, 띄엄띄엄한 코드'),
    'slope': ('순서형(약)', '1 상승 < 2 평탄 < 3 하강'), 'ca': ('순서형', '혈관 수 0~3'),
    'num': ('순서형 → 이진 타깃', '0 정상, 1~4 질환'),
}
summary = pd.DataFrame({
    'df_raw dtype': df_raw.dtypes.astype(str),
    'df dtype': df[COLUMNS].dtypes.astype(str),
    '실제 타입': {k: v[0] for k, v in TYPE.items()},
    '단위/코드': {k: v[1] for k, v in TYPE.items()},
    '고유값수': df[COLUMNS].nunique(),
    '결측': df[COLUMNS].isna().sum(),
}).loc[COLUMNS]
summary['숫자인데 범주?'] = np.where(summary['실제 타입'].str.contains('연속'), '', '예')
print(summary)

# %% [markdown]
# **정리**
#
# | 구분 | 변수 | 정제 후 dtype | 왜 숫자로 다루면 안 되나 | 권장 처리 |
# |---|---|---|---|---|
# | 이진 | `sex`, `fbs`, `exang` | int64 | 0/1 표시일 뿐 크기 의미 없음 (평균 = 1의 비율로만 해석) | 그대로 0/1 사용 가능, 해석은 비율로 |
# | 명목 | `cp` | int64 | 4(무증상)가 1(전형적)보다 "더 크다"는 의미가 없고, 질환율도 순서와 무관 | `category` 변환, 원-핫 인코딩 |
# | 명목 | `restecg` | int64 | 0·1·2는 서로 다른 소견, 코드 1은 4명뿐 | `category`, 1과 2 병합 검토 |
# | 명목 | `thal` | float64 (NaN) | 3·6·7은 띄엄띄엄한 라벨, 평균 4.73은 무의미 | `category`, 결측 처리 후 원-핫 |
# | 순서 | `slope` | int64 | 순서는 있지만 간격이 같지 않고, 질환율이 완전히 단조롭지 않음 | 순서형 `category(ordered=True)` 또는 원-핫 |
# | 순서 | `ca` | float64 (NaN) | 개수(0~3)라 순서는 확실, 질환율 단조 증가 확인 | 순서형 유지, 결측은 `Int64` |
# | 순서/타깃 | `num` | int64 | 1~4 등급 정의가 불명확, 4는 13명 | `target = num > 0` 이진화 |
#
# > 원본(`df_raw`) 기준으로는 이 중 어떤 변수도 int64가 아닙니다(`num` 제외, 나머지는 float64·object). **"int64로 저장된 범주형"은 정제본 `df` 기준**이며, `ca`·`thal`은 결측 때문에 float64로 남는 같은 성격의 변수로 함께 분류했습니다.

# %%
# 권장 dtype으로 변환한 분석용 데이터프레임
df_typed = df[COLUMNS].copy()
for c in ['cp', 'restecg', 'thal']:
    df_typed[c] = df_typed[c].astype('Int64').astype('category')
df_typed['slope'] = pd.Categorical(df_typed['slope'], categories=[1, 2, 3], ordered=True)
df_typed['ca'] = df_typed['ca'].astype('Int64')
df_typed['target'] = df['target']
print(df_typed.dtypes.to_frame('권장 dtype').T)

# %% [markdown]
# ## 7. 핵심 발견 요약
#
# 1. **포맷:** 원본은 헤더 없는 CSV에 정수도 소수(`63.0`)로 기록돼 대부분 float64, `?` 결측 때문에 `ca`·`thal`은 object로 읽힙니다. `na_values='?'`가 필수이며, 결측은 6행(2%)뿐입니다.
# 2. **단위·코드 검증:** 14개 변수 모두 문서의 코드·생리적 범위 안에 있고, 범위 밖 값과 중복 행은 0건입니다. IQR 이상치(혈압 200, 콜레스테롤 564, ST 하강 6.2, 최대심박 71)는 같은 환자의 다른 소견과 일관돼 **실제 환자값으로 유지**합니다.
# 3. **집단 특성:** 평균 54세, 남성 68%, 평균 혈압 132 mmHg·콜레스테롤 247 mg/dl로 위험인자를 이미 가진 **검사 의뢰 환자 집단**입니다. 일반 인구 결과로 일반화하면 안 됩니다.
# 4. **질환과 가장 관련된 변수:** 검사 결과 변수(`ca`, `thal`, `oldpeak`, `thalach`, `exang`, `cp`)가 위험인자 변수(`chol`, `trestbps`, `fbs`)보다 훨씬 강합니다. `fbs`는 차이가 없고 `chol`은 경계 수준입니다.
# 5. **도메인 해석 포인트:** `cp = 4`(무증상)의 질환율이 73%로 가장 높은 것은 선택 편향과 무증상 허혈로 설명되며, `cp`를 순서형이 아닌 명목형으로 다뤄야 하는 근거가 됩니다.
# 6. **타입 구분:** 정제 후 숫자형 14개 중 진짜 연속형은 5개(`age`, `trestbps`, `chol`, `thalach`, `oldpeak`)뿐이고, 9개는 이진·명목·순서형 코드입니다.

# %%
df_typed.to_csv('heart_cleveland_clean.csv', index=False)
print('저장 완료: heart_cleveland_clean.csv', df_typed.shape)
