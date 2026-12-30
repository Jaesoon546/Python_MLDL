# Python_MLDL — 대전바이오융합 직업훈련

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-4051B5?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![GitHub Pages](https://img.shields.io/badge/학습노트-GitHub%20Pages-222?logo=github)

바이오메디컬 인공지능 과정의 Python 머신러닝·딥러닝 수업(2026.12.08 ~) 실습 코드와 학습노트입니다.
R 수업을 마치고 NumPy부터 다시 시작했어요. 수업 진도에 맞춰 계속 추가해요.

## 목차

- [학습노트](#학습노트)
- [폴더 구조](#폴더-구조)
- [수업 실습 python_begin/](#수업-실습-python_begin)
- [과제 assignment/](#과제-assignment)
- [실행 방법](#실행-방법)

## 학습노트

**[학습노트 열기 → jaesoon546.github.io/Python_MLDL](https://jaesoon546.github.io/Python_MLDL/)** (원본: [index.html](index.html))

수업 코드를 개념 중심으로 다시 정리한 한 페이지 노트예요. [R 학습노트](https://jaesoon546.github.io/R/)와 같은 디자인과 색 규칙(빨강 = 행·앞 피연산자, 파랑 = 열·뒤 피연산자)을 써요. 값을 직접 바꿔 보는 그림(axis 집계, strides 계산기, 슬라이싱, 브로드캐스팅 판정, 극값·변곡점 탐색, 과적합 비교, loc·iloc 비교, pandas ↔ SQL 탐색, merge 방식 비교, 이상치 기준 비교, 카이제곱 계산기, AR(1)과 정상성, Lasso·Ridge 계수, 다항 회귀 차수·규제, 교차검증 분할, 두 벡터의 거리, 나무의 질문 고르기, 결정 경계와 규제, 임계값과 혼동행렬, 테일러 근사, XGBoost 잎의 값, 조기 종료, 시그모이드·소프트맥스, 마할라노비스 거리와 화이트닝, 감염 유형 진단, K-means·DBSCAN, 덴드로그램 자르기, 직선거리와 종이를 따라간 거리), R ↔ Python 대응표, 명령어 모음, 정답이 있는 확인 문제가 들어 있어요.

| 부 | 내용 |
|---|---|
| 1부 NumPy ndarray 기초 (12/08) | 단일 dtype·연속 메모리, 속성(ndim·dtype·shape·strides), 배열 만들기, 난수 Generator, axis 집계, reshape·차원·전치·view와 copy, 인덱싱·슬라이싱, 함수 vs 메서드, 원소별 연산과 행렬곱, 브로드캐스팅, 벡터화·ufunc |
| 2부 인덱싱·수학·선형대수 + Matplotlib (12/09) | 3차원·팬시·불리언 인덱싱, copy와 이름표, `np.where`·`np.select`·`meshgrid`, 반올림·삼각·지수·로그 함수, 연립방정식·의사 역행렬, 내적·노름·코사인 유사도, 그람·공분산·상관행렬, **★ 극값과 변곡점**(f′·f″, 지역/전역 최솟값), 최소제곱법·`polyfit`·과적합과 차수 선택(교차검증·AIC·BIC·잔차 진단), 기술통계, Matplotlib(Figure·Axes, 상태/무상태, rcParams·한글 폰트·스타일, subplots, imshow, bar) |
| 3부 pandas + 과제 (12/10) | Series·DataFrame과 인덱스 정렬, **★ loc·iloc·at·iat**(이름 슬라이스는 끝 포함), 불리언·`query`·`isin`, pandas ↔ SQL(WHERE·ORDER BY·GROUP BY·PIVOT), `assign`·메서드 체이닝·이름 붙인 집계, 결측과 파생변수 재계산, `apply`·`np.select`·`pd.cut`·`rank`, `describe`·`value_counts`·상관계수 수식, Timestamp·Timedelta·Period·MultiIndex, pandasql·DuckDB, pandas 2.x ↔ 3.0 차이, **3-1차 프로젝트 심장질환 EDA 요약** |
| 4부 데이터 정제와 전처리 (12/11) | 전처리 4단계(정제·구조화·특징 공학·최적화), **★ 데이터 누수와 fit/transform**(분할 후 train에서만 기준값), merge·concat·join, 중복·`map`/`apply`·`replace`/`mask`/`clip`, 결측(`dropna`·`fillna`·`bfill`/`ffill`·SimpleImputer·KNNImputer), **★ 이상치 기준**(z점수의 √(n−1) 한계·백분위수 절단·IQR), 스케일링(Standard·MinMax·Robust·Normalizer)과 역변환, log·sqrt·Yeo-Johnson, `cut`/`qcut`·category·`get_dummies`, 고객 데이터 EDA(crosstab·countplot·boxplot), 문자열·정규표현식 |
| 5부 데이터 요약과 탐색 + 과제 (12/14) | accessor(`.cat`·`.dt`)·시간대, `cut`/`qcut` 경계(`right`)·히스토그램 bins·KDE, MultiIndex(`xs`·`swaplevel`·`droplevel`·`stack`), **groupby agg·transform·filter**, 이동평균(고주파 → 저주파), Wide↔Long(`melt`·`stack`/`unstack`), **★ 교차표·기대도수·카이제곱 검정**(Yates·Fisher), pivot·pivot_table·crosstab 비교와 에러, tips 정리 문제, scipy.stats(pdf·cdf·ppf·rvs, 신뢰구간, 상관, ANOVA, 회귀), 웹 표 수집(BeautifulSoup), **개인과제 311 민원 분석 요약** |
| 6부 시계열 데이터 전처리 (12/15) | 시간 다루기(time·pytz·zoneinfo·`np.datetime64`), `date_range` freq 코드(`'ME'`·`'h'`·`'min'`, pandas 3.0 변경)·BDay, resample·ohlc·보간·ffill, shift·diff·rolling·EWM·볼린저 밴드, **★ 정상성 ADF vs KPSS**(귀무가설 반대, 추세 정상 vs 차분 정상), 주가 데이터(yfinance·FinanceDataReader·mplfinance)와 DB 저장, 분해(덧셈·곱셈)·Durbin-Watson, 맥주 생산량 SES·Holt |
| 7부 시계열 모델 (12/16) | 우도·AIC/BIC/HQIC, ACF·PACF로 차수 후보, 외생변수 ARIMA(macrodata)·잔차 진단(Ljung-Box·Shapiro·H), RMSE·MAPE, **★ 맥주 생산량 Box-Jenkins**(SARIMA(2,1,1)(0,1,1)12 선택, 검증 RMSE 12.87), auto_arima 결과 진단, 푸리에 외생변수 SARIMAX(계절 차분과 충돌, K 선택), 볼린저 밴드 매매 신호 |
| 8부 VAR와 공적분 & VECM (12/17) | VAR 연립방정식·시차 선택·그레인저 인과·예측과 손계산·역변환, Johansen 공적분 rank, **★ VECM**(β 장기균형·α 조정 속도, 독일 금리·인플레이션의 피셔 관계), 직교화 IRF·FEVD와 변수 순서, 가격 퍼즐, 시계열 모델 선택 흐름 |
| 9부 머신러닝 1일차 (12/22) | 학습 방법과 Estimator 구조, 선형 회귀와 MSE·R²(당뇨·캘리포니아 집값), 분할 운과 다중공선성, 스케일링 실습(함수 vs 클래스, 열 vs 행 기준), Ridge·Lasso(alpha별 계수 그림), 다항 회귀(차수·규제 탐색), **★ 파이프라인·GridSearchCV**(`단계__파라미터`, 정렬된 데이터에 `cv=5`를 쓰는 함정), 거리와 유사도(유클리드·맨해튼·해밍·자카드·코사인·피어슨) |
| 10부 머신러닝 2일차 (12/23) | 의사결정나무(iris, `plot_tree`, rpart와 차이), **★ 불순도와 정보 이득**(지니·엔트로피 손계산), 결정 경계와 규제(make_moons), 배깅과 부스팅, 하이퍼파라미터 탐색 4가지(Grid·Random·Halving·Optuna)와 `nan` 점수 함정, 분류 평가(혼동행렬·재현율·정밀도·AUC, 임계값) |
| 11부 머신러닝 3일차 (12/24) | XGBoost: objective와 규제, **★ 테일러 급수·뉴턴법·잎의 값**(숫자 네 개로 손계산), 학습 곡선과 조기 종료, DMatrix·tree_method, 시그모이드와 소프트맥스, `xgb.train`과 `XGBClassifier` 비교, 특성 중요도·DART |
| 12부 머신러닝 4일차 (12/28) | KNN(손계산, k와 스케일, KDTree·그래프), **★ 마할라노비스 거리**(z점수의 확장, 회전·나누기 공식, 손계산, 화이트닝, 카이제곱 기준, scipy·sklearn 차이), 감염 유형 진단과 심장질환 이상 탐지(코드 수정 과정), 네 모델의 판단 과정 비교, K-means·DBSCAN(WSS·실루엣), LOF·Isomap, 얼굴 데이터 PCA, 1D CNN과 단순 모델 비교 |
| 13부 머신러닝 5일차 (12/29) | 군집 분석: K-means로 임시 정답 만들기(실루엣으로 K 선택, 군집 번호와 실제 라벨 맞추기, 정확도의 뜻), 이미지 벡터 양자화, 원형 이상치 제거, PCA + K-means와 실루엣 함정, 병합 군집(연결 방법·덴드로그램), DBSCAN의 점별 역할과 `eps`, **★ GMM·AIC·BIC**, 데이터 모양으로 방법 고르기 |
| 14부 머신러닝 6일차 (12/30) | 차원 축소: 고유값·SVD와 저차원 복원, PCA의 속(공분산·SVD와 비교), MNIST 95% 복원·노이즈 제거, IncrementalPCA와 memmap, **★ 다양체 학습**(MDS·LLE·Isomap), UMAP·LDA·ICA, 목적으로 방법 고르기, 벡터 DB |
| 복습·시험 대비 | R ↔ Python 대응표, 명령어 모음, 확인 문제 138문항(1~14부), **빅데이터분석기사 형식 문제**(필기형 46문항, 실기 1유형 5문제·2유형 5문제·3유형 4문제와 풀이) |

## 폴더 구조

```
Python_MLDL/
├── index.html                      # 학습노트 (GitHub Pages 메인)
├── python_begin/                   # 수업 실습 코드 (날짜순)
│   ├── Python_programing_1.py
│   ├── Python_programing_2.py
│   ├── Python_programing_3.py
│   ├── Python_programing_4.py
│   ├── Python_programing_5.py
│   ├── Python_programing_6.py      # 시계열 전처리
│   ├── Python_programing_7.py      # ARIMA·SARIMA·SARIMAX
│   ├── Python_programing_8.py      # VAR·VECM
│   ├── Python_programing_9.py      # 선형 회귀·규제·다항 회귀·GridSearchCV·스케일링·거리
│   ├── Python_programing_10.py     # 의사결정나무·결정 경계·랜덤 포레스트 튜닝
│   ├── Python_programing_11.py     # XGBoost (DMatrix·조기 종료·XGBClassifier)
│   ├── Python_programing_12.py     # KNN·LOF·PCA·마할라노비스 거리·1D CNN
│   ├── Python_programing_13.py     # 군집 분석: K-means·병합 군집·DBSCAN·GMM
│   ├── Python_programing_14.py     # 차원 축소: SVD·PCA·다양체 학습·LDA·ICA
│   ├── exam_prep/                  # 빅데이터분석기사 형식 대비 문제 풀이
│   │   └── bigdata_ml1_solutions.py
│   └── timeseries_extra/           # 수업 내용을 정리해 다시 만든 노트북
│       ├── beer_sarima.ipynb       # 맥주 생산량 Box-Jenkins 전체 흐름
│       ├── fourier_sarimax.py      # 푸리에 외생변수 K 선택 + 계절 AR
│       └── var_stock.ipynb         # 주가 4종 VAR (정상성 → 공적분 → IRF·FEVD → 예측)
└── assignment/                     # 과제
    ├── heart_disease/              # 3-1차 프로젝트: UCI Heart Disease (Cleveland)
    │   ├── README.md
    │   ├── heart_setup_common.py
    │   └── heart_full_analysis.py
    └── services_311/               # 개인과제: NYC 311 민원 (불평 종류 × 자치구)
        ├── README.md
        ├── 20261214_박재순_311services.ipynb
        └── services_311_analysis.py
```

## 수업 실습 python_begin/

| 날짜 | 파일 | 주제 | 주요 내용 |
|---|---|---|---|
| 12/08 | [Python_programing_1.py](python_begin/Python_programing_1.py) | NumPy ndarray 기초 | axis 평균, `default_rng`(시드·normal·uniform), 반복문 vs `np.sum` 속도, `np.sort`/`a.sort()`, `clip` 매개변수 이름, `eye`·`zeros`·`ones`·`empty`·`full`·`linspace`·`logspace`·`diag`, `np.ndarray(order='F')`, `reshape`(-1, 차원 확대·축소), 배열 속성(itemsize·nbytes·astype), 2차원 11~35 만들기 문제, 전치, 2차원 슬라이싱, 리스트 연산자 오버로딩, 원소별 곱과 `@`, 브로드캐스팅 |
| 12/09 | [Python_programing_2.py](python_begin/Python_programing_2.py) | 인덱싱·수학·선형대수 + Matplotlib | 3차원 인덱싱, `copy`, 팬시·조합 인덱스 문제, `np.strings`, 불리언 인덱싱 문제, `zip`·`np.where`·`np.select`, `meshgrid`, `ravel`/`flatten`, 반올림·삼각·역삼각·직각삼각형 문제, 지수·로그, `linalg.solve`·`pinv`, 2·3·4차 함수 그래프(극값·변곡점), 한글 폰트·rcParams·DPI, 상태/무상태 그리기, `style.context`, 열 중심·그룹별·small multiples, `imshow`, 막대 라벨, `lstsq`·`polyfit`·`poly1d`, 30차 과적합, 차수 선정 문제(교차검증·BIC·잔차 진단), 기술통계·상관계수, 누적합, 내적·노름·코사인, `A.T @ A`·공분산·상관행렬 |
| 12/10 | [Python_programing_3.py](python_begin/Python_programing_3.py) | pandas | Series(인덱스·dict·apply·슬라이스), 평균·분산 수식 문제, 범위 세 가지 방법, states DataFrame(loc·iloc·at·iat, density 문제), 정렬·`reindex`·`value_counts`, 인덱스 정렬 연산, `.str`, sales 문제 3(조건·파생변수·결측·등급), iris Bunch → DataFrame·pairplot·체이닝, student groupby 문제, 상관계수 수식, frame2 문제, 시계열, 도시 인구 증가율·`pd.cut`·막대그래프, MultiIndex, 성적 입력·등수, pandasql(tips), DuckDB(iris.csv) |
| 12/11 | [Python_programing_4.py](python_begin/Python_programing_4.py) | 데이터 정제와 전처리 | merge(how·indicator)·concat(axis·join·sort)·join, 중복, `apply`/`map`/`np.ptp`, 문제 1 파생변수, `replace`, `clip`, 결측(`isnull`·`dropna`·`fillna`·`bfill`), SimpleImputer·KNNImputer, z점수·백분위수·IQR 이상치와 문제 2, iris z점수 역정규화, Robust, `preprocessing.scale`·log·sqrt·Yeo-Johnson, mglearn 스케일링 그림, 문제 3 Standard·MinMax 역정규화, `cut`/`qcut`·displot, category·catplot, `get_dummies`, cust_mast.csv 문제 4(시도 구성비·crosstab·countplot·boxplot), `.str`·정규표현식 |
| 12/14 | [Python_programing_5.py](python_begin/Python_programing_5.py) | 데이터 요약과 탐색 | accessor·`date_range(freq='ME')`·`tz_localize`/`tz_convert`, 나이·소득·성적·BMI 구간화, hist·KDE(`cut=0`·rug), MultiIndex `xs`·`stack`·`swaplevel`, 학교·반 groupby(level)·catplot, 시계열 rolling·연도별 transform, groupby filter·agg·이름 붙인 집계, melt·stack/unstack, flights·planets 그래프, crosstab(normalize·margins·values), 성적 crosstab 문제, 성별·만족도 카이제곱(수식·Yates·Fisher), 도시 인구 pivot/pivot_table, sales-funnel pivot_table·heatmap·barplot, tips 카이제곱·정리 문제 1~6, iris scipy.stats, KBO 순위표 수집, 311 민원 문제 |
| 12/15 | [Python_programing_6.py](python_begin/Python_programing_6.py) | 시계열 데이터 전처리 | time·datetime·pytz, Timestamp·Period·Timedelta, `date_range`·BDay, 시간별 데이터 resample·보간·ffill, ohlc, 월·요일별 groupby, shift·증감·rolling(center), 정상/비정상 시계열 만들기와 ADF·KPSS 함수, 차분 그래프, 주가(GS·AAPL·USD/KRW·SK하이닉스) MA·EMA·볼린저·캔들, MySQL 저장(접속 정보는 자리표시자), Durbin-Watson, AirPassengers 분해, z점수, 맥주 생산량 SES·Holt·MSE |
| 12/16 | [Python_programing_7.py](python_begin/Python_programing_7.py) | 시계열 모델 | 우도, shift·차분·계절 사인 데이터, ACF/PACF, macrodata 성장률 + 외생변수 ARIMA·진단·예측 그림, 오차 지표·상관·정상성·ARIMA 차수·잔차 연습문제, 맥주 ADF·그리드 탐색·후보 비교·예측, auto_arima, 푸리에 exog SARIMAX, stock_px 볼린저 밴드 신호 |
| 12/17 | [Python_programing_8.py](python_begin/Python_programing_8.py) | VAR·VECM | FRED CSV 다운로드(실패 시 macrodata 대체), 원시·로그·차분 ADF, VAR 시차·적합·그레인저·예측·역변환, interest_inflation 단위근, VECM 시차·Johansen rank·모델 자동 선택, β·α, 그레인저·IRF |
| 12/22 | [Python_programing_9.py](python_begin/Python_programing_9.py) | 머신러닝: 선형 회귀 | LinearRegression과 회귀선·외삽, 당뇨 데이터 회귀(MSE·R²), Lasso·LassoCV, PolynomialFeatures·RidgeCV 파이프라인, x·sin(x) 3·4·5차 비교와 계수·MSE·R² 표, `set_params`, GridSearchCV(`cv=5` vs `KFold(shuffle=True)`), 회귀식 출력, 캘리포니아 집값 회귀, 스케일링 네 가지 비교, iris StandardScaler·MinMaxScaler·역변환, `normalize`(L2·L1), 거리와 피어슨 상관계수 |
| 12/23 | [Python_programing_10.py](python_begin/Python_programing_10.py) | 머신러닝: 의사결정나무·탐색 | iris DecisionTreeClassifier·`plot_tree`, 엔트로피·지니·이득 직접 계산(sklearn 값과 비교), 불순도 곡선, 교차검증·GridSearchCV, 결정 경계 함수(iris·make_moons), 불순도 기준 × 규제 비교, Optuna, 유방암 + 랜덤 포레스트로 GridSearchCV·RandomizedSearchCV·HalvingRandomSearchCV·Optuna 비교 |
| 12/24 | [Python_programing_11.py](python_begin/Python_programing_11.py) | 머신러닝: XGBoost | DMatrix(slice·저장·가중치), QuantileDMatrix, iris 다중 분류(`xgb.train`), `output_margin`과 softmax 직접 계산, `save_config`, `evals_result` 학습 곡선, 특성 중요도·나무 그림, DART, 조기 종료, XGBClassifier·`predict_proba` |
| 12/28 | [Python_programing_12.py](python_begin/Python_programing_12.py) | 머신러닝: 거리 기반 방법 | KDTree·NearestNeighbors와 손계산, KNN 분류(GridSearchCV)·회귀, joblib·pickle, KNN 그래프·인접행렬, Isomap, LOF, LFW 얼굴 1-NN·PCA(whiten·복원), 마할라노비스 거리(scipy·sklearn)와 분류기 클래스, 심장질환 이상 탐지, CRP·PCT 감염 유형 진단, 유방암 진단과 네 모델의 결정 경계·판단 과정, 지니 중요도 상위 특징과 1D CNN 교차검증 |
| 12/29 | [Python_programing_13.py](python_begin/Python_programing_13.py) | 머신러닝: 군집 분석 | iris K-means(K 비교·WSS·실루엣 그림), 유방암 데이터 `select_best_k`와 군집 번호로 배운 랜덤 포레스트·정답 검토, 연꽃·china.jpg 벡터 양자화와 `recreate_image`, 상위 5% 원형 이상치 제거, 손글씨·iris PCA + K-means, 연결 방법 비교와 덴드로그램, make_moons DBSCAN·Core/Border 확인, GMM(AIC·BIC·타원·실루엣) |
| 12/30 | [Python_programing_14.py](python_begin/Python_programing_14.py) | 머신러닝: 차원 축소 | chromadb 벡터 검색, 고유값(공식·거듭제곱법)과 SVD, 추천·단어-문서 행렬 복원, iris PCA, 공분산·SVD로 PCA 확인, Kernel PCA, MNIST PCA 95% 복원·노이즈 제거와 `show_images`, IncrementalPCA·memmap, HELLO 점 데이터로 MDS·LLE·Isomap·UMAP, 와인 LDA, FastICA 신호 분리, 팀과제용 뇌파 데이터 불러오기 |
| 12/16~17 | [timeseries_extra/](python_begin/timeseries_extra/) | 정리 노트북 | 수업 질문을 바탕으로 다시 만든 실행 완료 노트북: 맥주 SARIMA 전체 흐름(검정 → 탐색 → 진단 → 미래 24개월), 푸리에 K 비교, 주가 VAR 11단계 |

## 과제 assignment/

| 날짜 | 폴더 | 내용 |
|---|---|---|
| 12/14 | [services_311/](assignment/services_311/) | 개인과제: NYC 311 민원 111,069건에서 불평 종류 × 자치구 분석(문제 1~8). 2열만 읽기·category 변환, 문제별 함수와 예외 처리, 상위 10 막대그래프, 교차표, 건수 KDE(log10), 자치구별 소음 건수·비율 |
| 12/10 | [heart_disease/](assignment/heart_disease/) | 3-1차 프로젝트: UCI Heart Disease(Cleveland) 303명 탐색적 분석. 공통 세팅(`?` 결측 로딩·DuckDB·공통 탐색 함수)과 전체 분석 합본(dtype 해석, 범위·코드 점검, IQR 이상치, 질환 여부별 비교, 코드별 질환율·카이제곱, Spearman 상관, 권장 dtype, 정제 CSV 저장) |

## 실행 방법

수업은 **Google Colab**에서 진행해요. 파일은 `# %%` 줄로 셀이 나뉘어 있어서 Colab에 셀 단위로 붙여 넣거나, VS Code·PyCharm에서 셀 단위로 실행할 수 있어요.

```bash
pip install numpy matplotlib scipy pandas seaborn scikit-learn pandasql duckdb openpyxl requests beautifulsoup4 statsmodels pmdarima optuna xgboost graphviz networkx tensorflow
python python_begin/Python_programing_1.py
python python_begin/Python_programing_2.py
python python_begin/Python_programing_3.py
python python_begin/Python_programing_4.py      # data/cust_mast.csv 필요
python python_begin/Python_programing_5.py      # data/sales-funnel.xlsx, data/services.csv 필요
# 6~8은 statsmodels·pmdarima·mplfinance·FinanceDataReader 등이 필요하고 Drive 데이터를 써요 (아래 표 참고)
cd assignment/heart_disease && python heart_full_analysis.py && cd ../..
python assignment/services_311/services_311_analysis.py data/services.csv
```

| 파일 | 필요한 패키지 | 주의 |
|---|---|---|
| 1 | `numpy` (2.1 이상 권장) | Colab 매직 `%%time`은 `.py`에서 실행되지 않아서 주석으로 남기고 `time.perf_counter()`로 시간을 재요. 4번 셀은 1,000만 번 반복이라 1초 안팎 걸려요. `np.empty`, `np.ndarray`, 시드 없는 난수는 실행할 때마다 값이 달라요 |
| 2 | `numpy`, `matplotlib`, `scipy` | 한글 폰트는 Colab에서 `!apt-get install fonts-nanum*`(주석) 후 등록돼요. 폰트 파일이 없는 환경에서는 그래프의 한글이 □로 나오고 경고만 떠요. 40번 셀은 실행 폴더에 `x.npy`, `y.npy`를 저장해요. 수업 중 에러가 났던 셀은 고친 코드와 원인 주석으로 넣었어요 |
| 3 | `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `pandasql`, `duckdb` | `sns.load_dataset('tips')`는 인터넷 연결이 필요해요. 성적 입력 문제는 `input()` 대신 수업 때 입력한 값을 리스트로 넣었어요(원래 코드는 주석). DuckDB 파일 실습은 Drive 경로의 `iris.csv`가 있을 때만 실행되고, 다른 위치라면 `IRIS_CSV=경로` 환경변수로 지정해요. pandas 3.0에서 바뀐 부분(`describe(exclude='number')` 등)은 주석으로 설명했어요 |
| 4 | `pandas`, `numpy`, `scikit-learn`, `scipy`, `seaborn`, (`mglearn`) | 문제 4는 수업 자료 `cust_mast.csv`를 실행 폴더의 `data/`에 두거나 `CUST_CSV=경로`로 지정해야 해요(수업 자료라 저장소에는 올리지 않았어요). `np.random.seed(0)`을 추가해서 결과가 재현돼요. 정규분포 데이터에 log·sqrt를 적용한 셀은 의도적으로 NaN과 RuntimeWarning이 나요(주석 참고). mglearn이 없으면 그 셀만 건너뛰어요 |
| 5 | `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `openpyxl`, `requests`, `beautifulsoup4` | Drive 경로가 없으면 실행 폴더의 `data/`(또는 `DATA_DIR=경로`)에서 `sales-funnel.xlsx`·`services.csv`를 읽고 `jumsu.csv`를 저장해요(수업 자료라 저장소에는 올리지 않았어요). `sns.load_dataset`(flights·planets·tips)은 인터넷이 필요해요. KBO 순위표 수집은 네트워크가 막히면 건너뛰어요. 수업 노트북에서 지워진 `pie_data` 셀은 다시 추가했어요. 그림 창 없이(Agg) 실행할 때 그래프가 겹치지 않도록 `show()` 뒤에 그림을 닫아요 |
| 6~8 | `statsmodels`, `pandas`, `numpy`, `matplotlib`, (`pmdarima`, `mplfinance`, `FinanceDataReader`, `yfinance`, `sqlalchemy`·`pymysql`) | Colab 노트북을 셀 그대로 옮긴 파일이에요(Colab 명령은 주석). Drive의 `austr.csv`·`AirPassengers.csv`·`stock_px.csv`와 인터넷(주가·FRED)이 필요하고, 6일차 DB 저장 셀은 접속 정보를 자리표시자로 바꿔서 그대로는 실행되지 않아요. 7일차 `auto_arima` 셀은 오래 걸려요. 세 파일은 문법 검사만 했고, 수업 노트북 실행 결과와 대표 셀들은 수업 중에 하나씩 확인했어요. `timeseries_extra/`의 노트북은 처음부터 끝까지 실행한 결과가 들어 있어요 |
| 9 | `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy` | 캘리포니아 집값 데이터(`fetch_california_housing`)는 처음 한 번 인터넷에서 내려받아요. 이 셀의 결과는 Colab 실행값이고, 나머지는 로컬에서도 끝까지 실행했어요. 첫 GridSearchCV 셀은 섞지 않은 `cv=5`의 문제를 보여 주려고 그대로 뒀고, 바로 다음 셀이 수정본이에요 |
| 10 | `scikit-learn`(1.6 이상 권장), `numpy`, `pandas`, `matplotlib`, `seaborn`, `optuna` | `pip install optuna`가 필요해요. 랜덤 포레스트의 Grid·Random·Optuna 셀은 Colab에서 각각 약 2분·3분·5분 걸렸고, 이 세 셀은 로컬에서 다시 실행하지 않고 Colab 결과를 확인했어요. 나머지 셀은 로컬에서도 실행해 Colab과 같은 값이 나왔어요 |
| 11 | `xgboost`(수업 3.4.1), `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `graphviz` | 나무 그림은 graphviz 프로그램과 파이썬 패키지가 둘 다 필요해요. xgboost 3.4.1로 끝까지 실행해 Colab과 같은 값이 나왔어요(시드 없는 난수 셀 제외). 3.5.0에서는 iris 다중 분류의 점수와 확률이 달라요. `data.dmatrix`, `train.buffer`를 실행 폴더에 저장해요 |
| 12 | `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `networkx`, `joblib`, (`tensorflow`) | 얼굴 사진(`fetch_lfw_people`)은 처음 한 번 인터넷에서 내려받아요(약 200MB). 심장질환 셀은 수업 자료 `heart.csv`가 필요해요(저장소에는 올리지 않았어요). 얼굴 사진 셀은 Colab 실행 결과를 확인했고, 나머지 머신러닝 셀은 로컬에서도 실행해 Colab과 같은 값이 나왔어요. 1D CNN 교차검증은 몇 분 걸리고, 시드를 고정해도 환경에 따라 값이 조금 달라요. CRP·PCT 코드의 `multivariate_normal` 데이터는 연습용 가짜 데이터예요 |
| 13 | `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `pillow`, `requests`, `mglearn` | 양자화 셀은 사진 `flowerimage.jpg`, `lenaimage.jpg`가 필요해요(저장소에는 올리지 않았어요). 다른 사진을 같은 이름으로 넣고 `DATA_DIR=경로/`로 지정해도 돼요. 처음부터 끝까지 로컬에서 오류 없이 실행했어요. 원형 이상치 셀은 시드가 없어 실행할 때마다 값이 달라요 |
| 14 | `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `chromadb`, `tensorflow`, `umap-learn`, `mne[hdf5]` | 수업 환경은 scikit-learn 1.6.1이에요(`MDS(dissimilarity="precomputed")`). MNIST는 `tensorflow` 대신 같은 데이터 파일로 바꿔 실행해 확인했어요. 마지막 뇌파 셀은 약 1.6GB를 내려받아서 로컬에서는 실행하지 않았어요. 실행하면 현재 폴더에 `my_mnist.data`(약 188MB) 등이 생겨요 |
| 과제 | `pandas`, `numpy`, `matplotlib`, `scipy`, `duckdb` | 실행 폴더의 `data/processed.cleveland.data`를 쓰고, 없으면 UCI에서 내려받아요. 결과로 `heart_cleveland_clean.csv`를 저장해요. 311 과제는 `services.csv` 경로를 인자로 주고, `figures/`에 그래프 2개를 저장해요 |

NumPy 2.5.3 · Matplotlib 3.11 · SciPy 1.18 · pandas 3.0.5 · DuckDB 2.0.1 · scikit-learn 1.9.1 · seaborn 0.13.2 / Python 3에서 1~5·9·13일차 파일(9일차의 집값 데이터와 13일차의 사진은 대체 자료로 확인), 14일차 파일(scikit-learn 1.6.1, 뇌파 셀 제외)과 과제, `exam_prep/`, `timeseries_extra/`가 처음부터 끝까지 오류 없이 실행되는 것을 확인했어요(statsmodels 0.15).
