# 3-1차 프로젝트 · UCI Heart Disease (Cleveland) EDA

2026-12-10 수업 과제. Cleveland 환자 303명, 14개 변수를 pandas·DuckDB로 탐색했어요.

| 파일 | 내용 |
|---|---|
| `heart_setup_common.py` | 팀 공통 초기 세팅: 데이터 다운로드, `?` → NaN 로딩, 결측 확인, DuckDB 등록, 공통 탐색 함수 `explore()`·`plot_cols()`·`sql()` |
| `heart_full_analysis.py` | 전체 분석 합본: dtype 해석, 코드·범위 점검, IQR 이상치, 분포·왜도, 질환 여부별 비교(Mann-Whitney U), 범주별 질환율(카이제곱), Spearman 상관, 권장 dtype 정리, 정제 데이터 저장 |

## 실행

```bash
pip install pandas numpy matplotlib seaborn scipy duckdb
python heart_setup_common.py      # data/processed.cleveland.data 가 없으면 UCI에서 내려받음
python heart_full_analysis.py     # 결과: heart_cleveland_clean.csv
```

## 핵심 결과 (pandas 3.0.5 · DuckDB 2.0.1로 실행 확인)

- 결측은 `?`로 표기: `ca` 4개, `thal` 2개 → `na_values='?'`로 읽어야 숫자 열이 돼요.
- 질환(num ≥ 1) 비율 45.9% (139 / 303).
- 질환군은 최대 심박(thalach)이 평균 19 bpm 낮고, oldpeak가 1.0 mm 높아요 (Mann-Whitney U, p < 0.05).
- 질환율이 크게 갈리는 변수: 흉통 cp=4(무증상) 72.9%, 운동 유발 협심증 exang=1 76.8%, 형광 투시 혈관 수 ca=3 85.0%, thal=7 76.1%.
- num과 Spearman 상관이 큰 순: ca 0.53, oldpeak 0.46, thalach −0.44, slope 0.40.
- 숫자로 저장됐지만 실제로는 범주형인 변수: sex, cp, fbs, restecg, exang, slope, ca, thal, num.

원본 데이터: [UCI Machine Learning Repository · Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
