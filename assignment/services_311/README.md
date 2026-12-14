# 개인과제 · 뉴욕시 311 민원 데이터 분석 (불평 종류 × 자치구)

2026-12-14 수업 과제. NYC 311 민원 데이터 `services.csv`(111,069건, 52열)에서 불평 종류(Complaint Type)와 자치구(Borough)를 기준으로 8개 문제를 풀었어요.

| 파일 | 내용 |
|---|---|
| `20261214_박재순_311services.ipynb` | 제출한 Colab 노트북. 문제마다 셀과 함수를 나누고 출력·그래프를 함께 저장 |
| `services_311_analysis.py` | 같은 분석을 명령행에서 한 번에 실행하는 스크립트 (실행 시간·메모리 출력 포함) |

## 문제

1. 불평의 종류(중복 없이)와 종류별 개수
2. 불평 상위 10개 (`sort_values`)
3. 상위 10개 막대그래프
4. 자치구별 불평 개수
5. 자치구 × 불평 교차표
6. 불평 종류별 개수의 KDE (seaborn)
7. 소음 불평(Noise - Street/Sidewalk)이 많은 지역
8. 소음 불평이 전체에서 차지하는 비율

## 구현

- 52열 중 필요한 **2열만** 읽고(`usecols`) category로 바꿔 메모리를 13.4 MB → 0.3 MB로 줄였어요.
- 문제마다 함수로 나누고, 파일 없음·열 없음·빈 데이터·잘못된 n·소음 유형 없음을 예외로 처리했어요.
- 시간복잡도: `value_counts`·`crosstab`·불리언 비교는 O(n), 상위 10개 정렬은 종류 수 k에 대해 O(k log k)예요.

## 실행

```bash
pip install pandas numpy matplotlib seaborn
python services_311_analysis.py 경로/services.csv    # 인자가 없으면 Drive 경로를 사용
```

데이터 파일은 수업 자료라 저장소에 올리지 않았어요. Colab에서는 노트북을 열어 **런타임 다시 시작 후 모두 실행**하면 돼요(한글 폰트 설치 포함).

## 핵심 결과 (pandas 3.0.5로 실행 확인)

- 불평 종류 165가지. 1위 HEATING 14,200건, 상위 10개가 전체의 54.5%.
- 같은 내용이 표기만 다르게 들어간 종류가 있어요(PLUMBING / Plumbing, Derelict Vehicle / Derelict Vehicles).
- 자치구별: BROOKLYN 32,890 · MANHATTAN 24,288 · QUEENS 22,281 · BRONX 19,686 · Unspecified 7,107 · STATEN ISLAND 4,817.
- 종류별 건수는 중앙값 86, 최대 14,200, 왜도 4.66으로 크게 치우쳐 있어 log10 척도 KDE를 함께 그렸어요.
- Noise - Street/Sidewalk는 MANHATTAN이 917건(자치구 민원의 3.78%)으로 건수·비율 모두 1위.
- 소음 비율: 해당 유형만 1.74%, 'Noise'가 들어간 모든 유형 8.05%.
