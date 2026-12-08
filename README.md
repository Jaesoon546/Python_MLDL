# Python_MLDL — 대전바이오융합 직업훈련

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![GitHub Pages](https://img.shields.io/badge/학습노트-GitHub%20Pages-222?logo=github)

바이오메디컬 인공지능 과정의 Python 머신러닝·딥러닝 수업(2026.12.08 ~) 실습 코드와 학습노트입니다.
R 수업을 마치고 NumPy부터 다시 시작했어요. 수업 진도에 맞춰 계속 추가해요.

## 목차

- [학습노트](#학습노트)
- [폴더 구조](#폴더-구조)
- [수업 실습 python_begin/](#수업-실습-python_begin)
- [실행 방법](#실행-방법)

## 학습노트

**[학습노트 열기 → jaesoon546.github.io/Python_MLDL](https://jaesoon546.github.io/Python_MLDL/)** (원본: [index.html](index.html))

수업 코드를 개념 중심으로 다시 정리한 한 페이지 노트예요. [R 학습노트](https://jaesoon546.github.io/R/)와 같은 디자인과 색 규칙(빨강 = 행·앞 피연산자, 파랑 = 열·뒤 피연산자)을 써요. 값을 직접 바꿔 보는 그림(axis 집계, strides 계산기, 슬라이싱, 브로드캐스팅 판정), R ↔ Python 대응표, 명령어 모음, 정답이 있는 확인 문제가 들어 있어요.

| 부 | 내용 |
|---|---|
| 1부 NumPy ndarray 기초 | 단일 dtype·연속 메모리, 속성(ndim·dtype·shape·strides), 배열 만들기, 난수 Generator, axis 집계, reshape·차원·전치·view와 copy, 인덱싱·슬라이싱, 함수 vs 메서드, 원소별 연산과 행렬곱, 브로드캐스팅, 벡터화·ufunc |

## 폴더 구조

```
Python_MLDL/
├── index.html                      # 학습노트 (GitHub Pages 메인)
└── python_begin/                   # 수업 실습 코드 (날짜순)
    └── Python_programing_1.py
```

## 수업 실습 python_begin/

| 날짜 | 파일 | 주제 | 주요 내용 |
|---|---|---|---|
| 12/08 | [Python_programing_1.py](python_begin/Python_programing_1.py) | NumPy ndarray 기초 | axis 평균, `default_rng`(시드·normal·uniform), 반복문 vs `np.sum` 속도, `np.sort`/`a.sort()`, `clip` 매개변수 이름, `eye`·`zeros`·`ones`·`empty`·`full`·`linspace`·`logspace`·`diag`, `np.ndarray(order='F')`, `reshape`(-1, 차원 확대·축소), 배열 속성(itemsize·nbytes·astype), 2차원 11~35 만들기 문제, 전치, 2차원 슬라이싱, 리스트 연산자 오버로딩, 원소별 곱과 `@`, 브로드캐스팅 |

## 실행 방법

수업은 **Google Colab**에서 진행해요. 파일은 `# %%` 줄로 셀이 나뉘어 있어서 Colab에 셀 단위로 붙여 넣거나, VS Code·PyCharm에서 셀 단위로 실행할 수 있어요.

```bash
pip install numpy
python python_begin/Python_programing_1.py
```

| 파일 | 필요한 패키지 | 주의 |
|---|---|---|
| 1 | `numpy` (2.1 이상 권장) | Colab 매직 `%%time`은 `.py`에서 실행되지 않아서 주석으로 남기고 `time.perf_counter()`로 시간을 재요. 4번 셀은 1,000만 번 반복이라 1초 안팎 걸려요. `np.empty`, `np.ndarray`, 시드 없는 난수는 실행할 때마다 값이 달라요 |

NumPy 2.5.3 / Python 3에서 파일 전체가 오류 없이 실행되는 것을 확인했어요.
