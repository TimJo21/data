# 분석·예측 모델링용 데이터셋

탐색적 데이터 분석, 통계 실습, 예측 모델 개발에 사용하는 데이터 24개를 모아 둔 저장소입니다. CSV 19개와 Excel 통합 문서 5개가 모두 최상위 경로에 있습니다.

## 데이터 찾기

파일명을 클릭하면 해당 파일로 이동합니다. 표의 분석 예시는 각 데이터로 검토할 수 있는 질문입니다.

| 주제 | 파일 | 분석 예시와 주요 열 |
| --- | --- | --- |
| 커피 관능 평가 | [CQI.csv](./CQI.csv) | 원산지·품종·가공 방식에 따라 향미 점수와 총점(`Total Cup Points`)은 어떻게 달라지는가? |
| 와인 품질 | [winequality_red.csv](./winequality_red.csv) · [winequality_white.csv](./winequality_white.csv) | 산도·당도·알코올 도수로 품질 점수(`quality`)를 예측하고 두 유형의 오차 비교 |
| 객실 예약 | [reservation.csv](./reservation.csv) | 예약일(`rsvn_date`)부터 도착일(`arr_date`)까지의 기간별 예약 상태(`sts`) 분포 비교 |
| 객실 운영 | [occ(2003.7_2021.7).csv](<./occ(2003.7_2021.7).csv>) | 지점별 객실 점유율(`Occ%`), 평균 객실 단가(`ADR`), 객실 매출 추이 분석 |
| 신용 등급 | [credit_train.csv](./credit_train.csv) · [credit_test.csv](./credit_test.csv) | 학습 파일의 `credit`을 목표로 등급 분류 실습 |
| 주택 매매 | [house_train.csv](./house_train.csv) · [house_test.csv](./house_test.csv) | 건축 연도·면적·품질을 활용한 매매가(`SalePrice`) 예측 |
| 보스턴 주택 | [load_boston().csv](<./load_boston().csv>) | 주택 가격 변수 `PRICE`를 이용한 회귀 실습 |
| 타이타닉 | [titanic_train.csv](./titanic_train.csv) · [titanic_test.csv](./titanic_test.csv) | 승객 특성에 따른 생존 여부(`Survived`) 분류 |
| 생산성 | [productivity.csv](./productivity.csv) | 팀별 목표 생산성(`targeted_productivity`)과 실제 생산성(`actual_productivity`)의 차이 분석 |
| 인사 | [resignation.csv](./resignation.csv) | 만족도·근무 시간과 퇴사 여부(`left`)의 관계 탐색 |
| 건강 | [diabetes.csv](./diabetes.csv) | 혈당·BMI 등 측정값과 `Outcome`의 관계 분석 |
| 수술 | [surgery.csv](./surgery.csv) | 열 이름이 없는 수치 데이터로 열별 분포와 결측치 확인 |
| 소셜 미디어 | [facebook_reactions.csv](./facebook_reactions.csv) | 게시물 유형과 게시 시점에 따른 반응 수 비교 |
| 콘텐츠 | [netflix_titles.csv](./netflix_titles.csv) | 제작 연도와 서비스 등록일을 구분해 유형별 콘텐츠 구성 분석 |
| 기초 통계 | [randint.csv](./randint.csv) | `col`의 빈도표 작성과 표본 통계량 계산 |

### Excel 통합 문서

- 전자상거래 · [Ecommerce.xlsx](./Ecommerce.xlsx)
- 식단·건강·복지 · [diet.xlsx](./diet.xlsx), [health.xlsx](./health.xlsx), [welfare.xlsx](./welfare.xlsx)
- 기타 · [excel.xlsx](./excel.xlsx)

Excel 파일은 파일명 기준으로 분류했습니다. 분석 전 시트 목록과 첫 행을 확인하세요.

## Python으로 불러오기

저장소에 접근할 수 있는 계정으로 파일을 내려받습니다. 로컬에서는 저장소 최상위 폴더에서 실행하고, Google Colab에서는 사용할 파일을 세션에 업로드한 뒤 실행합니다. 비공개 저장소의 Raw 링크는 인증 없이 읽을 수 없습니다.

```python
from pathlib import Path
import pandas as pd

root = Path(".")
wine = pd.concat(
    [
        pd.read_csv(root / f"winequality_{kind}.csv", sep=";").assign(wine_type=kind)
        for kind in ("red", "white")
    ],
    ignore_index=True,
)
print(wine.groupby("wine_type")["quality"].agg(["count", "mean", "std"]))
```

두 와인 파일은 세미콜론으로 열을 구분합니다. 합치기 전에 추가한 `wine_type` 열로 원본을 구별할 수 있습니다.

```python
# 필요한 파일에 해당하는 줄만 실행합니다.
coffee = pd.read_csv(root / "CQI.csv")
surgery = pd.read_csv(root / "surgery.csv", header=None)
with pd.ExcelFile(root / "Ecommerce.xlsx") as book:
    print(book.sheet_names)
    preview = book.parse(sheet_name=0, nrows=5)
```

## 분석 전 확인 사항

- **데이터 누수** — 커피 총점을 사전에 예측한다면 총점 산정에 쓰이는 관능 세부 점수를 입력에서 제외합니다. 예약 상태를 예측할 때는 먼저 `sts` 코드의 의미와 예측 시점에 확보할 수 있는 열을 확인합니다.
- **검증 설계** — 학습·테스트 파일이 나뉜 경우 학습 데이터 안에서 검증 세트를 만듭니다. 객실 점유율처럼 미래를 예측하는 문제는 날짜순으로 나눕니다.
- **개인정보와 재배포** — 분석에 불필요한 이름과 식별자는 제외합니다. 외부 공유 전에는 원본 데이터의 이용 조건과 비식별 처리 여부를 확인합니다.
