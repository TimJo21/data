# 데이터와 분석 예시

CSV·XLSX 데이터와 분석 예시를 모아 둔 저장소입니다. 파일별 출처, 변수 정의와 이용 조건은 사용 전에 확인하세요.

## 보스턴 주택 회귀 예시

`load_boston().csv`는 보스턴 주택 데이터이고, `boston_regression_example.py`는 이 CSV를 이용하는 교육용 회귀 예시입니다.

보스턴 코드와 데이터는 [boston 저장소](https://github.com/TimJo21/boston)에도 함께 정리했습니다. 기존 파일은 기존 링크 호환성을 위해 유지합니다.

### 실행

Python 환경에 pandas와 scikit-learn을 설치하고, 두 파일을 같은 폴더에 둔 뒤 그 폴더에서 실행합니다.

`python -m pip install pandas scikit-learn`

`python boston_regression_example.py`

### 분석 흐름과 결과

PRICE를 예측 대상으로 사용하고 B 변수는 제외합니다. 데이터를 학습·테스트로 나눈 뒤 결측값 대체, 표준화, Ridge 회귀를 파이프라인으로 적용합니다.

학습 데이터의 5겹 교차검증 MAE와 평균 예측 기준선 및 테스트 MAE, RMSE, R²를 출력합니다. MAE와 RMSE는 작을수록 좋고 R²는 일반적으로 클수록 좋습니다.

설정은 스크립트 상단의 TARGET_COLUMN, EXCLUDED_FEATURES, TEST_SIZE, RANDOM_STATE, CV_FOLDS, RIDGE_ALPHA에서 확인할 수 있습니다.

### 주의

이 데이터는 과거 자료로 사회적 편향과 PRICE 상한 등의 한계가 있습니다. 결과는 학습용이며 현재 주택 가격이나 실제 의사결정에 그대로 사용하지 마세요.
