# 보스턴 주택 데이터: 교육용 회귀 예제
# 실행: pip install pandas scikit-learn
#       python boston_regression_example.py
# 이 스크립트와 load_boston().csv를 같은 폴더에 둔다.
# PRICE는 당시 지역별 주택 가격 중앙값(천 달러), 상한은 50이다.
# 오래된 데이터이며 인종·사회적 편향이 포함되어 실제 주택 결정에 쓰면 안 된다.
# 인종에서 유래한 B 변수는 제외하지만, 이것만으로 편향이 제거되지는 않는다.

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 실험 설정: 재현성과 비교 조건을 한곳에서 관리한다.
TARGET_COLUMN = "PRICE"
EXCLUDED_FEATURES = ["B"]
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
RIDGE_ALPHA = 1.0

# 1. CSV 확인: 작업 디렉터리와 무관하게 스크립트 옆 파일을 읽는다.
data_path = Path(__file__).resolve().with_name("load_boston().csv")
df = pd.read_csv(data_path)
print("데이터 크기:", df.shape)
print("열 이름:", df.columns.tolist())
print("결측값:", df.isna().sum().to_dict())
print(df.head())

# 2. 목표값과 설명변수 분리: PRICE는 입력에서 제외해 누수를 막는다.
# B는 인종 관련 파생 변수이므로 입력으로 사용하지 않는다.
X = df.drop(columns=[TARGET_COLUMN, *EXCLUDED_FEATURES]).apply(pd.to_numeric, errors="raise")
y = pd.to_numeric(df[TARGET_COLUMN], errors="raise")
if y.isna().any():
  raise ValueError(f"{TARGET_COLUMN}에 결측값이 있습니다.")

# 3. 테스트셋은 마지막 평가까지 보관한다. 시드로 분할을 재현한다.
X_train, X_test, y_train, y_test = train_test_split(
  X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print("학습/테스트 행 수:", len(X_train), len(X_test))

# 4. 중앙값 결측 대체, 표준화, Ridge 회귀를 하나의 파이프라인으로 묶는다.
# 각 교차검증 분할의 학습 부분에서만 대체값·평균·표준편차를 학습한다.
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
# scikit-learn은 점수가 클수록 좋도록 음수 MAE를 반환하므로 부호를 바꾼다.
cv_mae = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
print(f"학습셋 {CV_FOLDS}겹 MAE:", np.round(cv_mae, 3))
print(f"교차검증 MAE 평균 ± 표준편차: {cv_mae.mean():.3f} ± {cv_mae.std():.3f}")

# 5. 전체 학습셋으로 다시 학습하고, 테스트셋에서 평균 예측 기준선과 비교한다.
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
model.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)
pred = model.predict(X_test)
print(f"기준선 테스트 MAE: {mean_absolute_error(y_test, baseline_pred):.3f}")
print(f"Ridge 테스트 MAE: {mean_absolute_error(y_test, pred):.3f}")
print(f"Ridge 테스트 RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.3f}")
print(f"Ridge 테스트 R²: {r2_score(y_test, pred):.3f}")
# MAE·RMSE는 천 달러 단위로 작을수록 좋다. RMSE는 큰 오차에 민감하다.
# R²는 1에 가까울수록 좋으며, 테스트 평균 기준보다 나쁘면 음수일 수 있다.
results = pd.DataFrame({"실제": y_test.to_numpy(), "예측": pred})
results["오차(예측-실제)"] = results["예측"] - results["실제"]
print("테스트 예측 예시:\n", results.head(10).round(2))

# 6. 표준화된 입력에 대한 계수: 다른 입력을 고정했을 때의 선형 관계다.
# 상관된 변수와 편향 때문에 계수는 인과효과나 공정성의 증거가 아니다.
coef = pd.Series(model.named_steps["ridge"].coef_, index=X.columns).sort_values()
print("표준화 Ridge 계수:\n", coef.round(3))
# 한 번의 무작위 분할과 상한 처리된 과거 가격만으로 일반화할 수 없다.
# 새로운 모델·하이퍼파라미터는 학습셋 교차검증에서 비교하고 테스트셋은 최종 평가에만 사용한다.
