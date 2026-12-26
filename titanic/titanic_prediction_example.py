# 타이타닉 생존 예측: 학습, 검증, 테스트 예측 예시
# 목표: Survived(0=사망, 1=생존)를 승객 정보로 예측한다.
# 필요: Python 3, pandas, scikit-learn
# 설치: python -m pip install pandas scikit-learn
# 실행: 두 CSV와 이 파일을 같은 폴더에 두고
#       python titanic_prediction_example.py
# 출력: 검증 지표와 titanic_submission.csv (기존 파일이 있으면 덮어씀)

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. train에는 정답이 있고 test에는 없다.
base = Path(__file__).resolve().parent
train = pd.read_csv(base / "titanic_train.csv")
test = pd.read_csv(base / "titanic_test.csv")
print("크기:", train.shape, test.shape)
print("학습 데이터 결측치:", train.isna().sum(), sep="\n")

# 2. 특성 선택: 식별자, 이름, 티켓, 객실은 제외한다.
# Pclass=등급, Sex=성별, Age=나이, Fare=요금, Embarked=탑승항.
# SibSp=형제·배우자 수, Parch=부모·자녀 수.
numeric = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical = ["Sex", "Embarked"]
features = numeric + categorical
X = train[features]
y = train["Survived"]

# 3. 20%를 검증용으로 분리한다. stratify는 생존 비율을 유지한다.
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. 수치는 중앙값, 범주는 최빈값으로 결측을 채운다.
# 범주를 원-핫 인코딩하고 처음 보는 범주는 무시한다.
num_pipe = SimpleImputer(strategy="median")
cat_fill = SimpleImputer(strategy="most_frequent")
onehot = OneHotEncoder(handle_unknown="ignore")
cat_pipe = Pipeline([("fill", cat_fill), ("onehot", onehot)])
prep = ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)])
forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=42)
model = Pipeline([("prep", prep), ("forest", forest)])

# 5. 전처리는 학습 부분에서만 fit하여 검증 정보 누수를 막는다.
model.fit(X_train, y_train)
valid_pred = model.predict(X_valid)
print("\n검증 정확도:", accuracy_score(y_valid, valid_pred))
print("\n혼동 행렬:\n", confusion_matrix(y_valid, valid_pred))
print("\n분류 보고서:\n", classification_report(y_valid, valid_pred, zero_division=0))

# 6. 검증 후 전체 학습 데이터로 다시 학습하고 테스트 생존 여부를 예측한다.
model.fit(X, y)
test_pred = model.predict(test[features])
submission = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": test_pred})
output_path = base / "titanic_submission.csv"
submission.to_csv(output_path, index=False)
print("\n예측 결과 저장:", output_path)
