
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "student" / "student-mat.csv", sep=";")

X = pd.get_dummies(
    df.drop("G3", axis=1),
    drop_first=True,
    dtype=int
)
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(random_state=42)

parameters = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid = GridSearchCV(
    model,
    parameters,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_
predictions = best_model.predict(X_test)

print("BEST PARAMETERS:")
print(grid.best_params_)

print("\nTUNED MODEL RESULTS")
print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2 Score:", r2_score(y_test, predictions))

# Save tuned model and feature columns
joblib.dump(best_model, BASE_DIR / "student_performance_model.pkl")
joblib.dump(X.columns.tolist(), BASE_DIR / "student_performance_columns.pkl")

print("\nTuned model and feature columns saved successfully!")
