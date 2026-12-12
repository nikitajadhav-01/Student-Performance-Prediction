
import pandas as pd
import joblib

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "student_performance_model.pkl")
feature_columns = joblib.load(BASE_DIR / "student_performance_columns.pkl")

app = FastAPI(
    title="Student Performance Prediction API",
    description="Predict student final mathematics grade (G3)",
    version="1.0"
)

class StudentData(BaseModel):
    school: str = "GP"
    sex: str = "F"
    age: int = 18
    address: str = "U"
    famsize: str = "GT3"
    Pstatus: str = "T"
    Medu: int = 2
    Fedu: int = 2
    Mjob: str = "other"
    Fjob: str = "other"
    reason: str = "course"
    guardian: str = "mother"
    traveltime: int = 1
    studytime: int = 2
    failures: int = 0
    schoolsup: str = "no"
    famsup: str = "yes"
    paid: str = "no"
    activities: str = "yes"
    nursery: str = "yes"
    higher: str = "yes"
    internet: str = "yes"
    romantic: str = "no"
    famrel: int = 4
    freetime: int = 3
    goout: int = 3
    Dalc: int = 1
    Walc: int = 2
    health: int = 3
    absences: int = 2
    G1: int = 12
    G2: int = 13

@app.get("/")
def home():
    return {"message": "Student Performance Prediction API is running!"}

@app.post("/predict")
def predict(student: StudentData):

    student_data = pd.DataFrame([student.model_dump()])

    encoded_data = pd.get_dummies(
        student_data,
        drop_first=True,
        dtype=int
    )

    encoded_data = encoded_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = float(model.predict(encoded_data)[0])

    prediction = max(0, min(20, prediction))

    return {
        "predicted_final_grade": round(prediction, 2),
        "grade_scale": "0 to 20"
    }
