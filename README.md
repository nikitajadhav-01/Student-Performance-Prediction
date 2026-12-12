# 🎓 Student Performance Prediction

An end-to-end Machine Learning project that predicts students' final mathematics grades based on their academic performance, demographic information, family background, and lifestyle factors.

## 🚀 Live Dashboard

Explore the interactive Student Performance Analytics dashboard:

👉 [**Open Live Streamlit Dashboard**](https://student-performance-prediction-9orjujysn5c38dsmwpuwqb.streamlit.app/)

## 📌 Project Overview

This project uses Machine Learning regression algorithms to predict students' final grades (G3) on a scale of 0–20.

It includes data preprocessing, model comparison, hyperparameter tuning, a REST API built with FastAPI, and an interactive dashboard built with Streamlit.

## 📂 Dataset

- **Dataset:** UCI Student Performance Dataset
- **Records:** 395 students
- **Input Features:** 32
- **Target Variable:** G3 (Final Grade)
- **File:** `student-mat.csv`

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Joblib
- FastAPI
- Streamlit
- Requests

## ⚙️ Data Preprocessing

- Checked missing values and duplicate records.
- Separated input features and target variable.
- Applied One-Hot Encoding to categorical features.
- Prepared training and testing datasets.
- Applied feature scaling for Linear Regression experimentation.

## 🤖 Machine Learning Models

Three regression algorithms were compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## 📊 Model Evaluation

Models were evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² Score.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 1.6467 | 2.3784 | 72.41% |
| Decision Tree | 1.1392 | 2.0500 | 79.50% |
| Random Forest | 1.1646 | 1.9488 | 81.48% |

### 🏆 Best Model: Random Forest Regressor

- **R² Score:** 81.48%
- **MAE:** 1.1646
- **RMSE:** 1.9488

Random Forest achieved the highest R² score among the evaluated models.

## 🔍 Hyperparameter Tuning

GridSearchCV with 5-fold cross-validation was used to tune the Random Forest Regressor.

Parameters evaluated:
- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`

The best-performing configuration was selected and saved for predictions.

## 🔌 FastAPI Integration

A REST API was developed using FastAPI.

- Loads the trained Random Forest model.
- Accepts student information through a prediction endpoint.
- Returns the predicted final grade.
- Provides interactive API documentation through Swagger UI.

 ### Live API Deployment

The FastAPI backend is deployed on Render.

- API URL: https://student-performance-api-unza.onrender.com
- API Documentation: https://student-performance-api-unza.onrender.com/docs
- Hosting Platform: Render

**API endpoint:** `POST /predict`

## 📊 Streamlit Dashboard

The interactive dashboard includes four sections:

- **Dashboard:** Student statistics, average grades, pass rate, and visualizations.
- **Predict Grade:** Enter student details and predict the final grade.
- **Dataset Insights:** Explore grade distributions and academic relationships.
- **Prediction History:** View previous predictions during the current session.

## 📁 Project Structure

```text
Student-Performance-Prediction/
│
├── student/
│   └── student-mat.csv
│
├── Student_Performance_Prediction.ipynb
├── model_evaluation.py
├── model_tuning.py
├── api.py
├── app.py
│
├── student_performance_model.pkl
├── student_performance_columns.pkl
│
├── requirements.txt
└── README.md
```

## ▶️ Run Locally

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Start FastAPI**

```bash
python -m uvicorn api:app --reload
```

**3. Start Streamlit in another terminal**

```bash
python -m streamlit run app.py
```

**4. Open the dashboard**

```text
http://localhost:8501
```

FastAPI Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

## 🎯 Project Objectives

- Build a complete Machine Learning regression workflow.
- Compare multiple regression algorithms.
- Improve model selection through hyperparameter tuning.
- Develop a prediction API using FastAPI.
- Create an interactive analytics dashboard using Streamlit.

## 👩‍💻 Author

**Nikita Jadhav**

[GitHub Profile](https://github.com/nikitajadhav-01)
