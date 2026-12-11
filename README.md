# Student Performance Prediction

## Project Overview
This Machine Learning project predicts students' final academic grades based on demographic, family, social, and academic factors.

## Dataset
- Dataset: UCI Student Performance Dataset
- Records: 395
- Features: 32
- Target: G3 (Final Grade)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Data Preprocessing
- Checked missing values and duplicates
- Separated features and target
- Applied One-Hot Encoding
- Applied StandardScaler for Linear Regression
- Split data into training and testing sets

## Machine Learning Models
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## Model Evaluation

| Model | MAE | RMSE | R2 Score |
|---|---:|---:|---:|
| Linear Regression | 1.65 | 2.38 | 72.41% |
| Decision Tree | 1.14 | 2.05 | 79.50% |
| Random Forest | 1.17 | 1.97 | 81.14% |

## Best Model
Random Forest Regressor achieved the highest R2 Score of approximately 81.14%.

## Project Files
- Student_Performance_Prediction.ipynb
- student-mat.csv
- student_performance_model.pkl
- student_performance_columns.pkl
- README.md
- requirements.txt

## Author
Machine Learning Project
