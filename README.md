# Titanic Passenger Survival Study

## Internship Details
- **INTERN ID:** 7125 *(CodTech account ID — verify against your Offer Letter)*
- **FULL NAME:** M Mohamed Nufail
- **NO. OF WEEKS:** 4 Weeks *(verify against your Offer Letter)*
- **PROJECT NAME:** Titanic Passenger Survival Study
- **DOMAIN:** Data Science Intern — CODTECH IT SOLUTIONS
- **PROJECT SCOPE:** Clean and analyze the Titanic passenger dataset, engineer family-based features, visualize survival rates across demographics (sex, class, age group, embarkation port), and train/evaluate Logistic Regression and Random Forest classifiers to predict passenger survival.

## Project Structure
```
task2-titanic-survival-study/
├── data/
│   └── titanic.csv
├── outputs/
│   ├── titanic_summary.txt
│   ├── 01_survival_by_sex_class.png
│   ├── 02_age_distribution.png
│   ├── 03_age_group_embarked.png
│   └── 04_confusion_matrix.png
├── main.py
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

## Outputs & Visualizations

### 1. Survival Rate by Sex & Passenger Class
![Survival by Sex and Class](outputs/01_survival_by_sex_class.png)

### 2. Age Distribution by Survival Status
![Age Distribution](outputs/02_age_distribution.png)

### 3. Survival Rate by Age Group & Embarkation Port
![Age Group and Embarked](outputs/03_age_group_embarked.png)

### 4. Best Model Confusion Matrix
![Confusion Matrix](outputs/04_confusion_matrix.png)

## Modeling Summary
- **Preprocessing:** Median imputation for `age` and `fare`, mode imputation for `embarked`, one-hot encoding for categorical variables.
- **Feature Engineering:** `family_size`, `is_alone`, and `age_group`.
- **Models Evaluated:** Logistic Regression (scaled pipeline) and Random Forest Classifier (`n_estimators=200`, `max_depth=6`). Full metrics are saved to `outputs/titanic_summary.txt`.
