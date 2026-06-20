# Customer Churn Prediction

## Overview

This project predicts customer churn using machine learning techniques. The objective is to identify customers who are likely to discontinue a service, enabling businesses to take proactive retention measures.

## Features

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Feature engineering
* Logistic Regression model
* Random Forest model
* Model evaluation using multiple metrics
* Feature importance analysis
* Model serialization using Joblib

## Dataset

The project uses the Telco Customer Churn dataset containing customer demographics, subscription details, contract information, and churn status.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Joblib

## Project Structure

data/
notebooks/
src/
models/
reports/
images/

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Feature Engineering
4. Data Encoding
5. Train-Test Split
6. Model Training
7. Model Evaluation
8. Feature Importance Analysis

## Models Used

### Logistic Regression

Used as a baseline classification model for churn prediction.

### Random Forest

Used to improve predictive performance through ensemble learning.

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score

## Key Insights

* Customers with month-to-month contracts are more likely to churn.
* Customers with higher monthly charges tend to churn more frequently.
* Longer-tenure customers are less likely to churn.
* Contract type and tenure are among the most influential features.

## Future Improvements

* Hyperparameter tuning using GridSearchCV
* XGBoost implementation
* Model deployment using FastAPI
* Real-time churn prediction dashboard
* MLOps pipeline integration

## Author

Built as a machine learning project to demonstrate data preprocessing, model training, evaluation, and customer churn analysis.
