# Student Performance Predictor

An end-to-end machine learning project that predicts a student's **math score** from their demographics, background, and reading and writing scores. It goes from exploratory analysis to a modular training pipeline to a Flask web app with a CI workflow for deployment to Azure.

## What it does

A user fills in a short form (gender, ethnicity group, parental education, lunch type, test-prep course, reading score, writing score) and the app returns a predicted math score.

## How it works

| Stage | What happens | Where |
|---|---|---|
| **Ingestion** | Reads the dataset (1,000 students) and makes an 80/20 train/test split | `src/components/data_ingestion.py` |
| **Transformation** | Imputes missing values; one-hot encodes the categorical columns and scales the numeric ones inside a scikit-learn `ColumnTransformer`; saves the preprocessor | `src/components/data_transformation.py` |
| **Model training** | Tunes 7 regressors with `GridSearchCV` (Random Forest, Decision Tree, Gradient Boosting, Linear Regression, XGBoost, CatBoost, AdaBoost), keeps the one with the best test R², and rejects any model below 0.6 | `src/components/model_trainer.py` |
| **Prediction** | Loads the saved preprocessor and model and scores new input | `src/pipeline/predict_pipeline.py` |
| **Web app** | Flask app with the input form and result page | `app.py`, `templates/` |
| **Deployment** | GitHub Actions workflow that builds the app and deploys it to Azure App Service | `.github/workflows/` |

Logging and a custom exception class (`src/logger.py`, `src/exception.py`) report the file and line of any failure in the pipeline.

A fresh training run reaches an R² of about **0.88** on the held-out test set.

## Run it locally

```bash
git clone https://github.com/Rohitcvs/mlproject.git
cd mlproject
pip install -r requirements.txt

# (optional) retrain the model and regenerate artifacts/
python -m src.components.data_ingestion

# start the web app, then open http://localhost:5000/predictdata
python app.py
```

## Project structure

```
├── app.py                  # Flask entry point
├── artifacts/              # Saved model, preprocessor, and train/test data
├── notebook/               # EDA and model-training notebooks, raw dataset
├── src/
│   ├── components/         # Ingestion, transformation, model training
│   ├── pipeline/           # Prediction pipeline
│   ├── exception.py
│   ├── logger.py
│   └── utils.py            # Save/load objects, model evaluation
└── templates/              # HTML pages
```

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, CatBoost, Flask, GitHub Actions, Azure App Service

## Dataset

[Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) (Kaggle), 1,000 rows and 8 columns.
