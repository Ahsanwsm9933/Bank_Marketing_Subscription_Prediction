# Bank Marketing AI — Subscription Prediction

A beginner-friendly academic machine-learning project with a Jupyter Notebook and a Streamlit web application.

## What is included?

- **Overview:** customer totals, subscription rate, donut chart and job-category chart.
- **Predict a Customer:** a clearly labelled form with help text and a subscription estimate.
- **Model Performance:** model comparison, threshold comparison and feature importance.
- **Explore Dataset:** dataset preview, missing values and CSV download.
- **Project Details:** objective, modeling decision and limitations.
- **Jupyter Notebook:** data analysis, preprocessing, model training, evaluation and model saving.

## Project folder structure

```text
Bank_Marketing_AI_Final/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   └── bank-full.csv
├── models/
│   └── bank_marketing_best_model.joblib
├── reports/
│   ├── model_comparison.csv
│   ├── threshold_comparison.csv
│   └── feature_importance.csv
└── notebooks/
    └── Bank_Marketing_Subscription_Prediction.ipynb
```

## Windows setup in VS Code

**Important:** Open the folder `Bank_Marketing_AI_Final` itself in VS Code. The `app.py` and `requirements.txt` files should be visible directly in the Explorer root.

Open **Terminal → New Terminal**, then run these commands one by one:

```powershell
py -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required libraries:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the Streamlit frontend:

```powershell
python -m streamlit run app.py
```

Open the local browser address shown in the terminal. Usually:

`http://localhost:8501`

## Run the Jupyter Notebook

1. Open `notebooks/Bank_Marketing_Subscription_Prediction.ipynb`.
2. Select the Python interpreter from this project's `.venv`.
3. Run cells from top to bottom.
4. The notebook trains Logistic Regression, Decision Tree and Random Forest.
5. It saves updated model and evaluation reports in `models/` and `reports/`.

The supplied trained model is already included, so the Streamlit app can be opened without running the notebook first. If you run the notebook, it will retrain and replace the saved model with the best model from that run.

## Dataset and modeling notes

- Dataset file: `data/bank-full.csv`
- The dataset contains 45,211 records and 17 original columns.
- The target column is `y` (`yes` / `no`).
- The app and notebook automatically detect common comma or semicolon CSV separators.
- The `duration` column is intentionally excluded from model inputs because it is only known after a call. Using it for a pre-call prediction would cause data leakage.
- The supplied model bundle was serialized with scikit-learn 1.9.0. The requirements file pins that version to reduce model compatibility problems.

## Important limitation

This is an academic demonstration. Predictions are estimates learned from the supplied dataset; they are not guarantees of customer behaviour or business outcomes.
