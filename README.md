# Visit with Us — Wellness Tourism Purchase Prediction

An end-to-end MLOps project that predicts whether a customer is likely to purchase the Wellness Tourism Package.

## Project structure

```text
.
├── .github/
│   └── workflows/
│       └── pipeline.yml
├── artifacts/
│   ├── train.csv
│   ├── test.csv
│   └── experiment_results.json
├── data/
│   └── tourism.csv
├── deployment/
│   ├── app.py
│   ├── requirements.txt
│   └── wellness_purchase_model.joblib
├── model_building/
│   ├── data_register.py
│   ├── prep.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Problem and objective

The project uses customer profile and sales-interaction attributes to predict `ProdTaken`:

- `0`: customer did not purchase
- `1`: customer purchased

The prediction can help the marketing team prioritize customers before contacting them.

## Run locally

Use Python 3.11 and run these commands from the repository root:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python model_building/data_register.py
python model_building/prep.py
python model_building/train.py
```

The scripts are expected to read `data/tourism.csv`, create `artifacts/train.csv` and `artifacts/test.csv`, and save the trained model to `deployment/wellness_purchase_model.joblib`.

## GitHub Actions CI/CD

The workflow is located at `.github/workflows/pipeline.yml`. It runs on pushes to `main`, pull requests, and manual dispatch. It installs dependencies, validates the dataset, prepares the data, trains and evaluates the model, uploads outputs as a workflow artifact, and commits the updated model and experiment results to `main`.

For the workflow to run successfully, the existing Python scripts must be executable from the repository root using:

```bash
python model_building/data_register.py
python model_building/prep.py
python model_building/train.py
```

The scripts must use repository-relative paths (or paths derived from `Path(__file__)`) rather than Colab-only paths. The workflow expects these output files:

- `artifacts/train.csv`
- `artifacts/test.csv`
- `artifacts/experiment_results.json`
- `deployment/wellness_purchase_model.joblib`

The workflow uses the automatically provided `GITHUB_TOKEN`; ensure repository Actions settings allow the workflow to have read/write repository permissions.

## Streamlit deployment

Deploy `deployment/app.py` using Streamlit Community Cloud. Select:

- Repository: `MMP-606/Visit-With-Us-MLOps`
- Branch: `main`
- Main file: `deployment/app.py`

The Streamlit app should load the model relative to its own file location and install dependencies from `deployment/requirements.txt`.

## Experiment tracking

The training process is configured to use MLflow. For local execution, a SQLite tracking URI such as `sqlite:///mlflow.db` can be used. Avoid committing the MLflow database or credentials to the repository.

## Important checks before submission

1. Confirm the dataset file is named exactly `data/tourism.csv`.
2. Confirm all three scripts run successfully from the repository root.
3. Confirm the training script saves the model to `deployment/wellness_purchase_model.joblib`.
4. Confirm the Streamlit app loads that exact model file.
5. Run the GitHub Actions workflow and verify that it completes successfully.
6. Add the public GitHub repository and deployed Streamlit URL to the submitted notebook.
7. Do not commit personal access tokens, API keys, or other secrets.
