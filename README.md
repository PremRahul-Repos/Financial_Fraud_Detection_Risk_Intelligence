# Financial Fraud Detection & Risk Intelligence

An end-to-end credit card fraud detection project using Python, Scikit-learn, and Streamlit. The project explores transaction data, trains and evaluates fraud detection models, and provides risk assessment for individual transactions and uploaded CSV files.

## Project Features

- Exploratory data analysis and data preparation
- Fraud detection using machine learning
- Threshold-based risk assessment
- Batch assessment of transactions from an uploaded CSV
- Single-transaction assessment through the Streamlit app
- Visual summaries and model evaluation

## Repository Contents

- `app.py` — Streamlit application
- `models/` — trained model and configuration files required by the app
- `processed/sample_transactions.csv` — small sample file for demonstration purpose
- Jupyter notebooks — data preparation, analysis, training, and evaluation
- `requirements.txt` — Python dependencies

## Dataset

This project uses the Credit Card Fraud Detection dataset from Kaggle:

**[Download the dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)**

The original dataset and full processed CSV files are not included in this repository because of their size.

To reproduce the workflow:
1. Download `creditcard.csv` from Kaggle.
2. Place it in the location expected by the data-preparation notebook, or update the notebook’s file path.
3. Run the notebooks in order to generate the processed data locally.

The included `processed/sample_transactions.csv` is for demonstrating the app only. It is not intended for model evaluation or estimating real-world fraud prevalence.

## Run the App

1. Clone or download this repository.
2. Open a terminal in the project folder.
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt

## App Screenshots

### Dashboard

<img width="1696" height="846" alt="722206820-cbca5b9f-4e7c-420b-ab9c-7d95544b224c" src="https://github.com/user-attachments/assets/f4b4b42d-3d70-48e6-a8d2-6b5222e0b1b0" />


Overview of transaction data, key dataset metrics, and fraud-related insights.

### Dashboard Data Analysis

<img width="1710" height="833" alt="722207570-20e6ef31-f9ed-4713-8f1e-5c94bbbb904c" src="https://github.com/user-attachments/assets/727fb436-8797-4c45-97eb-888dc91e5efe" />


Visual exploration of the uploaded dataset, including class distribution and transaction patterns.

### Batch Assessment

<img width="1703" height="798" alt="722207871-d2274224-21d2-45f5-97e2-104e70aae75c" src="https://github.com/user-attachments/assets/6138d61f-3244-4e44-b448-f4914fc03517" />


Score multiple transactions from a CSV file and review predicted risk levels and assessment results.

### Single Transaction

<img width="1721" height="595" alt="722208033-5bfdcfd8-f918-467c-8cbb-7972ce4084ca" src="https://github.com/user-attachments/assets/834c15eb-0a4a-4b2f-ba48-e7a5cee8d73b" />


Enter an individual transaction’s details to receive a fraud-risk prediction.

