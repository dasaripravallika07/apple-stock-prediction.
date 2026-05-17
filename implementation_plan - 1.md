# Apple Stock Price Prediction Web Application

This document outlines the implementation plan for building an end-to-end Machine Learning web application to predict Apple (AAPL) stock prices, as requested in the task description.

## Goal Description

The goal is to develop a complete ML pipeline and a simple user interface to predict AAPL stock prices. The project will cover data gathering, exploratory data analysis (EDA), data preprocessing, model building, evaluation, and finally, deployment as a web application.

## Proposed Stack
*   **Language**: Python
*   **Data Collection**: `yfinance` (to fetch historical stock data)
*   **Data Manipulation & EDA**: `pandas`, `numpy`, `matplotlib`, `seaborn`
*   **Machine Learning**: `scikit-learn` (Random Forest Regressor)
*   **Web Framework**: `Streamlit` (ideal for building quick, interactive data and ML web apps)

## User Review Required

> [!IMPORTANT]
> Please review the proposed technology stack and the implementation phases below. Streamlit is chosen for the web application framework because it allows for rapid development of data-focused interfaces, perfectly fitting the "basic application development" requirement. If you prefer a different framework (like a Next.js web app with a separate Python backend), please let me know.

## Open Questions

> [!NOTE]
> 1. Do you have a specific Machine Learning model you would like to use (e.g., LSTM, ARIMA, Random Forest)? I am proposing a Random Forest Regressor for its robustness and ease of implementation for baseline results.
> 2. What timeframe of historical data should we use for training? (e.g., the last 5 years, 10 years). I plan to default to the last 10 years.

## Proposed Changes

We will create a new Python project in the workspace with the following structure:

### Project Setup and Dependencies

#### [NEW] requirements.txt
This file will list all necessary Python packages: `streamlit`, `yfinance`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`.

### Web Application and ML Logic

#### [NEW] app.py
This will be the main Streamlit application file, containing both the ML pipeline and UI logic for simplicity in this assessment. It will:
1.  **Data Fetching**: Download AAPL data using `yfinance`.
2.  **Exploratory Data Analysis (EDA)**: Show interactive charts of historical closing prices and volume.
3.  **Data Preprocessing**: Handle missing values, create features (e.g., moving averages like MA50, MA200), and prepare train/test splits.
4.  **Model Building**: Train a Scikit-Learn `RandomForestRegressor` on historical data.
5.  **Model Evaluation**: Display the model's performance metrics (RMSE, MAE) and a plot comparing actual vs. predicted prices on the test set.
6.  **User Interface**: Provide a sidebar for configuration and a main panel for visualizing the data and predictions.

## Verification Plan

### Manual Verification
1.  Install dependencies using `pip install -r requirements.txt`.
2.  Run the Streamlit application using `streamlit run app.py`.
3.  Verify that the web page loads correctly in the browser.
4.  Verify that historical data charts are rendered correctly in the EDA section.
5.  Verify that the model trains and evaluation metrics are displayed.
6.  Verify that the actual vs. predicted plot is rendered and looks reasonable.
