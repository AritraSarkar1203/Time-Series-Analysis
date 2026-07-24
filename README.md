# Time Series Analysis of Indian Stock Market

A Python-based time series forecasting project that analyzes six NSE-listed stocks using statistical and deep learning models. The project compares ARIMA and LSTM for stock price prediction, performs volatility and trend analysis, and builds a risk-managed investment portfolio.

## Project Overview

This project covers the complete workflow of financial time series analysis:

- Forecasting stock prices using **ARIMA** and **LSTM**
- Time series preprocessing and stationarity testing
- Feature engineering for deep learning models
- Volatility and trend analysis
- Portfolio construction using risk-aware allocation
- Model comparison using forecasting metrics

The dataset includes daily stock prices from **January 2021 to December 2025** for six major Indian companies across different sectors. :contentReference[oaicite:0]{index=0}

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- TensorFlow / Keras
- statsmodels
- yfinance
- scikit-learn

## Dataset

- Source: Yahoo Finance (`yfinance`)
- Period: January 2021 – December 2025
- Stocks:
  - Reliance Industries
  - HDFC Bank
  - Tata Consultancy Services (TCS)
  - Sun Pharma
  - Hindustan Unilever
  - Maruti Suzuki :contentReference[oaicite:1]{index=1}

## Project Workflow

1. Data Collection
2. Data Preprocessing
3. Stationarity Testing (ADF)
4. ARIMA Forecasting
5. LSTM Forecasting
6. Volatility & Trend Analysis
7. Portfolio Construction
8. Model Evaluation

## Models

### ARIMA
- Statistical time series forecasting
- Automatic parameter selection using AIC
- Forecast confidence intervals

### LSTM
- Deep learning model for sequential prediction
- Uses engineered technical indicators including:
  - Moving Averages
  - RSI
  - MACD
  - Bollinger Bands
  - Log Returns
  - Volume-based features :contentReference[oaicite:2]{index=2}

## Evaluation Metrics

- RMSE
- MAPE

## Results

- LSTM consistently achieved better forecasting accuracy than ARIMA.
- ARIMA remained a strong baseline with faster training and better interpretability.
- An ensemble of both models was used to construct a balanced investment portfolio. :contentReference[oaicite:3]{index=3}

## Future Improvements

- Facebook Prophet
- Temporal Fusion Transformer (TFT)
- PatchTST
- GARCH for volatility forecasting
- Walk-forward validation
- Sentiment analysis integration 

## Repository Structure

```text
Time-Series-Analysis/
│
├── data/                 
├── model/                
├── notebook/             
│
├── app.py                 
├── requirements.txt       
├── Tsa_report.pdf         
├── README.md              
│
└── __pycache__/          
```


This project demonstrates practical applications of machine learning, deep learning, and statistical time series analysis for financial forecasting and portfolio optimization.

## Time Series Analysis - Streamlit Dashboard

This repository contains a Streamlit dashboard (`app.py`) that visualizes forecast, correlation, and volatility data from the `data/` folder.

Quick start (local):

1. Create and activate a Python environment (recommended).
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the app:

```powershell
streamlit run e:\TSA\app.py
```

Deploying to Streamlit Cloud / Streamlit Kit:

- Ensure this repo is pushed to GitHub.
- Streamlit Cloud will automatically install packages from `requirements.txt`.
- If you still see ModuleNotFoundError for `plotly` or other libs, confirm `requirements.txt` exists at the repo root and contains `plotly`.
