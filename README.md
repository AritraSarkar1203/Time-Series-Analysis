# Time Series Analysis - Streamlit Dashboard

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
