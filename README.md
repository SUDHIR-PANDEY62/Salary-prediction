# Salary Prediction Streamlit App

This repository contains a salary prediction app built with Streamlit and scikit-learn.

## Files
- `streamlit_app.py` — Streamlit application entry point
- `main.py` — original CLI-based salary prediction script
- `employ_salary.csv` — dataset used for training and prediction
- `requirements.txt` — Python dependencies

## Run locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the app:
   ```bash
   streamlit run streamlit_app.py
   ```

## Deploy on Streamlit Cloud
1. Push this repository to GitHub.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click **New app** and connect your GitHub account.
4. Select this repository and set the main file to `streamlit_app.py`.
5. Deploy the app.

## GitHub Actions
This repository includes a GitHub Actions workflow at `.github/workflows/python-app.yml`.
It automatically runs on push and pull requests to `main` and verifies:
- Python dependency installation
- Syntax checks for `main.py` and `streamlit_app.py`
- Import availability for `pandas`, `scikit-learn`, and `streamlit`

## Notes
- The app uses `employ_salary.csv` from the project root.
- If the dataset file is removed, the app will show an error message.
