# House Price Prediction — Streamlit Website

A beginner-friendly machine-learning website built with Python, Scikit-learn and Streamlit.

## 1. Requirements

- Python 3.10–3.13 recommended
- Visual Studio Code
- The King County `kc_house_data.csv` dataset

## 2. Add your dataset

Copy your `kc_house_data.csv` file into the `data` folder.

The CSV must contain these columns:

- `price`
- `bedrooms`
- `bathrooms`
- `sqft_living`
- `sqft_lot`
- `floors`
- `view`
- `condition`
- `yr_built`
- `zipcode`
- `waterfront`

The original King County dataset normally includes these columns.

## 3. Open in VS Code

Extract the ZIP file, then open the extracted `House_Price_Prediction` folder in VS Code.

Open Terminal → New Terminal.

### Windows PowerShell

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell does not allow activation, use the Command Prompt terminal:

```cmd
venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Train the model

```bash
python train_model.py
```

This compares Linear Regression, Lasso, Random Forest and Gradient Boosting using 5-fold cross-validation, evaluates the selected model on a held-out test set, and saves it in `models`.

## 5. Start the website

```bash
streamlit run app.py
```

Open the local address shown in the terminal, usually:

http://localhost:8501

## 6. Important notes

- The ZIP includes the application code, not the full King County dataset.
- You must add your own `kc_house_data.csv` to the `data` folder.
- The dataset contains King County, Washington, USA house-sale prices, so the displayed estimates are in US dollars.
- The model is a learning/demo project and is not a professional property valuation tool.
- Retrain the model whenever you change the training dataset or features.
