# ============================================================
# HOUSE PRICE PREDICTION
# MODEL TRAINING + 5-FOLD CROSS VALIDATION
# Models: Linear Regression, Lasso, Random Forest, Gradient Boosting
# ============================================================

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path("data/kc_house_data.csv")
MODEL_PATH = Path("models/best_house_price_model.pkl")

NUMERIC_FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "view", "condition", "yr_built"
]
CATEGORICAL_FEATURES = ["zipcode", "waterfront"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Put kc_house_data.csv inside the data folder."
        )

    data = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded: {data.shape[0]:,} rows, {data.shape[1]} columns")

    missing = [c for c in FEATURES + [TARGET] if c not in data.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            "Check that you are using the King County kc_house_data.csv dataset."
        )

    data = data[FEATURES + [TARGET]].copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET])
    data = data[data[TARGET] > 0]

    for col in NUMERIC_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Keep categorical columns consistently represented as strings.
    for col in CATEGORICAL_FEATURES:
        data[col] = data[col].apply(
            lambda value: str(int(value)) if pd.notna(value) else np.nan
        )

    X = data[FEATURES]
    y = np.log1p(data[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    algorithms = {
        "Linear Regression": LinearRegression(),
        "Lasso Regression": Lasso(alpha=0.001, max_iter=10000),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05,
            max_depth=3, random_state=42
        )
    }

    results = {}
    best_score = float("inf")
    best_name = None
    best_pipeline = None

    print("\n5-FOLD CROSS-VALIDATION (lower log-RMSE is better)")
    print("-" * 60)

    for name, algorithm in algorithms.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", algorithm)
        ])
        scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=5, scoring="neg_root_mean_squared_error",
            n_jobs=1
        )
        cv_rmse = float(-scores.mean())
        results[name] = cv_rmse
        print(f"{name:22s}: {cv_rmse:.5f}")

        if cv_rmse < best_score:
            best_score = cv_rmse
            best_name = name
            best_pipeline = pipeline

    print(f"\nTraining selected model: {best_name}")
    best_pipeline.fit(X_train, y_train)

    predicted_log = best_pipeline.predict(X_test)
    predictions = np.maximum(0, np.expm1(predicted_log))
    actual_prices = np.expm1(y_test)

    mae = mean_absolute_error(actual_prices, predictions)
    rmse = np.sqrt(mean_squared_error(actual_prices, predictions))
    r2 = r2_score(actual_prices, predictions)

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }

    print("\nHELD-OUT TEST SET PERFORMANCE")
    print("-" * 60)
    print(f"MAE : ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R2  : {r2:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    package = {
        "model": best_pipeline,
        "best_model_name": best_name,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "metrics": metrics,
        "cv_results": results
    }
    joblib.dump(package, MODEL_PATH)
    print(f"\nSaved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
