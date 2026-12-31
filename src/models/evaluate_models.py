import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_PATH = PROJECT_ROOT / "data" / "processed" / "food_price_ml_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

CATEGORICAL = ["product_name", "product_category", "measurement_unit", "district"]
NUMERIC = [
    "current_week_price", "price_lag_1", "price_lag_2", "price_lag_3",
    "price_lag_4", "price_lag_8", "rolling_mean_4_weeks",
    "rolling_mean_8_weeks", "rolling_std_4_weeks", "rolling_min_4_weeks",
    "rolling_max_4_weeks", "weekly_price_change", "weekly_percentage_change",
    "year", "month", "week_of_year", "quarter", "month_sin", "month_cos",
    "week_sin", "week_cos",
]


def mape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else np.nan


def wape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denominator = np.abs(y_true).sum()
    return float(np.abs(y_true - y_pred).sum() / denominator * 100) if denominator else np.nan


def train():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ML_PATH, parse_dates=["observation_date"])
    available_numeric = [column for column in NUMERIC if column in df.columns]
    features = CATEGORICAL + available_numeric

    unique_dates = np.array(sorted(df["observation_date"].unique()))
    train_end = int(len(unique_dates) * 0.70)
    validation_end = int(len(unique_dates) * 0.85)
    train_dates = set(unique_dates[:train_end])
    validation_dates = set(unique_dates[train_end:validation_end])
    test_dates = set(unique_dates[validation_end:])

    train_df = df[df["observation_date"].isin(train_dates)].copy()
    validation_df = df[df["observation_date"].isin(validation_dates)].copy()
    test_df = df[df["observation_date"].isin(test_dates)].copy()

    X_train = train_df[features]
    y_train = train_df["next_week_price"]
    X_validation = validation_df[features]
    y_validation = validation_df["next_week_price"]
    X_test = test_df[features]
    y_test = test_df["next_week_price"]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, available_numeric),
        ("categorical", categorical_transformer, CATEGORICAL),
    ])

    naive_validation = X_validation["current_week_price"].to_numpy()
    naive_test = X_test["current_week_price"].to_numpy()
    models = {
        "Naive Persistence": None,
        "Linear Regression": Pipeline([("preprocess", preprocessor), ("model", LinearRegression())]),
        "Decision Tree": Pipeline([
            ("preprocess", preprocessor),
            ("model", DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocess", preprocessor),
            ("model", RandomForestRegressor(n_estimators=250, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=42)),
        ]),
        "Extra Trees": Pipeline([
            ("preprocess", preprocessor),
            ("model", ExtraTreesRegressor(n_estimators=250, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=42)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("preprocess", preprocessor),
            ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=8, l2_regularization=1.0, random_state=42)),
        ]),
    }

    # Optional advanced libraries do not prevent the project from running.
    try:
        from catboost import CatBoostRegressor
        cat_features = [features.index(column) for column in CATEGORICAL]
        models["CatBoost"] = CatBoostRegressor(
            iterations=500, learning_rate=0.05, depth=8, l2_leaf_reg=3,
            random_strength=1.0, loss_function="RMSE", cat_features=cat_features,
            verbose=False, random_seed=42, allow_writing_files=False,
        )
    except Exception:
        pass

    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = Pipeline([
            ("preprocess", preprocessor),
            ("model", LGBMRegressor(
                n_estimators=300, learning_rate=0.05, num_leaves=31, max_depth=-1,
                subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1,
            )),
        ])
    except Exception:
        pass

    results = []
    fitted = {}
    predictions_test = {}
    for name, model in models.items():
        start = time.time()
        if name == "Naive Persistence":
            validation_pred = naive_validation
            test_pred = naive_test
            validation_mae = mean_absolute_error(y_validation, validation_pred)
            validation_rmse = mean_squared_error(y_validation, validation_pred) ** 0.5
            validation_r2 = r2_score(y_validation, validation_pred)
        else:
            model.fit(X_train, y_train)
            validation_pred = np.maximum(model.predict(X_validation), 0)
            test_pred = np.maximum(model.predict(X_test), 0)
            validation_mae = mean_absolute_error(y_validation, validation_pred)
            validation_rmse = mean_squared_error(y_validation, validation_pred) ** 0.5
            validation_r2 = r2_score(y_validation, validation_pred)
            fitted[name] = model
        elapsed = time.time() - start
        predictions_test[name] = test_pred
        results.append({
            "model": name,
            "validation_mae": validation_mae,
            "validation_rmse": validation_rmse,
            "validation_r2": validation_r2,
            "test_mae": mean_absolute_error(y_test, test_pred),
            "test_rmse": mean_squared_error(y_test, test_pred) ** 0.5,
            "test_r2": r2_score(y_test, test_pred),
            "test_mape": mape(y_test, test_pred),
            "test_wape": wape(y_test, test_pred),
            "training_seconds": elapsed,
        })

    comparison = pd.DataFrame(results).sort_values("test_mae")
    comparison.to_csv(REPORT_DIR / "model_evaluation.csv", index=False)

    fitted_comparison = comparison[comparison["model"].isin(fitted.keys())]
    best_name = fitted_comparison.iloc[0]["model"]
    best_model = fitted[best_name]

    test_output = test_df[["observation_date", "product_name", "district", "current_week_price", "next_week_price"]].copy()
    test_output["predicted_next_week_price"] = predictions_test[best_name]
    test_output["model"] = best_name
    test_output.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "features": features,
        "categorical_features": CATEGORICAL,
        "numeric_features": available_numeric,
        "training_dates": [str(pd.Timestamp(unique_dates[:train_end][-1]).date())],
        "validation_dates": [str(pd.Timestamp(unique_dates[train_end:validation_end][-1]).date())],
        "test_dates": [str(pd.Timestamp(unique_dates[-1]).date())],
    }
    joblib.dump(artifact, MODEL_DIR / "lankaprice_model.joblib")
    (MODEL_DIR / "best_model.json").write_text(
        json.dumps({"model_name": best_name, "test_metrics": comparison.iloc[0].to_dict()}, indent=2),
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    print(f"Saved best model '{best_name}' to {MODEL_DIR / 'lankaprice_model.joblib'}")
    return comparison


if __name__ == "__main__":
    train()
