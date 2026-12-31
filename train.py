"""Will the price rise more than 5% next month? Compare models and keep the best."""
import pickle
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from features import make_features

df = pd.read_csv("clean.csv", parse_dates=["date"]).dropna(subset=["next"]).sort_values("date")
markets, items = sorted(df["market"].unique()), sorted(df["item"].unique())
X = make_features(df, markets, items)
y = (df["next"] / df["price"] - 1 > 0.05).astype(int)

# Oldest 85% of the time for training, newest for testing (one empty month between)
cut = df["date"].quantile(0.85)
train, test = df["date"] < cut, df["date"] > cut
print("Share of price rises:", round(y.mean(), 3))

models = {
    "Logistic Regression (baseline)": (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        {"logisticregression__C": [0.1, 1, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=42, class_weight="balanced"),
        {"n_estimators": [200, 400], "max_depth": [6, 12, None], "min_samples_leaf": [5, 20]}),
    "XGBoost": (XGBClassifier(random_state=42),
        {"n_estimators": [100, 300], "max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1]}),
    "LightGBM": (LGBMClassifier(random_state=42, verbose=-1, class_weight="balanced"),
        {"n_estimators": [100, 300], "num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1]}),
    "CatBoost": (CatBoostClassifier(random_state=42, verbose=0, auto_class_weights="Balanced"),
        {"iterations": [200, 500], "depth": [4, 6, 8], "learning_rate": [0.03, 0.1]}),
}

rows, fitted = [], {}
for name, (model, grid) in models.items():
    print("Training", name)
    s = RandomizedSearchCV(model, grid, n_iter=8 if len(grid) > 1 else 3,
                           scoring="average_precision", cv=TimeSeriesSplit(4), random_state=42)
    s.fit(X[train], y[train])
    fitted[name] = s.best_estimator_
    p = s.predict_proba(X[test])[:, 1]
    pred = (p >= 0.5).astype(int)
    rows.append({"model": name, "cv_pr_auc": s.best_score_,
                 "accuracy": accuracy_score(y[test], pred),
                 "precision": precision_score(y[test], pred, zero_division=0),
                 "recall": recall_score(y[test], pred), "f1": f1_score(y[test], pred),
                 "roc_auc": roc_auc_score(y[test], p),
                 "pr_auc": average_precision_score(y[test], p)})
    print(name, s.best_params_, "\n", confusion_matrix(y[test], pred))

results = pd.DataFrame(rows).round(3)
results.to_csv("results.csv", index=False)
print(results.to_string(index=False))

# Choose by cross-validation, not by the test scores
best = results.loc[results["cv_pr_auc"].idxmax(), "model"]
print("Best model:", best)
with open("model.pkl", "wb") as f:
    pickle.dump({"model": fitted[best], "name": best, "markets": markets, "items": items}, f)
