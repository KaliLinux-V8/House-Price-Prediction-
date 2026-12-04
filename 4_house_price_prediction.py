"""
House Price Prediction
Dataset: Kaggle "House Prices - Advanced Regression" train.csv (target SalePrice)
         Works with other CSVs too: --target <column>
Run:  python 4_house_price_prediction.py --data train.csv --target SalePrice
"""
import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


def add_features(df):
    df = df.copy()
    # Ames-specific engineered features (only added if the columns exist)
    if {"TotalBsmtSF", "1stFlrSF", "2ndFlrSF"} <= set(df.columns):
        df["TotalSF"] = df["TotalBsmtSF"].fillna(0) + df["1stFlrSF"] + df["2ndFlrSF"]
    if {"YrSold", "YearBuilt"} <= set(df.columns):
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    if {"YrSold", "YearRemodAdd"} <= set(df.columns):
        df["YearsSinceRemodel"] = df["YrSold"] - df["YearRemodAdd"]
    return df


def build_preprocessor(X):
    num = X.select_dtypes(include=np.number).columns
    cat = X.select_dtypes(exclude=np.number).columns
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def log_target(reg):
    # train on log(price), report in real currency units
    return TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1)


def main(path, target):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ["Id"] if c in df.columns])
    df = df[df[target].notna()]
    if "GrLivArea" in df.columns:  # well-known Ames outliers
        df = df[~((df["GrLivArea"] > 4000) & (df[target] < 300000))]
    df = add_features(df)

    X, y = df.drop(columns=target), df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = build_preprocessor(X_tr)

    base = {
        "Ridge": Ridge(alpha=10),
        "Lasso": Lasso(alpha=0.0005, max_iter=20000),
        "RandomForest": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=500, learning_rate=0.03,
                                                      max_depth=3, subsample=0.8, random_state=42),
    }
    if XGBRegressor:
        base["XGBoost"] = XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4,
                                       subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=-1)

    models = {n: Pipeline([("pre", clone(pre)), ("m", log_target(m))]) for n, m in base.items()}
    # Stacked ensemble
    stack = StackingRegressor(
        estimators=[(n, Pipeline([("pre", clone(pre)), ("m", m)])) for n, m in base.items() if n != "Ridge"],
        final_estimator=Ridge(alpha=1.0), n_jobs=-1)
    models["Stacking"] = log_target(stack)

    kf = KFold(5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, model in models.items():
        cv = -cross_val_score(model, X_tr, y_tr, cv=kf,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rows.append({"model": name, "CV_RMSE": cv.mean(),
                     "test_RMSE": np.sqrt(mean_squared_error(y_te, pred)),
                     "test_MAE": mean_absolute_error(y_te, pred),
                     "test_R2": r2_score(y_te, pred)})
        fitted[name] = model

    res = pd.DataFrame(rows).sort_values("test_RMSE")
    print(res.round(3).to_string(index=False))
    best = res.iloc[0]["model"]
    print(f"\nBest model: {best}")

    pred = fitted[best].predict(X_te)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_te, pred, alpha=0.5)
    lim = [min(y_te.min(), pred.min()), max(y_te.max(), pred.max())]
    plt.plot(lim, lim, "r--")
    plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title(f"{best}: actual vs predicted")
    plt.savefig("house_actual_vs_pred.png", dpi=150, bbox_inches="tight")

    # Feature importance from the Random Forest
    rf_pipe = fitted["RandomForest"]
    names = rf_pipe.named_steps["pre"].get_feature_names_out()
    imp = rf_pipe.named_steps["m"].regressor_.feature_importances_
    top = pd.Series(imp, index=names).nlargest(15)[::-1]
    top.plot(kind="barh", figsize=(7, 6), title="Top 15 features (Random Forest)")
    plt.savefig("house_feature_importance.png", dpi=150, bbox_inches="tight")

    joblib.dump(fitted[best], "house_price_model.joblib")
    print("Saved house_price_model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", default="SalePrice")
    a = ap.parse_args()
    main(a.data, a.target)
