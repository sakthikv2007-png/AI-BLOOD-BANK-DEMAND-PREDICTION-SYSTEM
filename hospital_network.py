"""
XGBoost Blood Demand Forecasting - Training Script
=========================================================
Trains a gradient boosting model with feature engineering
for blood demand prediction + disaster risk scoring.

Usage:
    python train_xgboost.py --blood-group A+ --estimators 200

Output:
    ai_models/xgboost_model/xgb_model.json
"""
import argparse
import numpy as np
import pandas as pd
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../../"))


def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer time-series features from date + historical demand."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day_of_month"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Lag features
    for lag in [1, 7, 14, 21]:
        df[f"lag_{lag}"] = df["units_used"].shift(lag)

    # Rolling stats
    for window in [7, 14, 30]:
        df[f"rolling_mean_{window}"] = df["units_used"].shift(1).rolling(window).mean()
        df[f"rolling_std_{window}"] = df["units_used"].shift(1).rolling(window).std()

    df.dropna(inplace=True)
    return df


def generate_synthetic_data(blood_group: str, days: int = 730) -> pd.DataFrame:
    np.random.seed(42)
    base = {"O-": 8, "O+": 25, "A+": 20, "A-": 10,
            "B+": 18, "B-": 9, "AB+": 12, "AB-": 5}.get(blood_group, 10)

    dates = pd.date_range(end=pd.Timestamp.today(), periods=days, freq="D")
    demand = []
    for i, date in enumerate(dates):
        seasonal = 1 + 0.15 * np.sin(2 * np.pi * i / 7)
        monthly = 1 + 0.08 * np.sin(2 * np.pi * i / 30)
        # Festival spike simulation
        festival = 1.3 if (date.month in [10, 11] and date.day <= 15) else 1.0
        noise = np.random.normal(0, 1.2)
        demand.append(max(1, base * seasonal * monthly * festival + noise))

    return pd.DataFrame({"date": dates, "units_used": demand})


def train_xgboost(blood_group: str, n_estimators: int = 200):
    try:
        import xgboost as xgb
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_error, mean_squared_error
    except ImportError:
        print("ERROR: Install xgboost and scikit-learn first.")
        return

    print(f"Training XGBoost for blood group: {blood_group}")
    df = generate_synthetic_data(blood_group)
    df = generate_features(df)

    feature_cols = [
        "day_of_week", "month", "day_of_month", "week_of_year", "is_weekend",
        "lag_1", "lag_7", "lag_14", "lag_21",
        "rolling_mean_7", "rolling_mean_14", "rolling_mean_30",
        "rolling_std_7", "rolling_std_14", "rolling_std_30"
    ]

    X = df[feature_cols]
    y = df["units_used"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, shuffle=False)

    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        early_stopping_rounds=20,
        eval_metric="rmse"
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50
    )

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"\nTest MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    # Feature importance
    importance = dict(zip(feature_cols, model.feature_importances_))
    top = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
    print("\nTop features:", top)

    out_dir = os.path.dirname(__file__)
    model.save_model(os.path.join(out_dir, "xgb_model.json"))
    print(f"\nModel saved to {out_dir}/xgb_model.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blood-group", default="O-")
    parser.add_argument("--estimators", type=int, default=200)
    args = parser.parse_args()
    train_xgboost(args.blood_group, args.estimators)
