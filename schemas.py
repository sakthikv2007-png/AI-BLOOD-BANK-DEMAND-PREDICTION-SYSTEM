"""
Prediction Service
- LSTM: sequential demand forecasting using Keras
- XGBoost: feature-based demand prediction
Both models fall back to trend-based estimates if no saved model exists.
"""
import numpy as np
from datetime import datetime, timedelta
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), "../../ai_models")


def run_lstm_forecast(history: list, days_ahead: int) -> list:
    """
    LSTM-based time-series forecasting.
    Uses a sliding window over historical demand to predict future demand.
    Falls back to moving average if trained model not found.
    """
    values = [h.get("units_used", 10) for h in history]
    values = values[-60:] if len(values) >= 60 else values

    model_path = os.path.join(MODEL_DIR, "lstm", "lstm_model.h5")

    if os.path.exists(model_path):
        return _run_trained_lstm(values, days_ahead, model_path)
    else:
        return _lstm_fallback(values, days_ahead)


def run_xgboost_forecast(history: list, days_ahead: int) -> list:
    """
    XGBoost feature-based forecasting.
    Features: day_of_week, month, lag_7, lag_14, rolling_mean_7.
    """
    values = [h.get("units_used", 10) for h in history]
    model_path = os.path.join(MODEL_DIR, "xgboost_model", "xgb_model.json")

    if os.path.exists(model_path):
        return _run_trained_xgboost(values, days_ahead, model_path)
    else:
        return _xgboost_fallback(values, days_ahead)


def _run_trained_lstm(values: list, days_ahead: int, model_path: str) -> list:
    try:
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler()
        arr = np.array(values).reshape(-1, 1)
        scaled = scaler.fit_transform(arr)

        model = tf.keras.models.load_model(model_path)
        window = 14
        seq = scaled[-window:].reshape(1, window, 1)

        predictions = []
        for _ in range(days_ahead):
            pred = model.predict(seq, verbose=0)
            predictions.append(float(scaler.inverse_transform(pred.reshape(-1, 1))[0][0]))
            seq = np.append(seq[:, 1:, :], pred.reshape(1, 1, 1), axis=1)

        return predictions
    except Exception as e:
        print(f"LSTM model inference failed: {e}. Using fallback.")
        return _lstm_fallback(values, days_ahead)


def _run_trained_xgboost(values: list, days_ahead: int, model_path: str) -> list:
    try:
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(model_path)

        predictions = []
        extended = list(values)
        base_date = datetime.utcnow()

        for i in range(days_ahead):
            future_date = base_date + timedelta(days=i + 1)
            lag7 = extended[-7] if len(extended) >= 7 else np.mean(extended)
            lag14 = extended[-14] if len(extended) >= 14 else np.mean(extended)
            roll7 = np.mean(extended[-7:]) if len(extended) >= 7 else np.mean(extended)

            features = np.array([[
                future_date.weekday(),
                future_date.month,
                future_date.day,
                lag7,
                lag14,
                roll7
            ]])
            dmatrix = xgb.DMatrix(features)
            pred = booster.predict(dmatrix)[0]
            predictions.append(float(max(0, pred)))
            extended.append(pred)

        return predictions
    except Exception as e:
        print(f"XGBoost inference failed: {e}. Using fallback.")
        return _xgboost_fallback(values, days_ahead)


def _lstm_fallback(values: list, days_ahead: int) -> list:
    """Exponential smoothing fallback for LSTM."""
    alpha = 0.3
    smoothed = values[0]
    for v in values:
        smoothed = alpha * v + (1 - alpha) * smoothed

    trend = 0.0
    if len(values) >= 14:
        trend = (np.mean(values[-7:]) - np.mean(values[-14:-7])) / 7

    predictions = []
    for i in range(days_ahead):
        import random
        noise = random.uniform(-1.5, 1.5)
        pred = max(0, smoothed + trend * (i + 1) + noise)
        predictions.append(round(pred, 1))
    return predictions


def _xgboost_fallback(values: list, days_ahead: int) -> list:
    """Rolling mean fallback for XGBoost."""
    window = min(7, len(values))
    base = np.mean(values[-window:]) if values else 10.0
    predictions = []
    for i in range(days_ahead):
        import random
        seasonal = 1 + 0.1 * np.sin(2 * np.pi * i / 7)  # weekly seasonality
        noise = random.uniform(-2, 2)
        pred = max(0, base * seasonal + noise)
        predictions.append(round(pred, 1))
    return predictions
