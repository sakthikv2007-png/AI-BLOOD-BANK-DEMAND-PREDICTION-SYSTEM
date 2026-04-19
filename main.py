"""
LSTM Blood Demand Forecasting - Training Script
=========================================================
Train a Keras LSTM model on historical blood usage data.

Usage:
    python train_lstm.py --blood-group O- --epochs 50

Output:
    ai_models/lstm/lstm_model.h5
    ai_models/lstm/scaler.pkl
"""
import argparse
import numpy as np
import pandas as pd
import joblib
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../../"))


def generate_synthetic_data(blood_group: str, days: int = 365) -> pd.DataFrame:
    """Generate synthetic historical demand data for training."""
    import random
    np.random.seed(42)
    base_demand = {
        "O-": 8, "O+": 25, "A+": 20, "A-": 10,
        "B+": 18, "B-": 9, "AB+": 12, "AB-": 5
    }.get(blood_group, 10)

    dates = pd.date_range(end=pd.Timestamp.today(), periods=days, freq="D")
    demand = []
    for i, date in enumerate(dates):
        # Weekly seasonality
        seasonal = 1 + 0.2 * np.sin(2 * np.pi * i / 7)
        # Monthly trend
        monthly = 1 + 0.1 * np.sin(2 * np.pi * i / 30)
        noise = np.random.normal(0, 1.5)
        value = max(1, base_demand * seasonal * monthly + noise)
        demand.append(round(value, 1))

    return pd.DataFrame({"date": dates, "units_used": demand})


def create_sequences(data: np.ndarray, window: int):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i + window])
        y.append(data[i + window])
    return np.array(X), np.array(y)


def train_lstm(blood_group: str, epochs: int = 50, window: int = 14):
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from sklearn.preprocessing import MinMaxScaler
    except ImportError:
        print("ERROR: Install tensorflow and scikit-learn first.")
        return

    print(f"Training LSTM for blood group: {blood_group}")
    df = generate_synthetic_data(blood_group)
    values = df["units_used"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    X, y = create_sequences(scaled.flatten(), window)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(window, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    print(model.summary())

    early_stop = tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=16,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )

    # Evaluate
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    preds = scaler.inverse_transform(model.predict(X_test).reshape(-1, 1))
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    rmse = np.sqrt(np.mean((preds - actual) ** 2))
    print(f"\nTest MAE: {test_mae:.2f} | RMSE: {rmse:.2f}")

    # Save
    out_dir = os.path.join(os.path.dirname(__file__))
    os.makedirs(out_dir, exist_ok=True)
    model.save(os.path.join(out_dir, "lstm_model.h5"))
    joblib.dump(scaler, os.path.join(out_dir, "scaler.pkl"))
    print(f"\nModel saved to {out_dir}/lstm_model.h5")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blood-group", default="O-", help="Blood group to train on")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    train_lstm(args.blood_group, args.epochs)
