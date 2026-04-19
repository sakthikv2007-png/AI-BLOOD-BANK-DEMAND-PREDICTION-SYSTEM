"""
Donor Response Prediction Model
=========================================================
Predicts probability that a donor will accept an emergency request
within a given time window.

Features:
- distance_km
- time_of_day (hour)
- day_of_week
- days_since_last_donation
- total_donations
- historical_response_rate
- urgency_level (encoded)

Usage:
    python train_donor_predictor.py
"""
import numpy as np
import pandas as pd
import os


def generate_synthetic_donor_responses(n_samples: int = 5000) -> pd.DataFrame:
    """Generate synthetic donor response history for training."""
    np.random.seed(42)
    records = []
    urgency_map = {"low": 0, "medium": 1, "high": 2, "critical": 3}

    for _ in range(n_samples):
        distance = np.random.exponential(8)  # most donors < 15 km
        hour = np.random.randint(0, 24)
        dow = np.random.randint(0, 7)
        days_since = np.random.randint(56, 400)
        total_donations = np.random.randint(0, 20)
        historical_rate = np.random.uniform(0.5, 1.0)
        urgency = np.random.choice([0, 1, 2, 3], p=[0.1, 0.3, 0.4, 0.2])

        # Compute probability logistically
        score = (
            - 0.08 * distance
            + 0.3 * historical_rate * 10
            + 0.5 * urgency
            + 0.02 * total_donations
            - 0.5 * (1 if 0 <= hour <= 5 else 0)  # nighttime penalty
            - 0.3 * (1 if dow == 6 else 0)          # Sunday penalty
            + 0.1 * min(days_since / 365, 1)
            - 2
        )
        prob = 1 / (1 + np.exp(-score))
        accepted = int(np.random.random() < prob)

        records.append({
            "distance_km": round(distance, 2),
            "hour": hour,
            "day_of_week": dow,
            "days_since_donation": days_since,
            "total_donations": total_donations,
            "historical_response_rate": round(historical_rate, 2),
            "urgency_level": urgency,
            "accepted": accepted
        })

    return pd.DataFrame(records)


def train_donor_predictor():
    try:
        import xgboost as xgb
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
        import joblib
    except ImportError:
        print("ERROR: Install xgboost, scikit-learn first.")
        return

    print("Generating synthetic donor response data...")
    df = generate_synthetic_donor_responses(5000)

    feature_cols = [
        "distance_km", "hour", "day_of_week", "days_since_donation",
        "total_donations", "historical_response_rate", "urgency_level"
    ]

    X = df[feature_cols]
    y = df["accepted"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=5,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        use_label_encoder=False,
        eval_metric="logloss"
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    print(f"\nAccuracy: {accuracy_score(y_test, preds):.3f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Declined", "Accepted"]))

    out_dir = os.path.dirname(__file__)
    model.save_model(os.path.join(out_dir, "donor_response_model.json"))
    print(f"\nModel saved to {out_dir}/donor_response_model.json")


def predict_response_probability(donor_features: dict) -> float:
    """
    Load trained model and predict probability donor will accept.
    Returns float between 0.0 and 1.0.
    """
    model_path = os.path.join(os.path.dirname(__file__), "donor_response_model.json")
    if not os.path.exists(model_path):
        # Fallback: use historical rate
        return donor_features.get("historical_response_rate", 0.7)

    try:
        import xgboost as xgb
        model = xgb.XGBClassifier()
        model.load_model(model_path)
        X = np.array([[
            donor_features.get("distance_km", 5),
            donor_features.get("hour", 12),
            donor_features.get("day_of_week", 0),
            donor_features.get("days_since_donation", 100),
            donor_features.get("total_donations", 3),
            donor_features.get("historical_response_rate", 0.75),
            donor_features.get("urgency_level", 2),
        ]])
        prob = model.predict_proba(X)[0][1]
        return round(float(prob), 3)
    except Exception as e:
        print(f"Donor predictor error: {e}")
        return donor_features.get("historical_response_rate", 0.7)


if __name__ == "__main__":
    train_donor_predictor()
