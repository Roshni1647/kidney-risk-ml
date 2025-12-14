# evaluate.py
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def gfr_to_risk(gfr):
    """Convert GFR to risk % and category"""
    if gfr >= 90:
        return 10, "Low Risk"
    elif gfr >= 60:
        return 30, "Mild Risk"
    elif gfr >= 30:
        return 55, "Moderate Risk"
    elif gfr >= 15:
        return 80, "Severe Risk"
    else:
        return 95, "Critical"

def evaluate_regression(y_true, y_pred, model_name="Model"):
    """Evaluate regression: metrics, sample predictions, residuals"""
    y_true = np.array(y_true).ravel()
    y_pred = np.array(y_pred).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape}, y_pred {y_pred.shape}")

    # Regression metrics
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5  # Compatible with older sklearn
    r2 = r2_score(y_true, y_pred)

    print(f"\n--- {model_name} Evaluation ---")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²  : {r2:.2f}\n")

    # Print first 5 sample predictions with risk %
    print("Sample Predictions (first 5):")
    for i in range(min(5, len(y_true))):
        risk_pct, category = gfr_to_risk(y_pred[i])
        print(f"Actual GFR: {y_true[i]:.2f}, Predicted GFR: {y_pred[i]:.2f}, Risk %: {risk_pct}, Category: {category}")

    # Residual plot
    residuals = y_true - y_pred
    plt.figure(figsize=(6,4))
    plt.scatter(y_true, residuals, color='blue')
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel("Actual GFR")
    plt.ylabel("Residuals")
    plt.title(f"{model_name} Residuals")
    plt.show()

# ----------------------------
# Standalone test
# ----------------------------
if __name__ == "__main__":
    import numpy as np
    y_true = np.array([100, 85, 60, 40, 20])
    y_pred_rf = np.array([95, 80, 62, 38, 18])
    y_pred_gpr = np.array([98, 82, 59, 42, 22])

    evaluate_regression(y_true, y_pred_rf, model_name="Random Forest Test")
    evaluate_regression(y_true, y_pred_gpr, model_name="Gaussian Process Test")
