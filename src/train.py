# train.py
import os
from preprocess import load_and_preprocess
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import joblib
from evaluate import evaluate_regression
import numpy as np


# 1 Paths

script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, "../data/kidney_function_health.csv")
model_dir = os.path.join(script_dir, "../models")
os.makedirs(model_dir, exist_ok=True)

# 2 Load and preprocess

X_train, X_test, y_train, y_test = load_and_preprocess(data_path)


# 3 Handle NaNs if any

if np.isnan(X_train).any() or np.isnan(y_train).any():
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy="mean")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)
    y_train = np.nan_to_num(y_train)
    y_test = np.nan_to_num(y_test)

# 4 Train Random Forest

rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
joblib.dump(rf, os.path.join(model_dir, "rf_gfr_model.pkl"))
print("Random Forest model saved.")

# 5 Train Gaussian Process safely

kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0)
gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, alpha=1e-2, random_state=42)

try:
    gpr.fit(X_train, y_train)
    joblib.dump(gpr, os.path.join(model_dir, "gpr_gfr_model.pkl"))
    print("Gaussian Process model saved.")
    gpr_fitted = True
except Exception as e:
    print("Warning: GPR fitting failed:", e)
    gpr_fitted = False


# 6 Predictions

y_pred_rf = rf.predict(X_test)
if gpr_fitted:
    y_pred_gpr, y_std_gpr = gpr.predict(X_test, return_std=True)
    y_pred_gpr = y_pred_gpr.ravel()


# 7 Evaluation

evaluate_regression(y_test, y_pred_rf, model_name="Random Forest")
if gpr_fitted:
    evaluate_regression(y_test, y_pred_gpr, model_name="Gaussian Process")

print("\nTraining and evaluation complete!")
