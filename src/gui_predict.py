import tkinter as tk
from tkinter import messagebox
import numpy as np
import joblib
import os

# -----------------------------
# Load Models
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(script_dir, "../models")

# Random Forest
rf_model_path = os.path.join(model_dir, "rf_gfr_model.pkl")
rf = joblib.load(rf_model_path)

# Gaussian Process (optional)
gpr_model_path = os.path.join(model_dir, "gpr_gfr_model.pkl")
try:
    gpr = joblib.load(gpr_model_path)
    gpr_loaded = True
except:
    gpr_loaded = False

# -----------------------------
# Risk Mapping
# -----------------------------
def gfr_to_risk(gfr):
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

# -----------------------------
# GUI Setup
# -----------------------------
root = tk.Tk()
root.title("Kidney GFR Risk Predictor")

# 9 features used in training
features_list = [
    "Creatinine",
    "BUN",
    "GFR (if used in model)",
    "Urine_Output",
    "Diabetes (0/1)",
    "Hypertension (0/1)",
    "Age",
    "Protein_in_Urine",
    "Medication (0/1)"
]

# Default values for convenience
default_values = [1.0, 20, 90, 1500, 0, 0, 50, 0, 0]

# 1️⃣ Result variable defined BEFORE predict function
result_var = tk.StringVar()

# 2️⃣ Create input entries
entries = []
for i, feature in enumerate(features_list):
    tk.Label(root, text=feature).grid(row=i, column=0, padx=5, pady=5, sticky='w')
    e = tk.Entry(root)
    e.grid(row=i, column=1, padx=5, pady=5)
    e.insert(0, str(default_values[i]))
    entries.append(e)

# -----------------------------
# Predict Function
# -----------------------------
def predict_gfr():
    try:
        features = []
        for entry in entries:
            val = entry.get()
            if val.strip() == "":
                raise ValueError("All fields must be filled with numeric values")
            features.append(float(val))
        features = np.array(features).reshape(1, -1)

        # Random Forest prediction
        y_pred_rf = rf.predict(features)[0]
        rf_risk_pct, rf_category = gfr_to_risk(y_pred_rf)

        result_text = f"Random Forest Prediction:\nGFR: {y_pred_rf:.2f}, Risk %: {rf_risk_pct}, Category: {rf_category}"

        # Gaussian Process prediction
        if gpr_loaded:
            y_pred_gpr = gpr.predict(features)[0]
            gpr_risk_pct, gpr_category = gfr_to_risk(y_pred_gpr)
            result_text += f"\n\nGaussian Process Prediction:\nGFR: {y_pred_gpr:.2f}, Risk %: {gpr_risk_pct}, Category: {gpr_category}"

        result_var.set(result_text)

    except ValueError as ve:
        messagebox.showerror("Input Error", str(ve))
    except Exception as e:
        messagebox.showerror("Error", str(e))

# -----------------------------
# Predict Button
# -----------------------------
tk.Button(root, text="Predict Risk", command=predict_gfr).grid(
    row=len(features_list), column=0, columnspan=2, pady=10
)

# -----------------------------
# Result Display
# -----------------------------
tk.Label(root, textvariable=result_var, fg="blue", justify="left").grid(
    row=len(features_list)+1, column=0, columnspan=2, pady=10
)

root.mainloop()
