Kidney GFR Risk Prediction
This project predicts Glomerular Filtration Rate (GFR) and estimates the risk of kidney disease based on patient medical features. It uses Random Forest and Gaussian Process Regressor (GPR) models trained on a CKD dataset. An interactive Tkinter GUI allows entering patient details and viewing predicted GFR, risk percentage, and risk category instantly.
Features
Predicts GFR from patient features:
Creatinine, BUN, Urine Output, Diabetes, Hypertension, Age, Protein in Urine, Medication
Calculates risk percentage and category based on predicted GFR:
Low Risk, Mild Risk, Moderate Risk, Severe Risk, Critical
Supports two ML models:
Random Forest Regressor
Gaussian Process Regressor (optional)
Interactive Tkinter GUI for live predictions
Optional model evaluation: MAE, RMSE, R², sample predictions
Project Structure
kidney-risk-ml/
│
├─ data/                   # Raw and processed datasets
│   └─ kidney_function_health.csv
├─ models/                 # Saved trained models (.pkl)
│   ├─ rf_gfr_model.pkl
├─ src/
│   ├─ train.py            # Train and save ML models
│   ├─ evaluate.py         # Evaluate models, print metrics, sample predictions
│   └─ gui_predict.py      # Interactive GUI for predicting GFR and risk
├─ requirements.txt        # Python dependencies
└─ README.md
Installation
Clone this repository:
git clone <repository_url>
cd kidney-risk-ml
(Optional) Create a virtual environment:
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
Install dependencies:
pip install -r requirements.txt
Usage
1. Train Models
python src/train.py
Trains Random Forest and Gaussian Process regressors
Saves models in models/ folder
2. Evaluate Models
python src/evaluate.py
Prints MAE, RMSE, R²
Shows sample predictions with GFR, risk %, and category
3. GUI for Predictions
python src/gui_predict.py
How it works:
Enter patient details in the text boxes:
Creatinine, BUN, Urine Output, Diabetes (0/1), Hypertension (0/1),
Age, Protein in Urine, Medication (0/1)
Click Predict Risk
The GUI predicts GFR based on the entered features using the trained models
Calculates risk percentage and category from the predicted GFR
Displays predictions for both Random Forest and Gaussian Process (if GPR is available)
Example GUI Output:
Random Forest Prediction:
GFR: 62.00, Risk %: 30, Category: Mild Risk

Gaussian Process Prediction:
GFR: 59.00, Risk %: 55, Category: Moderate Risk
Notes
Models must be trained before using the GUI
Default values are pre-filled in GUI text boxes for convenience
If the Gaussian Process model is not available, GUI shows only Random Forest predictions
Works with Python 3.10+ and scikit-learn 1.8.0
License
This project is for educational purposes and internship portfolio use