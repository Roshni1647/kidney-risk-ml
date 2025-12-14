import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
path="kidney_function_health.csv"
def load_and_preprocess(path):
    # Load raw data
    df = pd.read_csv(path)

    # Drop leakage / low-impact features
    df = df.drop(columns=['CKD_Status', 'Water_Intake'])

    # Separate features and target
    X = df.drop(columns=['GFR'])
    y = df['GFR']

    # Encode categorical variables
    X = pd.get_dummies(X, drop_first=True)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test
