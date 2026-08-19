import pandas as pd
import numpy as np
import joblib
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def run_pipeline():
    print("=== STEP 1: Loading Data ===")
    df = pd.read_csv('Thales_Group_Manufacturing.csv')
    print(f"Dataset Shape: {df.shape}")

    print("\n=== STEP 2: Time-based Ordering & Preprocessing ===")
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Timestamp'], format='%d-%m-%Y %H:%M:%S')
    df = df.sort_values('Datetime').reset_index(drop=True)

    # Encode categorical variable
    mode_encoder = LabelEncoder()
    df['Operation_Mode_Enc'] = mode_encoder.fit_transform(df['Operation_Mode'])

    print("\n=== STEP 3: Feature Engineering ===")
    # 1. Energy Efficiency Ratio (Output relative to energy input)
    df['Energy_Efficiency_Ratio'] = df['Production_Speed_units_per_hr'] / (df['Power_Consumption_kW'] + 1e-5)
    
    # 2. Error-to-Output Ratio
    df['Error_To_Output_Ratio'] = df['Error_Rate_%'] / (df['Production_Speed_units_per_hr'] + 1e-5)
    
    # 3. 6G Network Reliability Score (Penalty for latency & packet loss)
    df['Network_Reliability_Score'] = 100 - (df['Network_Latency_ms'] * 0.5 + df['Packet_Loss_%'] * 10)
    
    # 4. Sensor Stability Index (Penalty for elevated temperature & vibration)
    df['Sensor_Stability_Index'] = 100 - (df['Temperature_C'] * 0.4 + df['Vibration_Hz'] * 5)

    # Save processed CSV for Streamlit web app
    df.to_csv('data/processed_edupro.csv', index=False)
    print("Processed dataset saved to 'data/processed_edupro.csv'")

    print("\n=== STEP 4: Statistical Validation (ANOVA) ===")
    for col in ['Production_Speed_units_per_hr', 'Error_Rate_%', 'Power_Consumption_kW']:
        high = df[df['Efficiency_Status'] == 'High'][col]
        med = df[df['Efficiency_Status'] == 'Medium'][col]
        low = df[df['Efficiency_Status'] == 'Low'][col]
        f_val, p_val = stats.f_oneway(high, med, low)
        print(f"{col} -> ANOVA F-Statistic: {f_val:.2f}, p-value: {p_val:.4e}")

    print("\n=== STEP 5: Model Training & Artifact Export ===")
    feature_cols = [
        'Temperature_C', 'Vibration_Hz', 'Power_Consumption_kW', 
        'Network_Latency_ms', 'Packet_Loss_%', 'Quality_Control_Defect_Rate_%', 
        'Production_Speed_units_per_hr', 'Predictive_Maintenance_Score', 'Error_Rate_%',
        'Operation_Mode_Enc', 'Energy_Efficiency_Ratio', 'Error_To_Output_Ratio',
        'Network_Reliability_Score', 'Sensor_Stability_Index'
    ]

    X = df[feature_cols]
    y = df['Efficiency_Status']

    # Stratified Train-Test Split to preserve class distributions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest with class_weight='balanced' to handle target imbalance
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
    model.fit(X_train_scaled, y_train)

    # Evaluation
    y_pred = model.predict(X_test_scaled)
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Export Model Artifacts
    joblib.dump(model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(mode_encoder, 'encoder.pkl')
    print("Model artifacts successfully saved ('model.pkl', 'scaler.pkl', 'encoder.pkl').")

if __name__ == '__main__':
    run_pipeline()