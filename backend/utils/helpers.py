import json
import joblib
import os
from datetime import datetime
import pickle
from tensorflow.keras.models import load_model

def save_model_artifacts(model, scaler, label_encoders, metrics, filepath):
    #create directory if not exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    #save model
    model.save(f"{filepath}_model.h5")
    print(f" Model saved to: {filepath}_model.h5")

    #save scaler
    joblib.dump(scaler, f"{filepath}_scaler.pkl")
    print(f" Scaler saved to: {filepath}_scaler.pkl")
    
    #save label encoders
    with open(f"{filepath}_label_encoders.pkl", 'wb') as f:
        pickle.dump(label_encoders, f)
    print(f" Label encoders saved to: {filepath}_label_encoders.pkl")

    #save metrics
    with open(f"{filepath}_metrics.json", 'w') as f:                  # TAK PAHAMMMM
        #convert numpy types to python types for json
        metrics_json = {k: float(v) if hasattr(v, 'item') else v
                        for k, v in metrics.items()}
        json.dump(metrics_json, f, indent=2)
    print(f" Metrics saved to: {filepath}_metrics.json")

def load_model_artifacts(filepath):

    model = load_model(f"{filepath}_model.h5")
    print(f" Model loaded from: {filepath}_model.h5")   

    scaler = joblib.load(f"{filepath}_scaler.pkl")
    print(f" Scaler loaded from: {filepath}_scaler.pkl")

    with open(f"{filepath}_label_encoders.pkl", 'rb') as f:
        label_encoders = pickle.load(f)
    print(f" Label encoders loaded from: {filepath}_label_encoders.pkl")

    with open(f"{filepath}_metrics.json", 'r') as f:
        metrics = json.load(f)
    print(f" Metrics loaded from: {filepath}_metrics.json")

    return model, scaler, label_encoders, metrics
    
def format_timestamp(timestamp):
    #format timestamp utk display
    if isinstance(timestamp, str):
        dt = datetime.fromisoformat(timestamp)
    else:
        dt = timestamp

    return dt.strftime("%Y-%m-%d %H:%M:%S")           

def calculate_severity(confidence, attack_type):
    #critical attack types
    critical_attacks = ['DDoS', 'Brute Force', 'R2L']

    if attack_type in critical_attacks and confidence > 0.9:
        return 'critical'
    elif confidence > 0.95:
        return 'high'
    elif confidence > 0.8:
        return 'medium'
    else:
        return 'low'
    
def preprocess_new_data(raw_data, scaler, label_encoders):
    #preprocess new data for inference using saved preprocessors
    import pandas as pd
    import numpy as np

    if not isinstance(raw_data, pd.DataFrame):
        columns = [ 'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
            'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
            'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
            'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
            'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
            'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
            'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
            'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
            'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
            'dst_host_serror_rate', 'dst_host_srv_serror_rate',
            'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
        ]                                                    # tgk balik column
        df = pd.DataFrame([raw_data], columns=columns)
    else:
        df = raw_data.copy()

    #encode categorical features using saved encoders
    categorical_columns = ['protocol_type', 'service', 'flag']
    for col in categorical_columns:
        if col in df.columns and col in label_encoders:
            #use saved encoder (utk transform only, bukan fit!)
            df[col] = label_encoders[col].transform(df[col])

    #normalize using saved scaler
    df_scaled = scaler.transform(df)

    #reshape for cnn 
    X_cnn = df_scaled.reshape(df_scaled.shape[0], 1, df_scaled.shape[1])
    X_cnn = np.repeat(X_cnn, 10, axis=1)

    return X_cnn
