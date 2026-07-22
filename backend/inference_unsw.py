import os
import sys
import json
import pickle
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =================================================
# UNSW FEATURE COLUMNS
# =================================================
UNSW_FEATURE_COLUMNS = [
    'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes',
    'rate', 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt',
    'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt',
    'synack', 'ackdat', 'smean', 'dmean', 'trans_depth', 'response_body_len',
    'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm',
    'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
    'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports'
]

class UNSWAnomalyDetector:
    # Class for loading trained UNSW-NB15 CNN-GRU model and detecting network anomalies.
    def __init__(self, model_path=None, scaler_path=None, encoder_path=None, metrics_path=None):
        # Initialize detector by loading trained model and preprocessors.
        if model_path is None:
            model_path = "models/saved_models/unsw/unsw_cnn_gru_model.h5"

        if scaler_path is None:
            scaler_path = "models/saved_models/unsw/unsw_scaler.pkl"

        if encoder_path is None:
            encoder_path = "models/saved_models/unsw/unsw_label_encoders.pkl"

        if metrics_path is None:
            metrics_path = "models/saved_models/unsw/unsw_metrics.json"

        self.model_path = model_path
        self.scaler_path = scaler_path
        self.encoder_path = encoder_path
        self.metrics_path = metrics_path

        # Load all artifacts
        self.model = load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

        with open(self.encoder_path, "rb") as f:
            self.label_encoders = pickle.load(f)

        with open(self.metrics_path, "r") as f:
            self.metrics = json.load(f)

        print("\n" + "=" * 60)
        print("UNSW-NB15 ANOMALY DETECTOR INITIALIZED")
        print("=" * 60)
        print("Model loaded successfully!")
        print("\n============================================================")
        print("MODEL PERFORMANCE METRICS")
        print("============================================================")
        print(f"Accuracy             : {self.metrics['accuracy']:.4f} ({self.metrics['accuracy'] * 100:.2f}%)")
        print(f"Precision            : {self.metrics['precision']:.4f} ({self.metrics['precision'] * 100:.2f}%)")
        print(f"Recall               : {self.metrics['recall']:.4f} ({self.metrics['recall'] * 100:.2f}%)")
        print(f"F1-Score             : {self.metrics['f1_score']:.4f} ({self.metrics['f1_score'] * 100:.2f}%)")
        print(f"Average Prediction   : {self.metrics['ave_prediction_time_ms']:.4f} ms")
        print("============================================================")
        print("=" * 60)

    def preprocess_single(self, row):
        # Preprocess one UNSW-NB15 network connection before prediction.
        if isinstance(row, dict):
            df = pd.DataFrame([row])

        elif isinstance(row, pd.Series):
            df = pd.DataFrame([row])

        else:
            df = pd.DataFrame([row], columns=UNSW_FEATURE_COLUMNS)

        # Keep only 42 UNSW input features
        df = df[UNSW_FEATURE_COLUMNS].copy()

        # Encode categorical columns
        for col in ['proto', 'service', 'state']:
            df[col] = df[col].astype(str)

            known_classes = set(self.label_encoders[col].classes_)

            df[col] = df[col].apply(
                lambda x: x if x in known_classes else self.label_encoders[col].classes_[0]
            )

            df[col] = self.label_encoders[col].transform(df[col])

        # Scale features
        df_scaled = self.scaler.transform(df)

        # Repeat single row 10 times to match CNN-GRU input shape
        X = np.repeat(df_scaled.reshape(1, 1, 42), 10, axis=1)

        return X

    def predict(self, traffic_data, threshold=0.5):
        # Predict whether UNSW-NB15 traffic is normal or anomalous.
        X_preprocessed = self.preprocess_single(traffic_data)
        probabilities = self.model.predict(X_preprocessed, verbose=0)
        predictions = (probabilities > threshold).astype(int)

        return predictions, probabilities

    def predict_single(self, row, threshold=0.5):
        # Predict one UNSW-NB15 network connection.
        pred, prob = self.predict(row, threshold)
        pred_value = int(pred[0][0]) if len(pred.shape) > 1 else int(pred[0])
        prob_value = float(prob[0][0]) if len(prob.shape) > 1 else float(prob[0])

        return {
            'is_anomaly': bool(pred_value),
            'confidence': prob_value,
            'prediction': 'ANOMALY' if pred_value == 1 else 'NORMAL'
        }

    def predict_batch(self, traffic_data_list, threshold=0.5):
        # Predict multiple UNSW-NB15 network connections.
        results = []

        for i, row in enumerate(traffic_data_list):
            result = self.predict_single(row, threshold)
            result['index'] = i
            results.append(result)

        return results

    def get_model_info(self):
        # Get information about the loaded UNSW-NB15 model.
        return {
            'model_metrics': self.metrics,
            'model_summary': self.model.summary()
        }

# =================================================
# TEST UNSW INFERENCE ONLY
# This section is only used to verify that the
# trained CNN-GRU model can load and predict
# correctly. It is NOT used by the web application.
# =================================================

if __name__ == "__main__":
    print("Testing UNSW-NB15 detector...")
    detector = UNSWAnomalyDetector()
    df = pd.read_csv("dataset/UNSW_NB15_testing-set.csv")
    sample = df.drop(["id", "attack_cat", "label"], axis=1).iloc[0]
    result = detector.predict_single(sample)

    print("\nPrediction result:")
    print(f"Status     : {result['prediction']}")
    print(f"Confidence : {result['confidence']:.4f}")
    print(f"Is Anomaly : {result['is_anomaly']}")