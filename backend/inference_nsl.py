# using for trained model on new data

import numpy as np
import pandas as pd
import os
import sys

#add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.utils.helpers import load_model_artifacts, preprocess_new_data
from config import config

class AnomalyDetector:
    #class for loading trained model and detecting anomalies 
    #this is the inference part

    def __init__(self, model_path=None, scaler_Path=None, encoder_path=None):
        #initialize detector by loading trained model and preprocessors
        if model_path is None:
            model_path = config['development'].MODEL_PATH.replace('.h5', '')

            #load all artifacts
            self.model, self.scaler, self.label_encoders, self.metrics = load_model_artifacts(model_path)

            print("\n" + "="*60)
            print("ANOMALY DETECTOR INITIALIZED")
            print("="*60)
            print(f"Model loaded successfully!")
            print("\n============================================================")
            print("MODEL PERFORMANCE METRICS")
            print("============================================================")

            print(f"Accuracy             : {self.metrics['accuracy']:.4f} ({self.metrics['accuracy']*100:.2f}%)")
            print(f"Precision            : {self.metrics['precision']:.4f} ({self.metrics['precision']*100:.2f}%)")
            print(f"Recall               : {self.metrics['recall']:.4f} ({self.metrics['recall']*100:.2f}%)")
            print(f"F1-Score             : {self.metrics['f1_score']:.4f} ({self.metrics['f1_score']*100:.2f}%)")
            print(f"Average Prediction   : {self.metrics['ave_prediction_time_ms']:.4f} ms")

            print("============================================================")
            print("="*60)

    #predict if network traffic is normal or anomalous
    def predict(self, traffic_data, threshold=0.5):
        #preprocess new data using saved preprocessors
        X_preprocessed = preprocess_new_data(traffic_data, self.scaler, self.label_encoders)

        #make prediction
        probabilities = self.model.predict(X_preprocessed, verbose=0)
        predictions = (probabilities > threshold).astype(int)

        return predictions, probabilities
    
    #predict single network connection
    def predict_single(self, features, threshold=0.5):
        #convert to list if dict
        if isinstance(features, dict):
            #if dict, convert to list in correct order
            columns = [
                'duration','protocol_type','service','flag','src_bytes','dst_bytes',
                'land','wrong_fragment','urgent','hot','num_failed_logins','logged_in',
                'num_compromised','root_shell','su_attempted','num_root',
                'num_file_creations','num_shells','num_access_files','num_outbound_cmds',
                'is_host_login','is_guest_login','count','srv_count','serror_rate',
                'srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate',
                'diff_srv_rate','srv_diff_host_rate','dst_host_count',
                'dst_host_srv_count','dst_host_same_srv_rate',
                'dst_host_diff_srv_rate','dst_host_same_src_port_rate',
                'dst_host_srv_diff_host_rate','dst_host_serror_rate',
                'dst_host_srv_serror_rate','dst_host_rerror_rate',
                'dst_host_srv_rerror_rate'
            ]

            features = [features.get(col, 0) for col in columns]
        
        #predict 
        pred, prob = self.predict(features, threshold)
        pred_value = int(pred[0][0]) if len(pred.shape) > 1 else int(pred[0])
        prob_value = float(prob[0][0]) if len(prob.shape) > 1 else float(prob[0])

        return {
            'is_anomaly': bool(pred_value),
            'confidence': prob_value,
            'prediction': 'ANOMALY' if pred_value == 1 else 'NORMAL'
        }

    #predict multiple network connecetions
    def predict_batch(self, traffic_data_list, threshold=0.5):
       results = []
       predictions, probabilities = self.predict(traffic_data_list, threshold)

       for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        results.append({
            'index': i,
            'is_anomaly': bool(pred),
            'confidence': float(prob),
            'prediction': 'ANOMALY' if pred else 'NORMAL'
        })
        return results

    #get info about the loaded model  
    def get_model_info(self):
        return {
            'model_metrics': self.metrics,
            'model_summary': self.model.summary()
        }
