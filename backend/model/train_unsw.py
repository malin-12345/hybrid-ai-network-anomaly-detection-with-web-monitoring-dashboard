#=================================================
# TRAIN CNN-GRU MODEL USING UNSW-NB15 DATASET
#=================================================

import os
import sys
import json
import joblib
import pickle
import time
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

#add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.model.preprocess_unsw import preprocess_unsw_pipeline
from backend.model.cnn_gru_model import create_cnn_gru_model


#=================================================
# SAVE UNSW MODEL ARTIFACTS
#=================================================

def save_unsw_artifacts(model, scaler, label_encoders, metrics):
    """
    Save UNSW-NB15 trained model, scaler, label encoders and metrics.
    This will NOT overwrite the existing NSL-KDD model.
    """

    save_dir = "models/saved_models/unsw"
    os.makedirs(save_dir, exist_ok=True)

    model.save(f"{save_dir}/unsw_cnn_gru_model.h5")
    joblib.dump(scaler, f"{save_dir}/unsw_scaler.pkl")

    with open(f"{save_dir}/unsw_label_encoders.pkl", "wb") as f:
        pickle.dump(label_encoders, f)

    with open(f"{save_dir}/unsw_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nUNSW model artifacts saved successfully.")
    print(f"Saved folder: {save_dir}")


#=================================================
# TRAIN UNSW MODEL
#=================================================

def train_unsw_model():
    """
    Train CNN-GRU model using UNSW-NB15 dataset.
    """

    #preprocess UNSW dataset
    X_train, X_test, y_train, y_test, scaler, label_encoders = preprocess_unsw_pipeline(seq_length=10)

    #input shape for UNSW is (10, 42)
    input_shape = (X_train.shape[1], X_train.shape[2])

    print("\nUNSW input shape:", input_shape)

    #create CNN-GRU model
    model = create_cnn_gru_model(input_shape=input_shape)

    #train model
    print("\n=================================================")
    print("START TRAINING UNSW CNN-GRU MODEL")
    print("=================================================")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=20,
        batch_size=64,
        verbose=1
    )

    #evaluate prediction time
    start_time = time.time()
    probabilities = model.predict(X_test, verbose=0)
    end_time = time.time()

    ave_prediction_time_ms = ((end_time - start_time) / len(X_test)) * 1000

    #convert probability to binary prediction
    y_pred = (probabilities > 0.5).astype(int).flatten()

    #calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, probabilities)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    true_positive_rate = recall

    metrics = {
        "dataset": "UNSW-NB15",
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
        "false_positive_rate": float(false_positive_rate),
        "true_positive_rate": float(true_positive_rate),
        "auc": float(auc),
        "ave_prediction_time_ms": float(ave_prediction_time_ms)
    }

    #print result
    print("\n=================================================")
    print("UNSW-NB15 MODEL PERFORMANCE")
    print("=================================================")
    print(f"Accuracy            : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision           : {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall              : {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-score            : {f1:.4f} ({f1*100:.2f}%)")
    print(f"AUC                 : {auc:.4f}")
    print(f"False Positive Rate : {false_positive_rate:.4f}")
    print(f"Prediction Time     : {ave_prediction_time_ms:.4f} ms")
    print("=================================================")

    #save model and metrics
    save_unsw_artifacts(model, scaler, label_encoders, metrics)


#=================================================
# MAIN
#=================================================

if __name__ == "__main__":
    train_unsw_model()