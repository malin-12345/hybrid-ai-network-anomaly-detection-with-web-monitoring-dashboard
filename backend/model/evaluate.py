"""
model evaluation module
calc performance metrics for anomaly detection
"""

import numpy as np
import time
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score)

#calculate evauation metrics
def calc_metrics(y_true, y_pred, y_prob=None):
    metrics = {}
    
    #basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, average='binary', zero_division=0)

    #confusion matrix components
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['true_positive'] = int(tp)
    metrics['false_positive'] = int(fp)
    metrics['true_negative'] = int(tn)
    metrics['false_negative'] = int(fn)

    #derived metrics
    metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
    metrics['true_positive_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0

    #AUC if probabilities are provided
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics['auc'] = roc_auc_score(y_true, y_prob)
    else:
        metrics['auc'] = 0.0

    return metrics

#measure average prediction time
def measure_prediction_time(model, X_samples):
    _ = model.predict(X_samples[:10], verbose=0)

    #measure prediction time
    start_time = time.time()
    _ = model.predict(X_samples, verbose=0)
    end_time = time.time()

    total_time = (end_time - start_time) * 1000 #convert to milisec
    ave_time =  total_time / len(X_samples)

    return ave_time

#complete model evaluation
def evaluate_model(model, X_test, y_test, threshold=0.5):
    print("\n" + "="*60)
    print("EVALUATING MODEL PERFORMANCE")
    print("="*60)

    #make prediction
    print("\nGenerating predictions...")
    y_prob = model.predict(X_test, verbose=0)
    y_pred = (y_prob > threshold).astype(int)

    #calc metrics
    print("Calculating metrics...")
    metrics = calc_metrics(y_test, y_pred, y_prob)

    #measure prediction time
    print("Measuring prediction time...")
    pred_time = measure_prediction_time(model, X_test)
    metrics['ave_prediction_time_ms'] = pred_time 

    return metrics, y_pred, y_prob

#print formated evaluation repot
def print_evaluation_report(metrics):
    print("\n" + "="*60)
    print("MODEL EVALUATION REPORT")
    print("="*60)

    print(f"\n DETECTION PERFORMANCE:")
    print(f" Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f" Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f" Recall: {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f" F1-Score: {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.2f}%)")

    if 'auc' in metrics and metrics['auc'] > 0:
        print(f" auc: {metrics['auc']:.4f} ({metrics['auc']*100:.2f}%)")

    print(f"\n CONFUSION MATRIX:")
    print(f" True Positives (Correctly deleted attacks): {metrics['true_positive']}")
    print(f" False Positives (False alarms): {metrics['false_positive']}")
    print(f" True Negatives (Correctly identified normal): {metrics['true_negative']}")
    print(f" False Negaitives (Missed attacks): {metrics['false_negative']}")

    print(f"\n ERROR RATES:")
    print(f" Average Prediction Time: {metrics['ave_prediction_time_ms']:.3f} ms per sample")
    print(f" Samples per second: {1000/metrics['ave_prediction_time_ms']:.1f}")
    print("\n" + "="*60)

#save evaluation report to file
def save_evaluation_report(metrics, filepath):
    with open(filepath, 'w') as f:
        f.write("HYBRID AI NETWORK ANOMALY DETECTION - EVALUATION REPORT\n")
        f.write("=" *60 + "\n\n")

        f.write("Detection Performance:\n")
        f.write(f" Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f" Precision: {metrics['precision']:.4f}\n")
        f.write(f" Recall: {metrics['recall']:.4f}\n")
        f.write(f" F1-Score: {metrics['f1_score']:.4f}\n")

        f.write(" CONFUSION MATRIX:\n")
        f.write(f" TP: {metrics['true_positive']}\n")
        f.write(f" FP: {metrics['false_positive']}\n")
        f.write(f" TN: {metrics['true_negative']}\n")
        f.write(f" FN: {metrics['false_negative']}\n")

        f.write(f" Prediction time: {metrics['ave_prediction_time_ms']:.3f} ms\n")

    print(f"\n Report saved to: {filepath}")
    