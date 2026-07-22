#=================================================
# UNSW-NB15 DATA PREPROCESSING
#=================================================

import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, MinMaxScaler


#=================================================
# DATASET PATHS
#=================================================

TRAIN_PATH = "dataset/UNSW_NB15_training-set.csv"
TEST_PATH = "dataset/UNSW_NB15_testing-set.csv"


#=================================================
# LOAD DATASET
#=================================================

def load_unsw_dataset(train_path=TRAIN_PATH, test_path=TEST_PATH):
    """
    Load UNSW-NB15 training and testing dataset.
    """

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training file not found: {train_path}")

    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Testing file not found: {test_path}")

    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    print("UNSW-NB15 training shape:", train_data.shape)
    print("UNSW-NB15 testing shape:", test_data.shape)

    return train_data, test_data


#=================================================
# CLEAN DATASET
#=================================================

def clean_unsw_dataset(train_data, test_data):
    """
    Remove columns that are not used as model input.
    id = row number
    attack_cat = attack category text
    label = target output, so it is not removed here
    """

    #drop id because it is only row identifier
    if "id" in train_data.columns:
        train_data = train_data.drop("id", axis=1)

    if "id" in test_data.columns:
        test_data = test_data.drop("id", axis=1)

    #attack_cat is not used as input because label is used for binary classification
    if "attack_cat" in train_data.columns:
        train_data = train_data.drop("attack_cat", axis=1)

    if "attack_cat" in test_data.columns:
        test_data = test_data.drop("attack_cat", axis=1)

    return train_data, test_data


#=================================================
# ENCODE CATEGORICAL FEATURES
#=================================================

def encode_unsw_features(train_data, test_data):
    """
    Convert categorical text columns into numeric values.
    UNSW-NB15 categorical columns: proto, service, state.
    """

    label_encoders = {}
    categorical_columns = ["proto", "service", "state"]

    for col in categorical_columns:
        encoder = LabelEncoder()

        #combine train and test categories to avoid unseen label error
        combined_values = pd.concat([
            train_data[col].astype(str),
            test_data[col].astype(str)
        ])

        encoder.fit(combined_values)

        train_data[col] = encoder.transform(train_data[col].astype(str))
        test_data[col] = encoder.transform(test_data[col].astype(str))

        label_encoders[col] = encoder

        print(f"Encoded {col}: {len(encoder.classes_)} categories")

    return train_data, test_data, label_encoders


#=================================================
# SPLIT FEATURES AND LABELS
#=================================================

def split_unsw_data(train_data, test_data):
    """
    Split dataset into input features and target label.
    label: 0 = Normal, 1 = Attack
    """

    X_train = train_data.drop("label", axis=1)
    y_train = train_data["label"]

    X_test = test_data.drop("label", axis=1)
    y_test = test_data["label"]

    print("\nUNSW feature count:", X_train.shape[1])
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)

    return X_train, X_test, y_train, y_test


#=================================================
# NORMALIZE DATA
#=================================================

def normalize_unsw_data(X_train, X_test):
    """
    Scale numeric values using MinMaxScaler.
    The scaler is fitted on training data only.
    """

    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


#=================================================
# CREATE SEQUENCES FOR CNN-GRU
#=================================================

def create_unsw_sequences(X, y, seq_length=10):
    """
    Convert tabular data into sequence format for CNN-GRU.
    """

    X_seq = []
    y_seq = []

    for i in range(len(X) - seq_length + 1):
        X_seq.append(X[i:i + seq_length])
        y_seq.append(y.iloc[i + seq_length - 1])

    return np.array(X_seq), np.array(y_seq)


#=================================================
# COMPLETE UNSW PREPROCESSING PIPELINE
#=================================================

def preprocess_unsw_pipeline(seq_length=10):
    """
    Complete preprocessing pipeline for UNSW-NB15.
    """

    print("\n" + "="*60)
    print("STARTING UNSW-NB15 PREPROCESSING PIPELINE")
    print("="*60)

    #step 1: load dataset
    print("\n[STEP 1] Loading UNSW-NB15 dataset...")
    train_data, test_data = load_unsw_dataset()

    #step 2: clean dataset
    print("\n[STEP 2] Cleaning dataset...")
    train_data, test_data = clean_unsw_dataset(train_data, test_data)

    #step 3: encode categorical features
    print("\n[STEP 3] Encoding categorical features...")
    train_data, test_data, label_encoders = encode_unsw_features(train_data, test_data)

    #step 4: split features and label
    print("\n[STEP 4] Splitting features and label...")
    X_train, X_test, y_train, y_test = split_unsw_data(train_data, test_data)

    #step 5: normalize features
    print("\n[STEP 5] Normalizing features...")
    X_train_scaled, X_test_scaled, scaler = normalize_unsw_data(X_train, X_test)

    #step 6: create sequences
    print("\n[STEP 6] Creating CNN-GRU sequences...")
    X_train_seq, y_train_seq = create_unsw_sequences(X_train_scaled, y_train, seq_length)
    X_test_seq, y_test_seq = create_unsw_sequences(X_test_scaled, y_test, seq_length)

    print("\nFinal UNSW shapes:")
    print("X_train:", X_train_seq.shape)
    print("y_train:", y_train_seq.shape)
    print("X_test :", X_test_seq.shape)
    print("y_test :", y_test_seq.shape)

    return X_train_seq, X_test_seq, y_train_seq, y_test_seq, scaler, label_encoders


#=================================================
# TEST PREPROCESSING FILE ONLY
#=================================================

if __name__ == "__main__":
    preprocess_unsw_pipeline()