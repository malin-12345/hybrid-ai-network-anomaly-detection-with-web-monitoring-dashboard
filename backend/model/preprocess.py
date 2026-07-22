# NSL-KDD data processing

#import libraries
import pandas as pd
import numpy as np
import os

#sklearn tools for preprocessing
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

#SMOTE to balance
from imblearn.over_sampling import SMOTE

#column headers for dataset 
columns = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate',
    'attack', 'level']

TRAIN_PATH = "dataset/KDDTrain+.txt"
TEST_PATH = "dataset/KDDTest+.txt"

#load dataset
def load_dataset(train_path=TRAIN_PATH, test_path=TEST_PATH):
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training file not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Testing file not found: {test_path}")
    
    # load training dataset
    train_data = pd.read_csv(
        train_path,
        names = columns
    )

    #load testing dataset
    test_data = pd.read_csv(
        test_path,
        names = columns
    )

    print("Training data shape:", train_data.shape)
    print("Testing data shape:", test_data.shape)

    return train_data, test_data

#clean data
def clean_dataset(train_data, test_data):

    #remove level column bcs it is not useful for ml
    train_data = train_data.drop("level", axis=1)
    test_data = test_data.drop("level", axis=1)

    return train_data, test_data

#covert label to binary
def convert_labels(train_data, test_data):
    print("\nAttack types in training data:")
    print(train_data['attack'].value_counts().head(10))

    #normal=0 , attack=1
    train_data['attack'] = train_data['attack'].apply(
        lambda x: 0 if x =='normal' else 1           
    )

    test_data['attack'] = test_data['attack'].apply(
        lambda x: 0 if x =='normal' else 1
    )

    print("\nAfter conversion:")
    print(f"Normal traffic (0): {(train_data['attack'] ==0).sum()}")
    print(f"Anomalous traffic (1): {(train_data['attack'] ==1).sum()}")
    
    return train_data, test_data

#encode categorical features
def encode_features(train_data, test_data):
    encoders = {} #store encoders for each column

    categorical_columns = [
        'protocol_type',
        'service',
        'flag'
    ]

    for col in categorical_columns:
        if col in train_data.columns:
            encoder = LabelEncoder()

            train_data[col] = encoder.fit_transform(train_data[col])  #fit on training data only
            test_data[col] = encoder.transform(test_data[col]) #apply same encoding to test data
        
            encoders[col] = encoder  # save the fitted encoder
            print(f" Encoded {col}: {len(encoder.classes_)} categories")

    return train_data, test_data, encoders

#split features and labels
def split_data(train_data, test_data):
    #features (all column except 'attack')
    X_train = train_data.drop("attack", axis=1)
    X_test = test_data.drop("attack", axis=1)

    #labels (only 'attack' column)
    y_train = train_data["attack"]
    y_test = test_data["attack"]

    print(f"\nX_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")

    return X_train, X_test, y_train, y_test

#normalize features
def normalize_data(X_train, X_test):
    scaler = MinMaxScaler()

    #fit scaler on training data
    X_train = scaler.fit_transform(X_train)

    #apply same scaler to test data
    X_test = scaler.transform(X_test)

    return X_train, X_test, scaler

#handle class imbalance
def balance_data(X_train, y_train):
    #check class distribution bfr SMOTE
    before_counts = pd.Series(y_train).value_counts()
    print(f"\nBefore SMOTE - Normal: {before_counts.get(0,0)}, Attack: {before_counts.get(1,0)}")

    #SMOTE generates synthetic samples
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    #check after balancing
    after_counts = pd.Series(y_train).value_counts()
    print(f"After SMOTE - Normal: {after_counts.get(0,0)}, Attack: {after_counts.get(1,0)}")

    return X_train, y_train

#convert data into sequences for CNN-GRU model
def create_sequences(X, y, seq_length=10):
    X_seq = []
    y_seq = []

    for i in range(len(X) - seq_length + 1):
        X_seq.append(X[i:i + seq_length])
        y_seq.append(y[i + seq_length - 1])  # label for the last item in the sequence

    return np.array(X_seq), np.array(y_seq)

#rshape data for CNN input
def reshape_for_cnn(X_train, X_test):
    X_train_cnn = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
    X_test_cnn = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])

    return X_train_cnn, X_test_cnn

#complete preprocess
def preprocess_pipeline(seq_length=10, use_sequences=True):
    print("\n" + "="*60)
    print("STARTING DATA PREPROCESSING PIPELINE")
    print("="*60)

    #s1: load dataset
    print("\n[STEP 1/7] Loading datasets...")
    train_data, test_data = load_dataset()

    #s2: clean dataset
    print("\n[STEP 2/7] Cleaning datasets...")
    train_data, test_data = clean_dataset(train_data, test_data)

    #s3: convert labels
    print("\n[STEP 3/7] Converting labels...")
    train_data, test_data = convert_labels(train_data, test_data)

    #s4: encode
    print("\n[STEP 4/7] Encoding categorical features...")
    train_data, test_data, label_encoders = encode_features(train_data, test_data)

    #s5: split
    print("\n[STEP 5/7] Splitting features and labels...")
    X_train, X_test, y_train, y_test = split_data(train_data, test_data)

    #s6: normaliz dataset
    print("\n[STEP 6/7] Normalizing features...")
    X_train, X_test, scaler = normalize_data(X_train, X_test)

    #s7: balance
    print("\n[STEP 7/7] Balancing training data...")
    X_train_balanced, y_train_balanced = balance_data(X_train, y_train)

    #s8: create sequence
    if use_sequences :
        print("\n[STEP 8/8] Creating sequences for CNN-GRU...")
        X_train_seq, y_train_seq = create_sequences(X_train_balanced, y_train_balanced, seq_length)
        X_test_seq, y_test_seq = create_sequences(X_test, y_test, seq_length)

        # Reshape for CNN (add channel dimension)
        X_train_final = X_train_seq
        X_test_final = X_test_seq
        
        print(f"\nFinal shapes with sequences:")
        print(f" Training data: {X_train_final.shape}")
        print(f" Testing data:  {X_test_final.shape}")
        print(f" Training labels: {y_train_seq.shape}")
        print(f" Testing labels:  {y_test_seq.shape}")
        
        return X_train_final, X_test_final, y_train_seq, y_test_seq, scaler, label_encoders
    else:
        # Reshape for simple CNN (1 time step)
        X_train_final, X_test_final = reshape_for_cnn(X_train_balanced, X_test)
        
        print(f"\nFinal shapes (single step):")
        print(f" Training data: {X_train_final.shape}")
        print(f" Testing data:  {X_test_final.shape}")
        
        return X_train_final, X_test_final, y_train_balanced, y_test, scaler, label_encoders

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, encoders = preprocess_pipeline(use_sequences=True)
    print("\n Preprocessing test successful!")
    