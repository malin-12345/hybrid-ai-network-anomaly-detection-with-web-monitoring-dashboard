#THE MODEL

import tensorflow as tf
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, GRU, Dense, Dropout
from tensorflow.keras.layers import Bidirectional, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

"""
this model expects input shape from preprocess.py
after preprocessing and reshape_for_cnn(), input_shape should be (1, n_features)
"""
def create_cnn_gru_model(input_shape, learning_rate=0.001):

    model = Sequential(name="CNN_GRU_Hybrid")
    #CNN layers for spatial feature extraction
    #first CNN block
    model.add(Conv1D(
        filters=32,
        kernel_size=3,
        activation='relu',
        input_shape=input_shape,
        padding='same',
        name='conv1d_1'
    ))
    model.add(BatchNormalization(name='batch_norm_1'))
    model.add(MaxPooling1D(pool_size=2, name='maxpool_1'))
    model.add(Dropout(0.3, name='dropout_1'))

    #second cnn block
    model.add(Conv1D(
        filters=64,
        kernel_size=3,
        activation='relu',
        padding='same',
        name='conv1d_2'
    ))
    model.add(BatchNormalization(name='batch_norm_2'))
    model.add(MaxPooling1D(pool_size=2, name='maxpool_2'))
    model.add(Dropout(0.3, name='dropout_2'))

    #third cnn block
    model.add(Conv1D(
        filters=32,
        kernel_size=3,
        activation='relu',
        padding='same',
        name='conv1d_3'
    ))
    model.add(BatchNormalization(name='batch_norm_3'))
    model.add(MaxPooling1D(pool_size=2, name='maxpool_3'))
    model.add(Dropout(0.3, name='dropout_3'))

    #GRU layers for temporal dependency learning
    #first gru layer(return sequences for next GRU)
    model.add(Bidirectional(
        GRU(64, return_sequences=True),
        name='bidirectional_gru_1'
    ))
    model.add(Dropout(0.4, name='dropout_4'))

    #second gru layer
    model.add(Bidirectional(
        GRU(32, return_sequences=False),
        name='bidirectional_gru_2'
    ))
    model.add(Dropout(0.4, name='dropout_5'))

    #dense layer for classification - final layers that decide if the traffic is normal or anomalous
    model.add(Dense(32, activation='relu', name='dense_1'))
    model.add(BatchNormalization(name='batch_norm_4'))
    model.add(Dropout(0.4, name='dropout_6'))

    model.add(Dense(16, activation='relu', name='dense_2'))
    model.add(BatchNormalization(name='batch_norm_5'))
    model.add(Dropout(0.3, name='dropout_7'))

    #output layer
    model.add(Dense(1, activation='sigmoid', name='output'))

    #compile model
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy', #binary classification loss
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc')
        ]
    )

    print(f"\n CNN-GRU Model created successfully")
    print(f" Input shape: {input_shape}")
    print(f" Total parameters: {model.count_params():,}")

    return model

#============================
# Train the CNN-GRU model
#============================
def train_model(model, X_train, y_train, X_val, y_val,
                batch_size=32, epochs=50, model_path=None):
    
    print(f"\n{'='*60}")
    print("STARTING MODEL TRAINNING")
    print(f"{'='*60}")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")

    #kira jumlah sample for each class 
    unique, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    
    # Class weight: inverse frequency method
    class_weight = {
        0: total / (2 * counts[0]),  # Normal class weight
        1: total / (2 * counts[1])   # Attack class weight
    }
    
    print(f"\n Class Weight:")
    print(f"   Normal (0): {class_weight[0]:.4f}")
    print(f"   Attack (1): {class_weight[1]:.4f}")

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(  
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
    ]

    if model_path:
        callbacks.append(
            ModelCheckpoint(
                model_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        )

    history = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val),
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )
    return history

#=========================================
# Predict anomalies using trained model
#=========================================
def predict_anomalies(model, X, threshold=0.5):
    probabilities = model.predict(X, verbose=0)
    predictions = (probabilities > threshold).astype(int)
    return predictions, probabilities
