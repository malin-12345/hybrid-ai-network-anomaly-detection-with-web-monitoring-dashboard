import os 

class Config:
    #flask configuration
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'

    #database configuration
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    INSTANCE_DIR = os.path.join(BASE_DIR, 'instance')
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    DATABASE_PATH = os.path.join(INSTANCE_DIR, 'anomaly_detection.db')

    #model configuration
    MODEL_DIR = os.path.join(BASE_DIR, 'models', 'saved_models')
    MODEL_PATH = os.path.join(MODEL_DIR, 'cnn_gru_model.h5')
    SCALER_PATH = os.path.join(MODEL_DIR, 'cnn_gru_model_scaler.pkl')
    METRICS_PATH = os.path.join(MODEL_DIR, 'cnn_gru_model_metrics.json')
    REPORT_PATH = os.path.join(MODEL_DIR, 'cnn_gru_model_report.txt')

    #data paths
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed')
    TRAIN_DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'NSL-KDD', 'KDDTrain+.txt')
    TEST_DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'NSL-KDD', 'KDDTest+.txt')

    #Model parameters
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.001
    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    #detection threshold
    ANOMALY_THRESHOLD = 0.5

    #feature config                                                
    N_SELECTED_FEATURES = 20     #num of features to select

class DevelopmentConfig(Config):
    DEBUG = True

class ProductionConfig(Config):
    DEBUG = False

config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
