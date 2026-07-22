"""
main entry point for the system
"""
import os
import sys
import argparse
from datetime import datetime

#add project root path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backend.model.preprocess import preprocess_pipeline
from backend.model.cnn_gru_model import create_cnn_gru_model
from backend.model.evaluate import evaluate_model, print_evaluation_report, save_evaluation_report
from backend.utils.helpers import save_model_artifacts
from config import config

def train_model_main(args):
    #train the cnn-gru using preprocess.py
    print("\n" + "=" * 70)
    print("HYBRID AI-BASED NETWORK ANOMALY DETECTION SYSTEM")
    print("=" * 70) 
    print(f" Starting training at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    #s1: preprocess data
    print("\n" + "-" * 50)
    print("STEP 1: DATA PREPROCESSING")
    print("-" * 50)

    X_train, X_test, y_train, y_test, scaler, label_encoders = preprocess_pipeline(seq_length=10, use_sequences=True)

    #s2: Create model
    print("\n" + "-" * 50)
    print("STEP 2: CREATING CNN-GRU MODEL")
    print("-" * 50)

    input_shape = (X_train.shape[1], X_train.shape[2])
    print(f" Input shape for model: {input_shape}")

    model = create_cnn_gru_model(input_shape, args.learning_rate)
    model.summary()

    #s3: train model
    print("\n" + "-" * 50)
    print("STEP 3: TRAINING MODEL")
    print("-" * 50)

    #create directory for saved model if it doesnt exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

     # Split validation from training
    from sklearn.model_selection import train_test_split
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    from backend.model.cnn_gru_model import train_model
    history = train_model(
        model,
        X_train_split, y_train_split,
        X_val, y_val,
        batch_size=args.batch_size,
        epochs=args.epochs,
        model_path=args.output
    )

    #s4: evaluation model
    print("\n" + "-" * 50)
    print("STEP 4: EVALUATING MODEL")
    print("-" * 50)
    from backend.model.evaluate import evaluate_model, print_evaluation_report, save_evaluation_report
    metrics, y_pred, y_prob = evaluate_model(model, X_test, y_test)
    print_evaluation_report(metrics)

    #s5: save model artifacts
    print("\n" + "-" * 50)
    print("STEP 5: SAVING MODEL ARTIFACTS")
    print("-" * 50)
    from backend.utils.helpers import save_model_artifacts
    #save model, scaler and metrics
    base_path = args.output.replace('.h5', '')
    save_model_artifacts(model, scaler, label_encoders, metrics, base_path)

    #save evaluation report
    report_path = args.output.replace('.h5', '_report.txt')
    save_evaluation_report(metrics, report_path)

    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f" Model saved to: {args.output}")
    print("=" * 70)

    return model, metrics

def run_web_server(args):
    #run the web
    try:
        from backend.app import app
         
        print("\n" + "=" * 60)
        print("STARTING WEB SERVER")
        print("=" * 60)
        print(f"\n Access the dashboard at: http:{args.host}:{args.port}")
        print(f"Debug mode: {'ON' if args.debug else 'OFF'}")
        print("\nPress Ctrl+C to stop the server\n")

        app.run(host=args.host, port=args.port, debug=args.debug)

    except ImportError as e:
        print(f" Error importing app: {e}")
        print("Make sure all dependencies are installed")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description='Hybrid AI-Based Network Anomaly Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands', required=True)

    #train command
    train_parser = subparsers.add_parser('train', help='Train the CNN-GRU model')
    train_parser.add_argument('--output', type=str,
                              default='models/saved_models/cnn_gru_model.h5',
                              help='Output path for trained model')
    train_parser.add_argument('--batch-size', type=int, default=32,
                              help='Trainig batch size')
    train_parser.add_argument('--epochs', type=int, default=50,
                              help='Number of training epochs')
    train_parser.add_argument('--learning-rate', type=float, default=0.001,
                              help='Learning rate for optimizer')
    
    #web command
    web_parser = subparsers.add_parser('web', help='Run the web dashboard')
    web_parser.add_argument('--host', type=str, default='127.0.0.1',
                            help='Host to bind to')
    web_parser.add_argument('--port', type=int, default=5000,
                            help='Port to bind to')
    web_parser.add_argument('--debug', action='store_true',
                            help='Run in debug mode')
    
    #inference command
    infer_parser = subparsers.add_parser('infer', help='Run inference with trained model')
    infer_parser.add_argument('--model', type=str,
                              default='model/saved_models/cnn_gru_model',
                              help='Base path for model artifacts')
    infer_parser.add_argument('--data', type=str,
                              help='Path to data file for prediction')
    infer_parser.add_argument('--threshold', type=float, default=0.5,
                              help='Classification threshold')

    args = parser.parse_args()

    #execute appropriate command
    if args.command == 'train':
        train_model_main(args)
    elif args.command == 'web':
        run_web_server(args)
    elif args.command =='infer':
        from backend.inference_nsl import AnomalyDetector
        detector = AnomalyDetector(args.model)
        print("\n Inference ready!")
        print(" Use detector.predict() to detect anomalies")
    else:
        parser.print_help()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n Existing...")
        sys.exit(0)
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        