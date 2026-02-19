import pandas as pd
import numpy as np
import torch
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Add project root to path
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
sys.path.append(str(project_root))

from src.models.timesnet import GPSAnomalyDetector

def load_balanced_gps_data():
    """Load the balanced GPS data"""
    data_path = Path("data/gps_preprocessed/gps_balanced.csv")
    
    if not data_path.exists():
        raise FileNotFoundError(f"Balanced GPS data not found at {data_path}. Run gps_sampler.py first!")
    
    df = pd.read_csv(data_path)
    print(f"Loaded balanced GPS data: {df.shape}")
    print(f"Anomaly ratio: {df['is_anomaly'].mean():.3f}")
    print(f"Number of users: {df['user_id'].nunique()}")
    print(f"Number of trajectories: {df['trajectory_id'].nunique()}")
    
    return df

def main():
    # Load balanced data
    print("Loading balanced GPS data...")
    gps_df = load_balanced_gps_data()
    
    # Initialize detector
    detector = GPSAnomalyDetector(input_dim=5, seq_len=20)
    
    # Create sequences
    print("Creating sequences from balanced data...")
    sequences, labels = detector.create_sequences(gps_df, sequence_length=20, max_sequences_per_traj=20)
    
    print(f"Final anomaly ratio: {labels.mean():.3f}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        sequences, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Train model with reduced parameters
    print("Training TimesNet model...")
    detector.train(X_train, y_train, epochs=10, batch_size=64, validation_split=0.2)
    
    # Evaluate
    print("Evaluating model...")
    y_pred = detector.predict(X_test)
    y_pred_binary = (y_pred > 0.5).astype(int)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_binary, target_names=['Normal', 'Anomaly']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred_binary))
    
    print(f"\nROC AUC Score: {roc_auc_score(y_test, y_pred):.4f}")
    
    # Save final model
    model_path = Path("results/checkpoints/timesnet_gps.pth")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    detector.save_model(model_path)

if __name__ == "__main__":
    main()