import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tqdm import tqdm

# Add src/ to path
sys.path.append(str(Path(__file__).parent.parent))
from models.fedformer_iot import IoTAnomalyDetector

# Parameters
SEQ_LEN = 20
DATASET_SIZE = 100_000  # Use a subset for CPU
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001

def load_and_preprocess():
    data_path = Path(r"C:\Users\fanne\Desktop\New folder\MTD-2\data\iot\processed\iot_fully_processed.csv")
    if not data_path.exists():
        raise FileNotFoundError(f"File not found: {data_path}")

    print("🚀 Loading and preprocessing IoT data...")
    df = pd.read_csv(data_path)

    # Drop extra columns
    drop_cols = ['attack_type_name', 'source_file']
    features = df.drop(columns=drop_cols + ['is_anomaly'])
    labels = df['is_anomaly']

    # Encode categorical features
    for col in features.columns:
        if features[col].dtype == "object" or isinstance(features[col].iloc[0], str):
            encoder = LabelEncoder()
            features[col] = encoder.fit_transform(features[col].astype(str))

    X = features.values.astype(np.float32)
    y = labels.values.astype(np.float32)

    # Subset for faster CPU training
    if DATASET_SIZE < X.shape[0]:
        X = X[:DATASET_SIZE]
        y = y[:DATASET_SIZE]

    # Create sequences
    sequences, seq_labels = [], []
    for i in range(len(X) - SEQ_LEN + 1):
        sequences.append(X[i:i+SEQ_LEN])
        seq_labels.append(y[i+SEQ_LEN-1])
    sequences = np.array(sequences)
    seq_labels = np.array(seq_labels, dtype=np.float32)

    print(f"✅ Feature shape: {X.shape}, Labels shape: {y.shape}")
    print(f"💡 Sequences shape: {sequences.shape}, Labels shape: {seq_labels.shape}")

    # Split dataset
    X_train, X_temp, y_train, y_temp = train_test_split(
        sequences, seq_labels, test_size=0.3, random_state=42, stratify=seq_labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"✅ Train: {X_train.shape}, {y_train.shape}")
    print(f"✅ Validation: {X_val.shape}, {y_val.shape}")
    print(f"✅ Test: {X_test.shape}, {y_test.shape}")

    return X_train, X_val, X_test, y_train, y_val, y_test

def train_with_progress(detector, X_train, y_train, X_val, y_val, epochs, batch_size):
    optimizer = optim.Adam(detector.model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()

    n_batches = int(np.ceil(len(X_train) / batch_size))
    n_val_batches = int(np.ceil(len(X_val) / batch_size))

    for epoch in range(1, epochs + 1):
        detector.model.train()
        train_loss = 0.0
        correct = 0

        loop = tqdm(range(n_batches), desc=f"Epoch {epoch}/{epochs}", ncols=100)
        for i in loop:
            start = i * batch_size
            end = min(start + batch_size, len(X_train))
            batch_x = torch.tensor(X_train[start:end], dtype=torch.float32)
            batch_y = torch.tensor(y_train[start:end], dtype=torch.float32)

            optimizer.zero_grad()
            preds = detector.model(batch_x).view(-1)  # Flatten to [batch_size]
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            pred_labels = (preds.detach().numpy() > 0.5).astype(int)
            correct += (pred_labels == batch_y.numpy()).sum()

            loop.set_postfix({
                'loss': f"{train_loss / ((i+1)*batch_size):.4f}",
                'acc': f"{correct / ((i+1)*batch_size):.4f}"
            })

        train_loss /= len(X_train)
        train_acc = correct / len(X_train)

        # Validation
        detector.model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for i in range(n_val_batches):
                start = i * batch_size
                end = min(start + batch_size, len(X_val))
                batch_x = torch.tensor(X_val[start:end], dtype=torch.float32)
                batch_y = torch.tensor(y_val[start:end], dtype=torch.float32)
                preds = detector.model(batch_x).view(-1)
                loss = criterion(preds, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                pred_labels = (preds.numpy() > 0.5).astype(int)
                val_correct += (pred_labels == batch_y.numpy()).sum()

        val_loss /= len(X_val)
        val_acc = val_correct / len(X_val)

        print(f"Epoch {epoch} Summary | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess()

    input_dim = X_train.shape[2]
    seq_len = X_train.shape[1]

    detector = IoTAnomalyDetector(input_dim=input_dim, seq_len=seq_len)

    print(f"🎯 Training FEDformer IoT model on {len(X_train)} samples with batch size {BATCH_SIZE}...")
    train_with_progress(detector, X_train, y_train, X_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE)

    print("🔍 Evaluating on test set...")
    detector.model.eval()
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_pred = detector.model(X_test_tensor).view(-1).detach().numpy()
    y_pred_binary = (y_pred > 0.5).astype(int)

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred_binary, target_names=["Benign", "Anomaly"]))

    print("\n🧮 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_binary))

    print(f"\n🔥 ROC AUC Score: {roc_auc_score(y_test, y_pred):.4f}")

    # Save model
    model_dir = Path("results/checkpoints")
    model_dir.mkdir(parents=True, exist_ok=True)
    detector.save_model(model_dir / f"fedformer_iot_{input_dim}_seq{seq_len}_cpu.pth")
    print(f"✅ Model saved to {model_dir / f'fedformer_iot_{input_dim}_seq{seq_len}_cpu.pth'}")

if __name__ == "__main__":
    main()









# import numpy as np
# import torch
# import sys
# import os
# from pathlib import Path

# # Add the src directory to Python path
# sys.path.append(str(Path(__file__).parent.parent))

# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
# from models.fedformer_iot import IoTAnomalyDetector

# def load_processed_data():
#     """Load the preprocessed IoT data"""
#     # Load sequences
#     data_path = Path('data/iot/processed/iot_sequences.npz')
#     if not data_path.exists():
#         raise FileNotFoundError(f"Processed data not found at {data_path}")
    
#     data = np.load(data_path)
#     sequences = data['sequences']
#     labels = data['labels']
    
#     print(f"Loaded sequences: {sequences.shape}")
#     print(f"Loaded labels: {labels.shape}")
#     print(f"Anomaly ratio: {labels.mean():.3f}")
    
#     return sequences, labels

# def main():
#     # Load data
#     print("Loading processed IoT data...")
#     sequences, labels = load_processed_data()
    
#     # Split data
#     X_train, X_test, y_train, y_test = train_test_split(
#         sequences, labels, test_size=0.2, random_state=42, stratify=labels
#     )
    
#     X_train, X_val, y_train, y_val = train_test_split(
#         X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
#     )
    
#     print(f"Train: {X_train.shape}, {y_train.shape}")
#     print(f"Validation: {X_val.shape}, {y_val.shape}")
#     print(f"Test: {X_test.shape}, {y_test.shape}")
    
#     # Initialize and train model
#     input_dim = X_train.shape[2]  # 39 features
#     seq_len = X_train.shape[1]    # 10 time steps
    
#     print(f"Input dimension: {input_dim}, Sequence length: {seq_len}")
    
#     detector = IoTAnomalyDetector(input_dim=input_dim, seq_len=seq_len)
    
#     print("Training FEDformer model...")
#     detector.train(X_train, y_train, epochs=50, batch_size=64)
    
#     # Evaluate
#     print("Evaluating model...")
#     y_pred = detector.predict(X_test)
    
#     # Convert probabilities to binary predictions
#     y_pred_binary = (y_pred > 0.5).astype(int)
    
#     # Print results
#     print("\nClassification Report:")
#     print(classification_report(y_test, y_pred_binary, target_names=['Benign', 'Anomaly']))
    
#     print("\nConfusion Matrix:")
#     print(confusion_matrix(y_test, y_pred_binary))
    
#     print(f"\nROC AUC Score: {roc_auc_score(y_test, y_pred):.4f}")
    
#     # Save model
#     model_dir = Path('results/checkpoints')
#     model_dir.mkdir(parents=True, exist_ok=True)
    
#     detector.save_model(model_dir / 'fedformer_iot.pth')
#     print(f"Model saved to {model_dir / 'fedformer_iot.pth'}")

# if __name__ == "__main__":
#     main()