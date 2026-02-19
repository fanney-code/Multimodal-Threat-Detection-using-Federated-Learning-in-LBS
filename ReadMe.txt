lets start implementation now give me folder structure
Got it ✅ — thanks for clarifying! I’ll remember this as your **final IoT dataset**.

Here’s your updated **modalities + datasets + algorithms mapping** (always to be used for your project):

---

### 📌 Final Project Setup

1. **GPS Data (Mobility Patterns)**

   * **Dataset:** Geolife Trajectories 1.3
   * **Algorithm:** **TimesNet**
   * **Purpose:** Detect anomalous / suspicious mobility behavior in LBS.

---

2. **URL Links (Cyber Threats)**

   * **Dataset:** Malicious/Phishing URL dataset (Kaggle / PhishTank)
   * **Algorithm:** **DistilBERT**
   * **Purpose:** Classify URLs as benign or malicious/phishing.

---

3. **IoT Sensor & Network Logs**

   * **Dataset:** **CIC-IoT-2023**

     * Subfolders:

       * Benign\_Final/
       * DDoS-HTTP\_Flood/
       * DDoS-SYN\_Flood/
       * DDoS-UDP\_Flood/
       * Backdoor\_Malware/
       * Mirai-udpplain/
       * CommandInjection/
       * SqlInjection/
       * Recon-PortScan/
       * DNS\_Spoofing/
       * MITM-ArpSpoofing/
   * **Algorithm:** **FEDformer**
   * **Purpose:** Intrusion & anomaly detection in IoT networks.

---

### 🔗 Fusion & Training

* **Fusion:** Multimodal Transformer Encoder with Cross-Attention
* **Federated Learning:** FedOPT (FedAdam optimizer)


Multimodal-Threat-Detection/
├── data/                        # Raw & processed datasets
│   ├── gps/                     # Geolife trajectories
│   ├── urls/                    # Malicious/benign URL dataset
│   ├── iot/                     # CIC-IoT-2023 dataset
│   │   ├── Benign_Final/
│   │   ├── DDoS-HTTP_Flood/
│   │   ├── DDoS-SYN_Flood/
│   │   ├── DDoS-UDP_Flood/
│   │   ├── Backdoor_Malware/
│   │   ├── Mirai-udpplain/
│   │   ├── CommandInjection/
│   │   ├── SqlInjection/
│   │   ├── Recon-PortScan/
│   │   ├── DNS_Spoofing/
│   │   └── MITM-ArpSpoofing/
│   └── processed/               # Preprocessed, cleaned data
│
├── src/                         # Source code
│   ├── preprocessing/           # Cleaning, normalization, tokenization
│   │   ├── gps_preprocess.py
│   │   ├── url_preprocess.py
│   │   └── iot_preprocess.py
│   │
│   ├── models/                  # Model definitions
│   │   ├── timesnet_gps.py      # For GPS anomaly detection
│   │   ├── distilbert_url.py    # For URL classification
│   │   ├── fedformer_iot.py     # For IoT intrusion detection
│   │   └── fusion_transformer.py# Cross-modal transformer encoder
│   │
│   ├── federated/               # Federated learning code
│   │   ├── fedopt.py            # FedAdam optimizer implementation
│   │   └── trainer.py           # Federated training loop
│   │
│   ├── utils/                   # Helper functions
│   │   ├── metrics.py           # Accuracy, F1, Precision, Recall
│   │   ├── logger.py            # Logging & visualization
│   │   └── config.py            # Hyperparameters & paths
│   │
│   ├── main.py                  # Entry point: run full pipeline
│   └── inference.py             # For testing new unseen data
│
├── notebooks/                   # Jupyter notebooks for experiments
│   ├── gps_timesnet.ipynb
│   ├── url_distilbert.ipynb
│   └── iot_fedformer.ipynb
│
├── venv/                        # Virtual environment
├── requirements.txt             # Python dependencies
├── README.md                    # Project overview & setup guide
└── results/                     # Store trained models, logs, outputs
    ├── checkpoints/
    ├── logs/
    └── figures/


& "C:\Users\fanne\AppData\Local\Programs\Python\Python39\python.exe" -m pip install --upgrade pip; `
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 transformers==4.42.4 datasets==2.20.0 sentencepiece==0.2.0 pytorch-lightning==2.2.5 einops==0.8.0 statsmodels==0.13.5 numpy==1.22.4 scipy==1.7.3 pandas==1.5.3 scikit-learn==1.0.2 matplotlib==3.6.3 seaborn==0.13.2 tqdm==4.66.5 pyyaml==6.0.2 federatedscope@git+https://github.com/alibaba/FederatedScope.git


IOT DATASETS Summary of What Was Achieved:
✅ Successfully loaded 17 CSV files with 2.75 million rows total

✅ Cleaned and preprocessed the data, handling infinite/large values

✅ Created sequences for FEDformer time series analysis:

14,967 sequences total

Each sequence has 10 time steps

Each time step has 39 features

✅ Balanced dataset: 73.3% anomalies (attack traffic) vs 26.7% benign

✅ Saved processed data in multiple formats


Excellent! The GPS training is now running. 🚀 Let me explain what's happening during the training process:

## 🧠 **How TimesNet is Learning GPS Anomalies**

### **1. Data Flow:**
```
Raw GPS Points → Sequences → TimesNet → Anomaly Scores
```

### **2. Sequence Creation:**
- Your 5 features per point: `[latitude, longitude, distance, delta_time, speed]`
- Each sequence = 20 consecutive points → shape: `(20, 5)`
- The model learns patterns across these 20-step windows

### **3. TimesNet Architecture in Action:**

**Phase 1: Input Processing**
```python
# Your data: [batch_size, 20, 5]
x_embed = self.embedding(x)  # → [batch_size, 20, 64]
# Expands 5 features to 64-dimensional space
```

**Phase 2: 2D Convolutional Analysis**
```python
x_2d = x_embed.unsqueeze(1)  # → [batch_size, 1, 20, 64]
# Treats time series as 2D image (time × features)
# Conv layers detect local patterns and relationships
```

**Phase 3: Transformer Attention**
```python
encoded = self.transformer_encoder(x_trans)  # → [batch_size, 20, 64]
# Learns global dependencies across entire sequence
# Attention mechanism finds which time steps are most important
```

**Phase 4: Anomaly Detection**
```python
flattened = encoded.reshape(batch_size, -1)  # → [batch_size, 1280]
anomaly_score = self.anomaly_head(flattened)  # → [batch_size]
# Final layers compute probability of anomaly
```

### **4. What the Model is Learning:**

**Normal Patterns:**
- ✅ Consistent speed patterns
- ✅ Smooth trajectory curves  
- ✅ Typical acceleration/deceleration
- ✅ Regular stopping patterns
- ✅ Common route characteristics

**Anomaly Detection:**
- 🚨 Erratic speed changes (sudden acceleration/deceleration)
- 🚨 Unusual routes (deviations from normal paths)
- 🚨 Impossible movements (teleportation-like jumps)
- 🚨 Abnormal stopping patterns
- 🚨 Suspicious location sequences

### **5. Training Process:**

**Forward Pass:**
1. Input sequence → Model → Predicted anomaly probability
2. Compare prediction with actual label (0=normal, 1=anomaly)

**Backward Pass:**
1. Calculate loss (difference between prediction and truth)
2. Adjust 58,000+ parameters using gradient descent
3. Improve pattern recognition for next batch

### **6. What to Expect in Output:**

You'll see something like:
```
Epoch [10/50], Loss: 0.4231
Epoch [20/50], Loss: 0.2156  
Epoch [30/50], Loss: 0.1123
Epoch [40/50], Loss: 0.0678
Epoch [50/50], Loss: 0.0452
```

**Good signs:**
- Loss decreasing steadily
- Final loss < 0.1 (excellent)
- Loss plateauing (model converged)

### **7. Real-time Analysis:**

While training, the model is discovering:
- **Spatial patterns**: How coordinates relate to each other
- **Temporal patterns**: How movement evolves over time  
- **Velocity patterns**: Normal vs abnormal speed profiles
- **Route patterns**: Typical vs suspicious trajectories

### **8. Final Output Will Show:**
- Precision/Recall/F1 scores for anomaly detection
- Confusion matrix (true positives, false positives)
- ROC AUC score (overall performance)

The model is essentially learning "what normal mobility looks like" and flagging anything that deviates significantly from these patterns! 🎯


timesnet.py 

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from geopy.distance import geodesic
import time

class GPSDataset(Dataset):
    """Custom dataset to avoid loading all data into GPU memory at once"""
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx].astype(np.float32), self.labels[idx].astype(np.float32)

class TimesNetGPS(nn.Module):
    def __init__(self, input_dim, seq_len, pred_len=5, d_model=64, d_ff=256, 
                 n_heads=4, e_layers=2, dropout=0.1):
        super(TimesNetGPS, self).__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.d_model = d_model

        # Input projection
        self.embedding = nn.Linear(input_dim, d_model)
        self.embed_norm = nn.LayerNorm(d_model)
        
        # TimesNet components - Simplified architecture
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(d_model),
            nn.Dropout(dropout),
            nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(d_model)
        )
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=d_ff, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        
        # Anomaly detection head
        self.anomaly_head = nn.Sequential(
            nn.Linear(d_model * seq_len, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        batch_size = x.size(0)
        
        # Embedding with normalization
        x_embed = self.embedding(x)  # [batch_size, seq_len, d_model]
        x_embed = self.embed_norm(x_embed)
        
        # 1D Convolution approach (simpler and more efficient)
        x_conv = x_embed.permute(0, 2, 1)  # [batch_size, d_model, seq_len]
        x_conv = self.conv_layers(x_conv)
        x_conv = x_conv.permute(0, 2, 1)  # [batch_size, seq_len, d_model]
        
        # Add residual connection
        x_trans = x_embed + x_conv
        
        # Transformer encoding
        encoded = self.transformer_encoder(x_trans)  # [batch_size, seq_len, d_model]
        
        # Anomaly detection
        flattened = encoded.reshape(batch_size, -1)
        anomaly_score = self.anomaly_head(flattened)
        
        return anomaly_score.squeeze()

class GPSAnomalyDetector:
    def __init__(self, input_dim, seq_len, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.seq_len = seq_len
        self.input_dim = input_dim
        
        self.model = TimesNetGPS(
            input_dim=input_dim,
            seq_len=seq_len,
            d_model=64,
            n_heads=4,
            e_layers=2,
            dropout=0.2
        ).to(device)
        
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4, weight_decay=1e-5)
        
    def create_sequences(self, df, sequence_length=20, max_sequences_per_traj=50):
        """Create sequences from GPS trajectory data with limits to avoid memory issues"""
        sequences = []
        labels = []
        
        # Group by user and trajectory
        groups = list(df.groupby(['user_id', 'trajectory_id']))
        
        for (user_id, traj_id), group in tqdm(groups, desc="Creating sequences"):
            group = group.sort_values(['date', 'time']).reset_index(drop=True)
            
            if len(group) < sequence_length:
                continue
            
            # Use only the 5 main features
            features = group[['latitude', 'longitude', 'distance', 'delta_time', 'speed']].values
            
            # Create sequences with limit to avoid too many from one trajectory
            seq_count = 0
            for i in range(0, len(features) - sequence_length, 5):  # Skip steps to reduce number
                if seq_count >= max_sequences_per_traj:
                    break
                    
                sequence = features[i:i+sequence_length]
                
                # Enhanced anomaly detection
                is_anomaly = self.detect_anomaly(sequence)
                
                sequences.append(sequence)
                labels.append(is_anomaly)
                seq_count += 1
        
        print(f"Created {len(sequences)} sequences (reduced for memory)")
        return np.array(sequences), np.array(labels)
    
    def detect_anomaly(self, sequence):
        """Enhanced anomaly detection with multiple criteria"""
        latitudes = sequence[:, 0]
        longitudes = sequence[:, 1]
        speeds = sequence[:, 4]
        distances = sequence[:, 2]
        delta_times = sequence[:, 3]
        
        # Multiple anomaly criteria
        avg_speed = np.mean(speeds)
        speed_std = np.std(speeds)
        max_speed = np.max(speeds)
        
        # Rule 1: High speed (m/s to km/h conversion: * 3.6)
        high_speed = (avg_speed * 3.6) > 120 or (max_speed * 3.6) > 160
        
        # Rule 2: Erratic speed changes
        erratic_speed = speed_std > (avg_speed * 0.5)  # 50% of average speed as std
        
        # Rule 3: Unusual location changes
        lat_range = np.max(latitudes) - np.min(latitudes)
        lon_range = np.max(longitudes) - np.min(longitudes)
        unusual_movement = (lat_range > 0.05) or (lon_range > 0.05)
        
        # Rule 4: Speed anomaly from distance/time
        total_time = np.sum(delta_times[1:])
        speed_anomaly = False
        if total_time > 0:
            total_distance = np.sum(distances[1:])
            avg_speed_calc = total_distance / total_time
            speed_anomaly = avg_speed_calc > 40  # > 144 km/h
        
        return 1 if (high_speed or erratic_speed or unusual_movement or speed_anomaly) else 0
    
    def train(self, sequences, labels, epochs=10, batch_size=32, validation_split=0.2):
        """Train the TimesNet model with memory-efficient approach"""
        print("Creating datasets...")
        
        # Use a subset if too large
        max_samples = 50000
        if len(sequences) > max_samples:
            indices = np.random.choice(len(sequences), max_samples, replace=False)
            sequences = sequences[indices]
            labels = labels[indices]
            print(f"Using subset of {max_samples} samples for training")
        
        # Split data
        split_idx = int(len(sequences) * (1 - validation_split))
        X_train, X_val = sequences[:split_idx], sequences[split_idx:]
        y_train, y_val = labels[:split_idx], labels[split_idx:]
        
        # Create datasets (keep data on CPU)
        train_dataset = GPSDataset(X_train, y_train)
        val_dataset = GPSDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        print(f"Starting training with {len(X_train)} samples, {len(X_val)} validation")
        
        best_loss = float('inf')
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            start_time = time.time()
            
            for batch_x, batch_y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
                # Move to device batch by batch
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    predictions = self.model(batch_x)
                    loss = self.criterion(predictions, batch_y)
                    val_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            epoch_time = time.time() - start_time
            print(f'Epoch {epoch+1}/{epochs} - {epoch_time:.1f}s - '
                  f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
            
            # Save best model
            if avg_val_loss < best_loss:
                best_loss = avg_val_loss
                self.save_model('best_gps_model.pth')
    
    def predict(self, sequences, batch_size=1024):
        """Predict anomaly scores in batches to avoid memory issues"""
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch = sequences[i:i+batch_size]
                batch_tensor = torch.FloatTensor(batch).to(self.device)
                batch_preds = self.model(batch_tensor)
                predictions.extend(batch_preds.cpu().numpy())
        
        return np.array(predictions)
    
    def save_model(self, path):
        """Save model weights"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'input_dim': self.input_dim,
            'seq_len': self.seq_len
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load model weights"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from {path}")






	    gps_data = pd.read_csv(r"../data/gps_preprocessed/gps_preprocessed.csv")
            iot_data = pd.read_csv(r"../data/iot/processed/iot_fully_processed.csv") 
            url_data = pd.read_csv(r"../data/urls_preprocessed/urls_features_ultimate.csv")




(venv) PS C:\Users\fanne\Desktop\Multimodal Threat Detection\src> python train/train_cross_attention.py
✅ Successfully imported MultimodalFusionTrainer
🚀 Starting Cross-Attention Fusion Training
============================================================
Using device: cpu
📦 Loading multimodal dataset...
📊 Loading real multimodal data...
   Dropped non-numeric column: attack_type_name
   Dropped non-numeric column: source_file
   Dropped non-numeric column: url
✅ Real data loaded: 5000 samples
   GPS: (5000, 12), IoT: (5000, 41), URL: (5000, 35)
📊 Dataset created:
   gps_features: torch.Size([5000, 12])
   iot_features: torch.Size([5000, 41])
   url_features: torch.Size([5000, 35])
   labels: torch.Size([5000])
🔥 Training cross-attention fusion model...
💾 Fusion model saved to ../results/checkpoints/high_accuracy_fusion.pth
  💾 New best model: 75.30% accuracy!
Epoch 2/50: Train Loss: 0.8449, Train Acc: 73.30%, Val Acc: 75.30%
Epoch 3/50: Train Loss: 0.8072, Train Acc: 73.30%, Val Acc: 75.30%
Epoch 4/50: Train Loss: 0.8030, Train Acc: 73.30%, Val Acc: 75.30%
Epoch 5/50: Train Loss: 0.8052, Train Acc: 73.30%, Val Acc: 75.30%
Epoch 6/50: Train Loss: 0.8044, Train Acc: 73.30%, Val Acc: 75.30%
Epoch 7/50: Train Loss: 0.8037, Train Acc: 73.30%, Val Acc: 75.30%
Epoch 8/50: Train Loss: 0.8040, Train Acc: 73.30%, Val Acc: 75.30%
Epoch 9/50: Train Loss: 0.8013, Train Acc: 73.30%, Val Acc: 75.30%
🛑 Early stopping at epoch 9
🎉 Best validation accuracy: 75.30%
🎉 Training completed!
📊 Final Accuracy: 75.30%