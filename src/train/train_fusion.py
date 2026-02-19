import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import sys
import pandas as pd

# Add project root to path
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
sys.path.append(str(project_root))

from src.models.fusion_transformer import CrossAttentionFusion, MultimodalThreatDetector
from src.models.distilbert_url import URLAnomalyDetector, URLDataset, EnhancedDistilBERTURLClassifier, DistilBERTURLClassifier
from src.models.fedformer_iot import IoTAnomalyDetector
from src.models.timesnet import GPSAnomalyDetector

class MultimodalDataset(Dataset):
    def __init__(self, iot_data, url_data, gps_data, labels):
        self.iot_data = iot_data
        self.url_data = url_data
        self.gps_data = gps_data
        self.labels = labels
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'iot': torch.FloatTensor(self.iot_data[idx]),
            'url': torch.FloatTensor(self.url_data[idx]),
            'gps': torch.FloatTensor(self.gps_data[idx]),
            'label': torch.LongTensor([self.labels[idx]])
        }

def load_and_extract_features():
    """Load data and extract features from all models"""
    print("Loading data and extracting features...")
    
    # Load your preprocessed data
    url_df = pd.read_csv('data/urls_preprocessed/urls_features.csv')
    
    # ✅ DEBUG: Check what features we actually have
    print(f"Original columns: {list(url_df.columns)}")
    print(f"Number of features: {len(url_df.columns) - 2}")  # minus url and label
    
    # Take balanced samples (500 per class)
    sampled_dfs = []
    for label in [0, 1, 2, 3]:
        class_df = url_df[url_df['label'] == label].sample(500, random_state=42)
        sampled_dfs.append(class_df)
    url_df_balanced = pd.concat(sampled_dfs)
    
    # ✅ Check balanced dataset features
    feature_columns = [col for col in url_df_balanced.columns if col not in ['url', 'label']]
    print(f"Feature columns in balanced data: {feature_columns}")
    print(f"Number of features in balanced data: {len(feature_columns)}")
    
    # Initialize URL detector
    url_detector = URLAnomalyDetector()
    
    # ✅ LOAD WITH CORRECT NUM_FEATURES
    url_detector.num_features = len(feature_columns)  # Set actual number of features
    url_detector.load_model(
        "results/checkpoints/distilbert_url_best_high_acc.pth", 
        num_labels=4, 
        compatible_enhanced=True,
        dropout_rate=0.3
    )
    
    print(f"Model loaded with {url_detector.num_features} features")
    
    # ... rest of your code ...
    
    # ... rest of your code ...
    
    print(f"Model loaded with {url_detector.num_features} features")
    
    # Extract URL features
    print("Extracting URL features...")
    url_features = []
    url_labels = []
    
    # Batch processing for URL features
    batch_size = 32
    for i in range(0, len(url_df_balanced), batch_size):
        batch_df = url_df_balanced.iloc[i:i+batch_size]
        urls = batch_df['url'].values
        features = batch_df.drop(['url', 'label'], axis=1).values
        labels = batch_df['label'].values
        
        # Tokenize URLs
        encodings = url_detector.tokenizer(
            urls.tolist(),
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Extract features
        with torch.no_grad():
            url_feat = url_detector.model.extract_features(
                encodings['input_ids'],
                encodings['attention_mask'],
                torch.tensor(features).float()
            )
            url_features.append(url_feat.numpy())
            url_labels.append(labels)
    
    url_features = np.vstack(url_features)
    url_labels = np.concatenate(url_labels)
    
    print(f"URL features: {url_features.shape}")
    
    # For now, use mock IoT and GPS features
    iot_features = np.random.randn(len(url_df_balanced), 256)
    gps_features = np.random.randn(len(url_df_balanced), 128)
    
    return iot_features, url_features, gps_features, url_labels

def train_fusion_model():
    """Train the multimodal fusion model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load and extract features
    iot_features, url_features, gps_features, labels = load_and_extract_features()
    
    # Create dataset
    dataset = MultimodalDataset(iot_features, url_features, gps_features, labels)
    
    # Split data
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)
    
    # Create fusion model
    fusion_model = CrossAttentionFusion().to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(fusion_model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    best_accuracy = 0
    patience = 5
    
    print("Starting multimodal fusion training...")
    
    for epoch in range(20):
        # Training
        fusion_model.train()
        train_loss = 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            iot_data = batch['iot'].to(device)
            url_data = batch['url'].to(device)
            gps_data = batch['gps'].to(device)
            labels = batch['label'].squeeze().to(device)
            
            # Forward pass
            logits = fusion_model(iot_data, url_data, gps_data)
            loss = criterion(logits, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion_model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        fusion_model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                iot_data = batch['iot'].to(device)
                url_data = batch['url'].to(device)
                gps_data = batch['gps'].to(device)
                labels = batch['label'].squeeze().to(device)
                
                logits = fusion_model(iot_data, url_data, gps_data)
                loss = criterion(logits, labels)
                
                val_loss += loss.item()
                
                _, predicted = logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_accuracy = 100 * correct / total
        scheduler.step(val_loss)
        
        print(f'Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, '
              f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_accuracy:.2f}%')
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(fusion_model.state_dict(), 'results/checkpoints/fusion_model_best.pth')
            print(f'  ↳ New best model saved! Accuracy: {best_accuracy:.2f}%')
    
    print(f"Best validation accuracy: {best_accuracy:.2f}%")
    return best_accuracy

if __name__ == "__main__":
    Path('results/checkpoints').mkdir(parents=True, exist_ok=True)
    
    best_acc = train_fusion_model()
    print(f"🎉 Multimodal fusion training complete! Final Accuracy: {best_acc:.2f}%")