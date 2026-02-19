import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import argparse
import joblib
import json

# Add parent directory to path to import models
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.distilbert_url import NumericalURLClassifier, URLDataset

def find_data_file():
    """Find the data file in common locations"""
    possible_paths = [
        r"C:\Users\fanne\Desktop\New folder\MTD-2\data\urls_preprocessed\urls_features.csv",
        "data/urls_preprocessed/urls_features.csv",
        "../data/urls_preprocessed/urls_features.csv",
        "urls_features.csv",
        "data/url_dataset.csv"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"✅ Found data file: {path}")
            return path
    
    # If no file found, list available files
    print("❌ Data file not found. Looking for files in data directory...")
    
    # Check the specific directory you mentioned
    specific_dir = r"C:\Users\fanne\Desktop\New folder\MTD-2\data\urls_preprocessed"
    if os.path.exists(specific_dir):
        data_files = os.listdir(specific_dir)
        print(f"📁 Files in {specific_dir}: {data_files}")
    
    if os.path.exists("data"):
        data_files = os.listdir("data")
        print(f"📁 Files in data directory: {data_files}")
    if os.path.exists("../data"):
        data_files = os.listdir("../data")
        print(f"📁 Files in ../data directory: {data_files}")
    
    return None

def prepare_datasets(classifier, data_path, test_size=0.2, val_size=0.2, random_state=42):
    """Prepare train, validation, and test datasets"""
    
    # Load data using the SAME classifier instance
    features, labels = classifier.load_data(data_path)
    
    # Split into train+val and test
    X_temp, X_test, y_temp, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    # Split train+val into train and val
    val_relative_size = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_relative_size, random_state=random_state, stratify=y_temp
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✅ Training set: {X_train_scaled.shape}")
    print(f"✅ Validation set: {X_val_scaled.shape}")
    print(f"✅ Test set: {X_test_scaled.shape}")
    
    # Create datasets
    train_dataset = URLDataset(X_train_scaled, y_train)
    val_dataset = URLDataset(X_val_scaled, y_val)
    test_dataset = URLDataset(X_test_scaled, y_test)
    
    return train_dataset, val_dataset, test_dataset, scaler, classifier.feature_columns

def create_sample_dataset(output_path="data/url_dataset.csv"):
    """Create a sample dataset for testing if no data file exists"""
    print("📝 Creating sample dataset for testing...")
    
    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    
    # Generate sample data with the exact features you mentioned
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = {
        'url': [f'http://example{i}.com/path' for i in range(n_samples)],
        'url_length': np.random.randint(10, 200, n_samples),
        'num_dots': np.random.randint(1, 5, n_samples),
        'num_slashes': np.random.randint(1, 10, n_samples),
        'num_digits': np.random.randint(0, 20, n_samples),
        'has_https': np.random.randint(0, 2, n_samples),
        'num_special_chars': np.random.randint(0, 15, n_samples),
        'domain_length': np.random.randint(5, 50, n_samples),
        'num_subdomains': np.random.randint(0, 4, n_samples),
        'tld_encoded': np.random.randint(0, 5, n_samples),
        'label': np.random.randint(0, 4, n_samples)  # 4 classes: 0,1,2,3
    }
    
    df = pd.DataFrame(sample_data)
    df.to_csv(output_path, index=False)
    print(f"✅ Sample dataset created at: {output_path}")
    print(f"📊 Dataset shape: {df.shape}")
    print(f"🔢 Label distribution:\n{df['label'].value_counts().sort_index()}")
    
    return output_path

def train_numerical_model(data_path, enhanced=True, epochs=20, batch_size=64, learning_rate=1e-3):
    """Train model using only numerical features"""
    
    print("🚀 Training Numerical Features Model")
    print("=" * 50)
    
    # ✅ FIX: Create ONE classifier instance and use it throughout
    classifier = NumericalURLClassifier()
    
    # Prepare datasets using the SAME classifier instance
    train_dataset, val_dataset, test_dataset, scaler, feature_columns = prepare_datasets(
        classifier, data_path
    )
    
    # Create model using the SAME classifier instance (which now has num_features set)
    classifier.create_model(enhanced=enhanced)
    
    # Train model
    print("\n🎯 Starting Training...")
    best_val_accuracy = classifier.train(
        train_dataset, 
        val_dataset, 
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        enhanced=enhanced
    )
    
    print(f"\n✅ Best Validation Accuracy: {best_val_accuracy:.4f}")
    
    # Evaluate on test set
    print("\n📊 Final Evaluation on Test Set:")
    accuracy, report, cm, probs = classifier.detailed_evaluate(test_dataset)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Save the scaler for future use
    os.makedirs('results/scalers', exist_ok=True)
    scaler_path = 'results/scalers/numerical_features_scaler.pkl'
    joblib.dump(scaler, scaler_path)
    print(f"\n💾 Scaler saved to: {scaler_path}")
    
    # Save feature columns
    feature_info = {
        'feature_columns': feature_columns,
        'num_features': len(feature_columns)
    }
    os.makedirs('results', exist_ok=True)
    with open('results/feature_columns.json', 'w') as f:
        json.dump(feature_info, f, indent=2)
    print(f"💾 Feature columns saved to: results/feature_columns.json")
    
    return classifier, accuracy

def compare_models(data_path):
    """Compare basic vs enhanced models"""
    
    print("🔍 Comparing Basic vs Enhanced Models")
    print("=" * 50)
    
    # Train basic model
    print("\n🧪 Training Basic Model...")
    basic_classifier, basic_accuracy = train_numerical_model(data_path, enhanced=False, epochs=15)
    
    print("\n" + "="*50)
    
    # Train enhanced model
    print("\n🚀 Training Enhanced Model...")
    enhanced_classifier, enhanced_accuracy = train_numerical_model(data_path, enhanced=True, epochs=20)
    
    print("\n📈 Comparison Results:")
    print(f"Basic Model Test Accuracy:    {basic_accuracy:.4f}")
    print(f"Enhanced Model Test Accuracy: {enhanced_accuracy:.4f}")
    print(f"Improvement:                 {enhanced_accuracy - basic_accuracy:+.4f}")

def main():
    parser = argparse.ArgumentParser(description='Train numerical features model')
    parser.add_argument('--data_path', type=str, default=None, help='Path to data file')
    parser.add_argument('--create_sample', action='store_true', help='Create sample dataset')
    parser.add_argument('--compare', action='store_true', help='Compare basic vs enhanced models')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    
    args = parser.parse_args()
    
    # Handle data path
    if args.create_sample:
        data_path = create_sample_dataset()
    elif args.data_path:
        data_path = args.data_path
        if not os.path.exists(data_path):
            print(f"❌ Provided data path does not exist: {data_path}")
            return
    else:
        data_path = find_data_file()
        if data_path is None:
            print("❌ No data file found. Use --create_sample to create a sample dataset.")
            print("💡 Or provide a data path with --data_path")
            return
    
    print(f"✅ Using data file: {data_path}")
    
    # Train model
    if args.compare:
        compare_models(data_path)
    else:
        classifier, accuracy = train_numerical_model(
            data_path, 
            enhanced=True, 
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr
        )
        print(f"\n🎉 Training completed! Final test accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    main()



























# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from transformers import DistilBertModel, DistilBertTokenizer
# import pandas as pd
# import numpy as np
# import math
# from tqdm import tqdm
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from torch.utils.data import Dataset, DataLoader
# from pathlib import Path
# import warnings
# warnings.filterwarnings('ignore')

# class URLDataset(Dataset):
#     def __init__(self, urls, features, labels, tokenizer, max_length=128):
#         self.urls = urls
#         self.features = features
#         self.labels = labels
#         self.tokenizer = tokenizer
#         self.max_length = max_length
        
#         # Pre-tokenize all URLs during initialization
#         print("Pre-tokenizing URLs...")
#         self.encodings = self._pre_tokenize_urls(urls)
    
#     def _pre_tokenize_urls(self, urls):
#         # Tokenize in batches for efficiency
#         batch_size = 500
#         all_input_ids = []
#         all_attention_masks = []
        
#         for i in tqdm(range(0, len(urls), batch_size), desc="Tokenizing URLs"):
#             batch_urls = urls[i:i+batch_size].tolist()
#             encodings = self.tokenizer(
#                 batch_urls,
#                 max_length=self.max_length,
#                 padding='max_length',
#                 truncation=True,
#                 return_tensors='pt'
#             )
#             all_input_ids.append(encodings['input_ids'])
#             all_attention_masks.append(encodings['attention_mask'])
        
#         # Combine all batches
#         return {
#             'input_ids': torch.cat(all_input_ids),
#             'attention_mask': torch.cat(all_attention_masks)
#         }
    
#     def __len__(self):
#         return len(self.urls)
    
#     def __getitem__(self, idx):
#         features = self.features[idx]
#         label = self.labels[idx]
        
#         return {
#             'input_ids': self.encodings['input_ids'][idx],
#             'attention_mask': self.encodings['attention_mask'][idx],
#             'features': torch.FloatTensor(features),
#             'labels': torch.LongTensor([label])
#         }

# class HighAccuracyDistilBERTURLClassifier(nn.Module):
#     def __init__(self, num_features, num_labels=4, hidden_size=768, dropout_rate=0.4):
#         super(HighAccuracyDistilBERTURLClassifier, self).__init__()
        
#         # DistilBERT with strategic unfreezing
#         self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
#         # Unfreeze layers gradually
#         for param in self.distilbert.parameters():
#             param.requires_grad = False
            
#         # Unfreeze last 3 layers + embeddings
#         for layer in self.distilbert.transformer.layer[-3:]:
#             for param in layer.parameters():
#                 param.requires_grad = True
#         for param in self.distilbert.embeddings.parameters():
#             param.requires_grad = True
        
#         # Enhanced feature processing
#         self.feature_processor = nn.Sequential(
#             nn.Linear(num_features, 256),
#             nn.BatchNorm1d(256),
#             nn.GELU(),
#             nn.Dropout(dropout_rate),
#             nn.Linear(256, 128),
#             nn.BatchNorm1d(128),
#             nn.GELU(),
#             nn.Dropout(dropout_rate),
#             nn.Linear(128, 64)
#         )
        
#         # Attention mechanism for feature fusion
#         self.feature_attention = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        
#         # Enhanced classifier
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_size + 64, 512),
#             nn.BatchNorm1d(512),
#             nn.GELU(),
#             nn.Dropout(dropout_rate),
#             nn.Linear(512, 256),
#             nn.BatchNorm1d(256),
#             nn.GELU(),
#             nn.Dropout(dropout_rate),
#             nn.Linear(256, num_labels)
#         )
        
#         # Layer normalization and dropout
#         self.layer_norm = nn.LayerNorm(hidden_size + 64)
#         self.dropout = nn.Dropout(dropout_rate)
        
#     def forward(self, input_ids, attention_mask, features):
#         # Process URL text with DistilBERT
#         text_output = self.distilbert(
#             input_ids=input_ids,
#             attention_mask=attention_mask
#         )
#         text_embedding = text_output.last_hidden_state[:, 0, :]  # [CLS] token
        
#         # Process numerical features with attention
#         feature_embedding = self.feature_processor(features)
#         feature_embedding, _ = self.feature_attention(
#             feature_embedding.unsqueeze(1), 
#             feature_embedding.unsqueeze(1), 
#             feature_embedding.unsqueeze(1)
#         )
#         feature_embedding = feature_embedding.squeeze(1)
        
#         # Combine embeddings with normalization
#         combined = torch.cat([text_embedding, feature_embedding], dim=1)
#         combined = self.layer_norm(combined)
#         combined = self.dropout(combined)
        
#         # Classification
#         logits = self.classifier(combined)
        
#         return logits

# class FocalLoss(nn.Module):
#     def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
#         super().__init__()
#         self.alpha = alpha
#         self.gamma = gamma
#         self.reduction = reduction
#         self.ce_loss = nn.CrossEntropyLoss(reduction='none')

#     def forward(self, inputs, targets):
#         ce_loss = self.ce_loss(inputs, targets)
#         pt = torch.exp(-ce_loss)
        
#         if self.alpha is not None:
#             alpha = self.alpha
#             if isinstance(alpha, (list, np.ndarray)):
#                 alpha = torch.tensor(alpha, device=inputs.device, dtype=inputs.dtype)
#             alpha = alpha[targets]
#             focal_loss = alpha * (1 - pt) ** self.gamma * ce_loss
#         else:
#             focal_loss = (1 - pt) ** self.gamma * ce_loss
        
#         if self.reduction == 'mean':
#             return focal_loss.mean()
#         elif self.reduction == 'sum':
#             return focal_loss.sum()
#         return focal_loss

# class URLAnomalyDetector:
#     def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu' , num_features=None):
#         self.device = device
#         print(f"Using device: {self.device}")
#         self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
#         self.model = None
#         self.num_features = num_features 
    
#     def enhanced_preprocessing(self, data_path):
#         """Enhanced data loading with additional preprocessing"""
#         df = pd.read_csv(data_path)
        
#         # Add URL features
#         df['url_length'] = df['url'].apply(len)
#         df['digit_ratio'] = df['url'].apply(lambda x: sum(c.isdigit() for c in x) / len(x) if len(x) > 0 else 0)
#         df['special_char_ratio'] = df['url'].apply(lambda x: sum(not c.isalnum() for c in x) / len(x) if len(x) > 0 else 0)
#         df['has_https'] = df['url'].str.startswith('https').astype(int)
#         df['num_subdomains'] = df['url'].apply(lambda x: x.count('.') - 1 if x.count('.') > 1 else 0)
        
#         print(f"Enhanced dataset shape: {df.shape}")
#         print(f"Label distribution:\n{df['label'].value_counts()}")
        
#         # Separate URLs, features, and labels
#         urls = df['url'].values
#         feature_columns = [col for col in df.columns if col not in ['url', 'label']]
#         features = df[feature_columns].values
#         labels = df['label'].values
        
#         self.num_features = features.shape[1]
#         self.feature_columns = feature_columns
        
#         return urls, features, labels, feature_columns
    
#     def create_high_accuracy_model(self, num_labels=4, dropout_rate=0.4):
#         """Initialize high accuracy model"""
#         self.model = HighAccuracyDistilBERTURLClassifier(
#             num_features=self.num_features,
#             num_labels=num_labels,
#             dropout_rate=dropout_rate
#         ).to(self.device)
#         print("High accuracy model created!")
    
#     def max_accuracy_train(self, train_dataset, val_dataset, epochs=20, batch_size=16, 
#                           learning_rate=2e-5, warmup_epochs=3):
#         """Maximum accuracy training protocol"""
        
#         train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
#         val_loader = DataLoader(val_dataset, batch_size=batch_size)

#         # Calculate class weights with smoothing
#         all_labels = []
#         for i in range(len(train_dataset)):
#             all_labels.append(train_dataset.labels[i])
        
#         class_counts = np.bincount(all_labels)
#         class_weights = 1.0 / (class_counts + 1)
#         class_weights = class_weights / class_weights.sum() * len(class_counts)
#         class_weights = torch.FloatTensor(class_weights).to(self.device)

#         # Use Focal Loss for hard examples
#         criterion = FocalLoss(alpha=class_weights, gamma=2.0)
        
#         # Optimizer with weight decay
#         optimizer = torch.optim.AdamW(
#             self.model.parameters(), 
#             lr=learning_rate,
#             weight_decay=0.01,
#             betas=(0.9, 0.999),
#             eps=1e-8
#         )
        
#         # Warmup + cosine annealing scheduler
#         def lr_lambda(epoch):
#             if epoch < warmup_epochs:
#                 return float(epoch) / float(max(1, warmup_epochs))
#             progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
#             return 0.5 * (1 + math.cos(math.pi * progress))
        
#         scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
#         best_val_accuracy = 0
#         patience_counter = 0
#         patience = 5
        
#         for epoch in range(epochs):
#             # Training phase
#             self.model.train()
#             train_loss = 0
#             correct = 0
#             total = 0
            
#             progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
#             for batch in progress_bar:
#                 optimizer.zero_grad()
                
#                 input_ids = batch['input_ids'].to(self.device)
#                 attention_mask = batch['attention_mask'].to(self.device)
#                 features = batch['features'].to(self.device)
#                 labels = batch['labels'].to(self.device).squeeze()
                
#                 outputs = self.model(input_ids, attention_mask, features)
#                 loss = criterion(outputs, labels)
                
#                 loss.backward()
#                 torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#                 optimizer.step()
                
#                 train_loss += loss.item()
#                 _, predicted = outputs.max(1)
#                 total += labels.size(0)
#                 correct += predicted.eq(labels).sum().item()
                
#                 progress_bar.set_postfix({
#                     'loss': f'{loss.item():.4f}',
#                     'acc': f'{100.*correct/total:.2f}%'
#                 })
            
#             # Update learning rate
#             scheduler.step()
            
#             # Validation phase
#             val_accuracy, val_loss, val_report, cm, _ = self.enhanced_evaluate(val_loader, criterion)
            
#             print(f'Epoch {epoch+1}:')
#             print(f'  Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {100.*correct/total:.2f}%')
#             print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
#             print(f'  Learning Rate: {scheduler.get_last_lr()[0]:.2e}')
            
#             # Save best model
#             if val_accuracy > best_val_accuracy:
#                 best_val_accuracy = val_accuracy
#                 self.save_model('results/checkpoints/distilbert_url_best_high_acc.pth')
#                 patience_counter = 0
#                 print('  ↳ New best model saved!')
#             else:
#                 patience_counter += 1
                
#             # Early stopping
#             if patience_counter >= patience:
#                 print(f'Early stopping triggered after {epoch+1} epochs')
#                 break
                
#         return best_val_accuracy
    
#     def enhanced_evaluate(self, data_loader, criterion=None):
#         """Comprehensive evaluation"""
#         self.model.eval()
#         loss = 0
#         all_preds = []
#         all_probs = []
#         all_true = []
        
#         with torch.no_grad():
#             for batch in data_loader:
#                 input_ids = batch['input_ids'].to(self.device)
#                 attention_mask = batch['attention_mask'].to(self.device)
#                 features = batch['features'].to(self.device)
#                 labels = batch['labels'].to(self.device).squeeze()
                
#                 outputs = self.model(input_ids, attention_mask, features)
                
#                 if criterion:
#                     loss += criterion(outputs, labels).item()
                
#                 probs = F.softmax(outputs, dim=1)
#                 preds = torch.argmax(outputs, dim=1)
                
#                 all_preds.extend(preds.cpu().numpy())
#                 all_probs.extend(probs.cpu().numpy())
#                 all_true.extend(labels.cpu().numpy())
        
#         accuracy = accuracy_score(all_true, all_preds)
#         if criterion:
#             loss /= len(data_loader)
        
#         report = classification_report(all_true, all_preds, 
#                                      target_names=['benign', 'phishing', 'malware', 'defacement'])
#         cm = confusion_matrix(all_true, all_preds)
        
#         return accuracy, loss, report, cm, all_probs
    
#     def save_model(self, path):
#         """Save model weights"""
#         Path(path).parent.mkdir(parents=True, exist_ok=True)
#         torch.save({
#             'model_state_dict': self.model.state_dict(),
#             'num_features': self.num_features  # ✅ Ensure this is saved
#         }, path)
#         print(f"Model saved with {self.num_features} features")
    
#     def load_model(self, path, num_labels=4):
#         """Load model weights properly"""
#         # Load checkpoint
#         checkpoint = torch.load(path, map_location=self.device)
        
#         # ✅ FIRST set num_features from checkpoint
#         self.num_features = checkpoint['num_features']
#         print(f"Loading model with {self.num_features} features")
        
#         # ✅ THEN create the model
#         self.create_model(num_labels)  # This should use self.num_features
        
#         # ✅ FINALLY load the weights
#         self.model.load_state_dict(checkpoint['model_state_dict'])
        
#         print(f"Model successfully loaded from {path}")

# # Manual train/test split
# def manual_train_test_split(indices, labels, test_size=0.2, val_size=0.1, random_state=42):
#     np.random.seed(random_state)
    
#     train_indices = []
#     val_indices = []
#     test_indices = []
    
#     for label in np.unique(labels):
#         label_indices = indices[labels == label]
#         np.random.shuffle(label_indices)
        
#         n_total = len(label_indices)
#         n_test = int(n_total * test_size)
#         n_val = int(n_total * val_size)
        
#         test_indices.extend(label_indices[:n_test])
#         val_indices.extend(label_indices[n_test:n_test+n_val])
#         train_indices.extend(label_indices[n_test+n_val:])
    
#     return np.array(train_indices), np.array(val_indices), np.array(test_indices)

# def main():
#     # Initialize detector
#     detector = URLAnomalyDetector()
    
#     # Load and preprocess data
#     print("Loading and preprocessing data...")
#     urls, features, labels, feature_columns = detector.enhanced_preprocessing('data/urls_preprocessed/urls_features.csv')
    
#     # Create balanced dataset
#     print("Creating balanced dataset...")
#     sampled_indices = []
#     for label in [0, 1, 2, 3]:
#         label_indices = np.where(labels == label)[0]
#         if len(label_indices) > 600:  # Increased samples
#             label_indices = np.random.choice(label_indices, 600, replace=False)
#         sampled_indices.extend(label_indices)
    
#     urls = urls[sampled_indices]
#     features = features[sampled_indices]
#     labels = labels[sampled_indices]
    
#     # Split data
#     print("Splitting data...")
#     indices = np.arange(len(urls))
#     train_idx, val_idx, test_idx = manual_train_test_split(indices, labels)
    
#     # Create datasets
#     print("Creating datasets...")
#     train_dataset = URLDataset(urls[train_idx], features[train_idx], labels[train_idx], detector.tokenizer)
#     val_dataset = URLDataset(urls[val_idx], features[val_idx], labels[val_idx], detector.tokenizer)
#     test_dataset = URLDataset(urls[test_idx], features[test_idx], labels[test_idx], detector.tokenizer)
    
#     print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    
#     # Create and train high accuracy model
#     detector.create_high_accuracy_model(num_labels=4)
    
#     print("Starting maximum accuracy training...")
#     best_accuracy = detector.max_accuracy_train(
#         train_dataset, 
#         val_dataset, 
#         epochs=20,  # More epochs
#         batch_size=16,
#         learning_rate=2e-5,
#         warmup_epochs=3
#     )
    
#     print(f"Best validation accuracy: {best_accuracy:.4f}")
    
#     # Final evaluation
#     print("\n" + "="*60)
#     print("FINAL EVALUATION ON TEST SET")
#     print("="*60)
    
#     test_loader = DataLoader(test_dataset, batch_size=16)
#     test_accuracy, test_loss, test_report, test_cm, test_probs = detector.enhanced_evaluate(test_loader)
    
#     print(f"Test Accuracy: {test_accuracy:.4f}")
#     print(f"Test Loss: {test_loss:.4f}")
    
#     print("\nClassification Report:")
#     print(test_report)
    
#     print("\nConfusion Matrix:")
#     print(test_cm)
    
#     # Save final model
#     detector.save_model('results/checkpoints/distilbert_url_max_accuracy.pth')
#     print("\nMaximum accuracy model saved!")

# if __name__ == "__main__":
#     main()
    
    
    
    
    
    
    
    
    
    
    

# import torch
# import torch.nn as nn
# from transformers import DistilBertModel, DistilBertTokenizer, DistilBertConfig
# import pandas as pd
# import numpy as np
# import math
# from tqdm import tqdm
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
# from torch.utils.data import Dataset, DataLoader
# from pathlib import Path
# import matplotlib.pyplot as plt
# import seaborn as sns

# class URLDataset(Dataset):
#     def __init__(self, urls, features, labels, tokenizer, max_length=128):
#         self.urls = urls
#         self.features = features
#         self.labels = labels
#         self.tokenizer = tokenizer
#         self.max_length = max_length
        
#         # Pre-tokenize all URLs during initialization
#         print("Pre-tokenizing URLs...")
#         self.encodings = self._pre_tokenize_urls(urls)
    
        
#     def _pre_tokenize_urls(self, urls):
#         # Tokenize in batches for efficiency
#         batch_size = 500  # Smaller batch size for CPU
#         all_input_ids = []
#         all_attention_masks = []
        
#         for i in tqdm(range(0, len(urls), batch_size), desc="Tokenizing URLs"):
#             batch_urls = urls[i:i+batch_size].tolist()
#             encodings = self.tokenizer(
#                 batch_urls,
#                 max_length=self.max_length,
#                 padding='max_length',
#                 truncation=True,
#                 return_tensors='pt'
#             )
#             all_input_ids.append(encodings['input_ids'])
#             all_attention_masks.append(encodings['attention_mask'])
        
#         # Combine all batches
#         return {
#             'input_ids': torch.cat(all_input_ids),
#             'attention_mask': torch.cat(all_attention_masks)
#         }
    
#     def __len__(self):
#         return len(self.urls)
    
#     def __getitem__(self, idx):
#         url = str(self.urls[idx])
#         features = self.features[idx]
#         label = self.labels[idx]
        
#         # Tokenize URL text
#         encoding = self.tokenizer(
#             url,
#             truncation=True,
#             padding='max_length',
#             max_length=self.max_length,
#             return_tensors='pt'
#         )
        
#         return {
#             'input_ids': encoding['input_ids'].flatten(),
#             'attention_mask': encoding['attention_mask'].flatten(),
#             'features': torch.FloatTensor(features),
#             'labels': torch.LongTensor([label])
#         }

# class DistilBERTURLClassifier(nn.Module):
#     def __init__(self, num_features, num_labels=4, hidden_size=768):
#         super(DistilBERTURLClassifier, self).__init__()
        
#         # DistilBERT for text features
#         self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
#         # Freeze DistilBERT layers to reduce computation (good for CPU)
#         for param in self.distilbert.parameters():
#             param.requires_grad = False
            
#         # Unfreeze last 2 transformer layers
#         for layer in self.distilbert.transformer.layer[-2:]:
#             for param in layer.parameters():
#                 param.requires_grad = True
        
#         # Simplified feature processing for CPU
#         self.feature_processor = nn.Sequential(
#             nn.Linear(num_features, 128),
#             nn.ReLU(),
#             nn.Dropout(0.4),
#             nn.Linear(128, 64),
#             nn.ReLU(),
#             nn.Dropout(0.3)
#         )
        
#         # Attention mechanism for feature fusion
#         self.attention = nn.MultiheadAttention(embed_dim=hidden_size + 64, num_heads=8, batch_first=True)
        
#         # Enhanced classifier
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_size + 64, 512),
#             nn.ReLU(),
#             nn.Dropout(0.4),
#             nn.Linear(512, 256),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(256, num_labels)
#         )
        
#     def forward(self, input_ids, attention_mask, features):
#         # Process URL text with DistilBERT
#         text_output = self.distilbert(
#             input_ids=input_ids,
#             attention_mask=attention_mask
#         )
#         text_embedding = text_output.last_hidden_state[:, 0, :]  # [CLS] token
        
#         # Process numerical features
#         feature_embedding = self.feature_processor(features)
        
#         # Combine text and feature embeddings
#         combined = torch.cat([text_embedding, feature_embedding], dim=1)
        
#         # Classification
#         logits = self.classifier(combined)
        
#         return logits
    
# class EnhancedDistilBERTURLClassifier(nn.Module):
#     def __init__(self, num_features, num_labels=4, hidden_size=768, dropout_rate=0.3):
#         super(EnhancedDistilBERTURLClassifier, self).__init__()
        
#         # DistilBERT for text features - unfreeze more layers
#         self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
#         # Strategic unfreezing - unfreeze last 4 layers instead of 2
#         for param in self.distilbert.parameters():
#             param.requires_grad = False
            
#         # Unfreeze last 4 transformer layers and the embedding layer
#         for layer in self.distilbert.transformer.layer[-4:]:
#             for param in layer.parameters():
#                 param.requires_grad = True
                
#         # Also unfreeze the embeddings for better URL-specific learning
#         for param in self.distilbert.embeddings.parameters():
#             param.requires_grad = True
        
#         # Enhanced feature processing with batch normalization
#         self.feature_processor = nn.Sequential(
#             nn.Linear(num_features, 256),
#             nn.BatchNorm1d(256),
#             nn.ReLU(),
#             nn.Dropout(dropout_rate),
#             nn.Linear(256, 128),
#             nn.BatchNorm1d(128),
#             nn.ReLU(),
#             nn.Dropout(dropout_rate),
#             nn.Linear(128, 64)
#         )
        
#         # Enhanced classifier with residual connections
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_size + 64, 512),
#             nn.BatchNorm1d(512),
#             nn.ReLU(),
#             nn.Dropout(dropout_rate),
#             nn.Linear(512, 256),
#             nn.BatchNorm1d(256),
#             nn.ReLU(),
#             nn.Dropout(dropout_rate),
#             nn.Linear(256, num_labels)
#         )
        
#         # Layer normalization for combined features
#         self.layer_norm = nn.LayerNorm(hidden_size + 64)
        
#     def forward(self, input_ids, attention_mask, features):
#         # Process URL text with DistilBERT
#         text_output = self.distilbert(
#             input_ids=input_ids,
#             attention_mask=attention_mask
#         )
#         text_embedding = text_output.last_hidden_state[:, 0, :]  # [CLS] token
        
#         # Process numerical features
#         feature_embedding = self.feature_processor(features)
        
#         # Combine text and feature embeddings with normalization
#         combined = torch.cat([text_embedding, feature_embedding], dim=1)
#         combined = self.layer_norm(combined)
        
#         # Classification
#         logits = self.classifier(combined)
        
#         return logits

# class FocalLoss(nn.Module):
#     def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
#         super().__init__()
#         self.alpha = alpha
#         self.gamma = gamma
#         self.reduction = reduction
#         self.ce_loss = nn.CrossEntropyLoss(reduction='none')

#     def forward(self, inputs, targets):
#         ce_loss = self.ce_loss(inputs, targets)
#         pt = torch.exp(-ce_loss)
        
#         if self.alpha is not None:
#             # Ensure alpha is the right shape and device
#             alpha = self.alpha
#             if isinstance(alpha, (list, np.ndarray)):
#                 alpha = torch.tensor(alpha, device=inputs.device, dtype=inputs.dtype)
#             elif isinstance(alpha, torch.Tensor):
#                 alpha = alpha.to(device=inputs.device, dtype=inputs.dtype)
            
#             # Index alpha with targets
#             alpha = alpha[targets]
#             focal_loss = alpha * (1 - pt) ** self.gamma * ce_loss
#         else:
#             focal_loss = (1 - pt) ** self.gamma * ce_loss
        
#         if self.reduction == 'mean':
#             return focal_loss.mean()
#         elif self.reduction == 'sum':
#             return focal_loss.sum()
#         return focal_loss

# class URLAnomalyDetector:
#     def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
#         self.device = device
#         print(f"Using device: {self.device}")
#         self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
#         self.model = None
#         self.num_features = None
#         self.training_history = {
#             'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []
#         }
    
#     def load_data(self, data_path):
#         """Load preprocessed URL data"""
#         df = pd.read_csv(data_path)
#         print(f"Loaded URL data: {df.shape}")
#         print(f"Label distribution:\n{df['label'].value_counts()}")
        
#         # Separate URLs, features, and labels
#         urls = df['url'].values
#         feature_columns = [col for col in df.columns if col not in ['url', 'label']]
#         features = df[feature_columns].values
#         labels = df['label'].values
        
#         self.num_features = features.shape[1]
        
#         return urls, features, labels, feature_columns
    
#     def create_model(self, num_labels=4):
#         """Initialize the model"""
#         self.model = DistilBERTURLClassifier(
#             num_features=self.num_features,
#             num_labels=num_labels
#         ).to(self.device)
    
#     def create_enhanced_model(self, num_labels=4, dropout_rate=0.3):
#         """Initialize the enhanced model"""
#         self.model = EnhancedDistilBERTURLClassifier(
#             num_features=self.num_features,
#             num_labels=num_labels,
#             dropout_rate=dropout_rate
#         ).to(self.device)
#         print("Enhanced model created with additional features and unfrozen layers")
    
#     def train(self, train_dataset, val_dataset, epochs=10, batch_size=16, learning_rate=2e-5):
#         """Train the model"""
#         train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
#         val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
#         # ADD CLASS WEIGHTING HERE:
#         # Calculate class weights to handle imbalance
#         all_labels = []  # Direct access to labels array
#         for i in range(len(train_dataset)):
#             all_labels.append(train_dataset.labels[i])
        
#         class_counts = np.bincount(train_dataset.labels)
#         class_weights = 1.0 / class_counts
#         class_weights = torch.FloatTensor(class_weights).to(self.device)
    
#         # Instead of CrossEntropyLoss, use:
#         criterion = nn.CrossEntropyLoss(weight=class_weights)  # Use weighted loss
#         optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
#         # ADD LEARNING RATE SCHEDULER HERE
#         scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#             optimizer, mode='min', factor=0.5, patience=2, verbose=True
#         )
        
#         best_val_loss = float('inf')
        
#         for epoch in range(epochs):
#             # Training
#             self.model.train()
#             train_loss = 0
#             for batch in train_loader:
#                 optimizer.zero_grad()
                
#                 input_ids = batch['input_ids'].to(self.device)
#                 attention_mask = batch['attention_mask'].to(self.device)
#                 features = batch['features'].to(self.device)
#                 labels = batch['labels'].to(self.device)
                
#                 outputs = self.model(input_ids, attention_mask, features)
#                 loss = criterion(outputs, labels.squeeze())
                
#                 loss.backward()
#                 # ADD GRADIENT CLIPPING
#                 torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#                 optimizer.step()
                
#                 train_loss += loss.item()
            
#             # Validation
#             self.model.eval()
#             val_loss = 0
#             val_preds = []
#             val_true = []
            
#             with torch.no_grad():
#                 for batch in val_loader:
#                     input_ids = batch['input_ids'].to(self.device)
#                     attention_mask = batch['attention_mask'].to(self.device)
#                     features = batch['features'].to(self.device)
#                     labels = batch['labels'].to(self.device)
                    
#                     outputs = self.model(input_ids, attention_mask, features)
#                     loss = criterion(outputs, labels.squeeze())
#                     val_loss += loss.item()
                    
#                     preds = torch.argmax(outputs, dim=1)
#                     val_preds.extend(preds.cpu().numpy())
#                     val_true.extend(labels.squeeze().cpu().numpy())
            
#             # Print epoch results
#             train_loss /= len(train_loader)
#             val_loss /= len(val_loader)
#             val_accuracy = np.mean(np.array(val_preds) == np.array(val_true))
            
#             # UPDATE LEARNING RATE SCHEDULER HERE
#             scheduler.step(val_loss)

#             print(f'Epoch {epoch+1}/{epochs}:')
#             print(f'  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}')
#             print(f'  Learning Rate: {scheduler.get_last_lr()[0]:.2e}')  # Add this line

            
#             # Save best model
#             if val_loss < best_val_loss:
#                 best_val_loss = val_loss
#                 self.save_model('results/checkpoints/distilbert_url_best.pth')
#                 print('  ↳ Saved best model!')
                
#     def load_model_with_feature_fix(self, path, num_labels=4):
#         """Load model weights with feature dimension fix"""
#         checkpoint = torch.load(path, map_location=self.device)
        
#         # Get the original number of features from checkpoint
#         original_num_features = checkpoint['num_features']
        
#         # Create model with current number of features
#         self.create_enhanced_model(num_labels)
        
#         # Load state dict
#         state_dict = checkpoint['model_state_dict']
        
#         # Fix feature processor weights if dimensions don't match
#         if original_num_features != self.num_features:
#             print(f"Adjusting feature processor from {original_num_features} to {self.num_features} features")
            
#             # Get the first linear layer weights from feature_processor
#             weight_key = 'feature_processor.0.weight'
#             bias_key = 'feature_processor.0.bias'
            
#             if weight_key in state_dict:
#                 original_weight = state_dict[weight_key]
#                 original_bias = state_dict[bias_key]
                
#                 # Create new weights with correct dimensions
#                 new_weight = torch.randn(original_weight.shape[0], self.num_features)
#                 new_bias = original_bias.clone()
                
#                 # Copy original values for matching features
#                 min_features = min(original_num_features, self.num_features)
#                 new_weight[:, :min_features] = original_weight[:, :min_features]
                
#                 # Update state dict
#                 state_dict[weight_key] = new_weight
#                 state_dict[bias_key] = new_bias
        
#         self.model.load_state_dict(state_dict, strict=False)
#         print(f"Model loaded with feature adjustment: {original_num_features} -> {self.num_features}")
    
#     def enhanced_train(self, train_dataset, val_dataset, epochs=15, batch_size=16, 
#                       learning_rate=2e-5, warmup_epochs=2, weight_decay=0.01, gamma=2.0):
#         """Enhanced training with more sophisticated techniques"""
        
#         train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
#         val_loader = DataLoader(val_dataset, batch_size=batch_size)

#         # Calculate class weights with smoothing
#         all_labels = []
#         for i in range(len(train_dataset)):
#             all_labels.append(train_dataset.labels[i])
        
#         class_counts = np.bincount(all_labels)
#         # Add smoothing to prevent extreme weights
#         class_weights = 1.0 / (class_counts + 1)  
#         class_weights = class_weights / class_weights.sum() * len(class_counts)
#         class_weights = torch.FloatTensor(class_weights).to(self.device)

#         # Use Focal Loss for hard examples
#         criterion = FocalLoss(alpha=class_weights, gamma=gamma)
        
#         # Optimizer with weight decay
#         optimizer = torch.optim.AdamW(
#             self.model.parameters(), 
#             lr=learning_rate,
#             weight_decay=weight_decay
#         )
        
#         # Warmup + cosine annealing scheduler
#         def lr_lambda(epoch):
#             if epoch < warmup_epochs:
#                 return float(epoch) / float(max(1, warmup_epochs))
#             return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / (epochs - warmup_epochs)))
        
#         scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
#         best_val_accuracy = 0
#         patience_counter = 0
#         patience = 4  # Early stopping patience
        
#         for epoch in range(epochs):
#             # Training phase
#             self.model.train()
#             train_loss = 0
#             correct = 0
#             total = 0
            
#             progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
#             for batch in progress_bar:
#                 optimizer.zero_grad()
                
#                 input_ids = batch['input_ids'].to(self.device)
#                 attention_mask = batch['attention_mask'].to(self.device)
#                 features = batch['features'].to(self.device)
#                 labels = batch['labels'].to(self.device).squeeze()
                
#                 outputs = self.model(input_ids, attention_mask, features)
#                 loss = criterion(outputs, labels)
                
#                 loss.backward()
#                 # Gradient clipping with dynamic threshold
#                 torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#                 optimizer.step()
                
#                 train_loss += loss.item()
#                 _, predicted = outputs.max(1)
#                 total += labels.size(0)
#                 correct += predicted.eq(labels).sum().item()
                
#                 progress_bar.set_postfix({
#                     'loss': f'{loss.item():.4f}',
#                     'acc': f'{100.*correct/total:.2f}%'
#                 })
            
#             # Update learning rate
#             scheduler.step()
            
#             # Validation phase
#             val_accuracy, val_loss, val_report, cm, _ = self.enhanced_evaluate(val_loader, criterion)
            
#             # Store training history
#             self.training_history['train_loss'].append(train_loss/len(train_loader))
#             self.training_history['val_loss'].append(val_loss)
#             self.training_history['train_acc'].append(100.*correct/total)
#             self.training_history['val_acc'].append(val_accuracy)
            
#             print(f'Epoch {epoch+1}:')
#             print(f'  Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {100.*correct/total:.2f}%')
#             print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
#             print(f'  Learning Rate: {scheduler.get_last_lr()[0]:.2e}')
            
#             # Save best model
#             if val_accuracy > best_val_accuracy:
#                 best_val_accuracy = val_accuracy
#                 self.save_model('results/checkpoints/distilbert_url_enhanced.pth')
#                 patience_counter = 0
#                 print('  ↳ New best model saved!')
#             else:
#                 patience_counter += 1
                
#             # Early stopping
#             if patience_counter >= patience:
#                 print(f'Early stopping triggered after {epoch+1} epochs')
#                 break
                
#         return best_val_accuracy
    
#     def enhanced_evaluate(self, data_loader, criterion=None):
#         """Comprehensive evaluation with detailed metrics"""
#         self.model.eval()
#         loss = 0
#         all_preds = []
#         all_probs = []
#         all_true = []
        
#         with torch.no_grad():
#             for batch in data_loader:
#                 input_ids = batch['input_ids'].to(self.device)
#                 attention_mask = batch['attention_mask'].to(self.device)
#                 features = batch['features'].to(self.device)
#                 labels = batch['labels'].to(self.device).squeeze()
                
#                 outputs = self.model(input_ids, attention_mask, features)
                
#                 if criterion:
#                     loss += criterion(outputs, labels).item()
                
#                 probs = torch.softmax(outputs, dim=1)
#                 preds = torch.argmax(outputs, dim=1)
                
#                 all_preds.extend(preds.cpu().numpy())
#                 all_probs.extend(probs.cpu().numpy())
#                 all_true.extend(labels.cpu().numpy())
        
#         # Calculate metrics
#         accuracy = accuracy_score(all_true, all_preds)
#         if criterion:
#             loss /= len(data_loader)
        
#         # Detailed classification report
#         report = classification_report(all_true, all_preds, target_names=['benign', 'phishing', 'malware', 'defacement'])
        
#         # Confusion matrix for analysis
#         cm = confusion_matrix(all_true, all_preds)
        
#         return accuracy, loss, report, cm, all_probs
    
#     def predict(self, test_dataset):
#         """Make predictions"""
#         test_loader = DataLoader(test_dataset, batch_size=16)
        
#         self.model.eval()
#         all_preds = []
#         all_probs = []
#         all_true = []
        
#         with torch.no_grad():
#             for batch in test_loader:
#                 input_ids = batch['input_ids'].to(self.device)
#                 attention_mask = batch['attention_mask'].to(self.device)
#                 features = batch['features'].to(self.device)
#                 labels = batch['labels'].to(self.device)
                
#                 outputs = self.model(input_ids, attention_mask, features)
#                 probs = torch.softmax(outputs, dim=1)
#                 preds = torch.argmax(outputs, dim=1)
                
#                 all_preds.extend(preds.cpu().numpy())
#                 all_probs.extend(probs.cpu().numpy())
#                 all_true.extend(labels.squeeze().cpu().numpy())
        
#         return np.array(all_preds), np.array(all_probs), np.array(all_true)
    
#     def save_model(self, path):
#         """Save model weights"""
#         Path(path).parent.mkdir(parents=True, exist_ok=True)
#         torch.save({
#             'model_state_dict': self.model.state_dict(),
#             'num_features': self.num_features
#         }, path)
    
#     def load_model(self, path, num_labels=4):
#         """Load model weights"""
#         checkpoint = torch.load(path, map_location=self.device)
#         self.num_features = checkpoint['num_features']
#         self.create_model(num_labels)
#         self.model.load_state_dict(checkpoint['model_state_dict'])
        
#     def enhanced_preprocessing(self, data_path):
#         """Enhanced data loading with additional preprocessing - USE THIS INSTEAD OF load_data"""
#         df = pd.read_csv(data_path)
        
#         # Add URL length as an additional feature
#         df['url_length'] = df['url'].apply(len)
        
#         # Character distribution features
#         df['digit_ratio'] = df['url'].apply(lambda x: sum(c.isdigit() for c in x) / len(x) if len(x) > 0 else 0)
#         df['special_char_ratio'] = df['url'].apply(lambda x: sum(not c.isalnum() for c in x) / len(x) if len(x) > 0 else 0)
        
#         # Advanced cybersecurity features
#         df['has_ip'] = df['url'].apply(lambda x: 1 if any(part.isdigit() and len(part) <= 3 for part in x.split('.')) else 0)
#         df['num_params'] = df['url'].apply(lambda x: x.count('?') + x.count('&'))
#         df['is_shortened'] = df['url'].apply(lambda x: 1 if any(service in x for service in ['bit.ly', 'goo.gl', 'tinyurl']) else 0)
#         df['has_port'] = df['url'].apply(lambda x: 1 if ':' in x.split('//')[-1].split('/')[0] else 0)
#         df['path_depth'] = df['url'].apply(lambda x: len(x.split('//')[-1].split('/')) - 1)
        
#         print(f"Enhanced dataset shape: {df.shape}")
#         print(f"Label distribution:\n{df['label'].value_counts()}")
        
#         # Separate URLs, features, and labels
#         urls = df['url'].values
#         feature_columns = [col for col in df.columns if col not in ['url', 'label']]
#         features = df[feature_columns].values
#         labels = df['label'].values
        
#         self.num_features = features.shape[1]
#         self.feature_columns = feature_columns  # Store for reference
        
#         return urls, features, labels, feature_columns

# # =============================================================================
# # MAIN TRAINING SCRIPT WITH 20,000 SAMPLES (5,000 PER CLASS)
# # =============================================================================

# def load_url_data():
#     """Load URL data from CSV"""
#     data_path = Path("data/urls_preprocessed/urls_features.csv")
    
#     if not data_path.exists():
#         raise FileNotFoundError(f"URL data not found at {data_path}")
    
#     url_df = pd.read_csv(data_path)
#     print(f"Loaded URL data: {url_df.shape}")
#     print(f"Label distribution:\n{url_df['label'].value_counts()}")
    
#     return url_df

# def create_balanced_dataset(url_df, samples_per_class=2500):
#     """Create balanced dataset with 2,500 per class = 10,000 total"""
#     print(f"Creating balanced dataset with {samples_per_class} samples per class...")
#     sampled_dfs = []
    
#     for label in [0, 1, 2, 3]:
#         class_df = url_df[url_df['label'] == label]
#         if len(class_df) > samples_per_class:
#             class_df = class_df.sample(samples_per_class, random_state=42, replace=False)
#         else:
#             # Use all available samples if class has less than target
#             class_df = class_df.sample(len(class_df), random_state=42)
#         sampled_dfs.append(class_df)
    
#     balanced_df = pd.concat(sampled_dfs)
#     print(f"Balanced dataset: {balanced_df.shape}")
#     print(f"New label distribution:\n{balanced_df['label'].value_counts().sort_index()}")
    
#     return balanced_df

# def main():
#     # Load your preprocessed data
#     print("Loading URL data...")
#     url_df = load_url_data()
    
#     # Create balanced dataset with 20,000 samples (5,000 per class)
#     url_df = create_balanced_dataset(url_df, samples_per_class=5000)
    
#     # Initialize detector
#     detector = URLAnomalyDetector()
    
#     # Use enhanced preprocessing
#     urls, features, labels, feature_columns = detector.enhanced_preprocessing_from_dataframe(url_df)
    
#     print(f"Number of features: {len(feature_columns)}")
#     print(f"Feature columns: {feature_columns}")
    
#     # Split data with stratification
#     X_train, X_test, y_train, y_test = train_test_split(
#         range(len(urls)), labels, test_size=0.15, random_state=42, stratify=labels
#     )
    
#     X_train, X_val, y_train, y_val = train_test_split(
#         X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
#     )
    
#     # Create datasets
#     print("Creating datasets...")
#     train_dataset = URLDataset(urls[X_train], features[X_train], y_train, detector.tokenizer)
#     val_dataset = URLDataset(urls[X_val], features[X_val], y_val, detector.tokenizer)
#     test_dataset = URLDataset(urls[X_test], features[X_test], y_test, detector.tokenizer)
    
#     print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
#     # Create enhanced model
#     detector.num_features = features.shape[1]
#     detector.create_enhanced_model(num_labels=4, dropout_rate=0.3)
    
#     print("Training Enhanced DistilBERT URL classifier with 20,000 samples...")
    
#     # Use enhanced training
#     best_accuracy = detector.enhanced_train(
#         train_dataset, 
#         val_dataset, 
#         epochs=20,  # More epochs for better accuracy
#         batch_size=16,
#         learning_rate=2e-5,
#         warmup_epochs=2,
#         weight_decay=0.01,
#         gamma=2.0
#     )
    
#     print(f"Best validation accuracy: {best_accuracy:.4f}")
    
#     # Final evaluation
#     print("\n" + "="*60)
#     print("FINAL EVALUATION ON TEST SET")
#     print("="*60)
    
#     test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=16)
#     test_accuracy, test_loss, test_report, test_cm, test_probs = detector.enhanced_evaluate(test_loader)
    
#     print(f"Test Accuracy: {test_accuracy:.4f}")
#     print(f"Test Loss: {test_loss:.4f}")
    
#     print("\nClassification Report:")
#     print(test_report)
    
#     # Plot training curves
#     plt.figure(figsize=(12, 5))
    
#     plt.subplot(1, 2, 1)
#     plt.plot(detector.training_history['train_loss'], label='Train Loss')
#     plt.plot(detector.training_history['val_loss'], label='Validation Loss')
#     plt.title('Training and Validation Loss')
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.legend()
#     plt.grid(True)
    
#     plt.subplot(1, 2, 2)
#     plt.plot(detector.training_history['train_acc'], label='Train Accuracy')
#     plt.plot(detector.training_history['val_acc'], label='Validation Accuracy')
#     plt.title('Training and Validation Accuracy')
#     plt.xlabel('Epoch')
#     plt.ylabel('Accuracy (%)')
#     plt.legend()
#     plt.grid(True)
    
#     plt.tight_layout()
#     plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
#     plt.close()
    
#     # Plot confusion matrix
#     plt.figure(figsize=(10, 8))
#     sns.heatmap(test_cm, annot=True, fmt='d', cmap='Blues', 
#                 xticklabels=['benign', 'phishing', 'malware', 'defacement'],
#                 yticklabels=['benign', 'phishing', 'malware', 'defacement'])
#     plt.title('Confusion Matrix')
#     plt.ylabel('True Label')
#     plt.xlabel('Predicted Label')
#     plt.tight_layout()
#     plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
#     plt.close()
    
#     # Save final model
#     detector.save_model('results/checkpoints/distilbert_url_20k_final.pth')
#     print("\nModel saved!")
    
#     print(f"\n🎯 Final Test Accuracy: {test_accuracy:.4%}")

# # Add helper method to URLAnomalyDetector
# def enhanced_preprocessing_from_dataframe(self, df):
#     """Enhanced preprocessing from dataframe instead of file path"""
#     # Add URL length as an additional feature
#     df['url_length'] = df['url'].apply(len)
    
#     # Character distribution features
#     df['digit_ratio'] = df['url'].apply(lambda x: sum(c.isdigit() for c in x) / len(x) if len(x) > 0 else 0)
#     df['special_char_ratio'] = df['url'].apply(lambda x: sum(not c.isalnum() for c in x) / len(x) if len(x) > 0 else 0)
    
#     # Advanced cybersecurity features
#     df['has_ip'] = df['url'].apply(lambda x: 1 if any(part.isdigit() and len(part) <= 3 for part in x.split('.')) else 0)
#     df['num_params'] = df['url'].apply(lambda x: x.count('?') + x.count('&'))
#     df['is_shortened'] = df['url'].apply(lambda x: 1 if any(service in x for service in ['bit.ly', 'goo.gl', 'tinyurl']) else 0)
#     df['has_port'] = df['url'].apply(lambda x: 1 if ':' in x.split('//')[-1].split('/')[0] else 0)
#     df['path_depth'] = df['url'].apply(lambda x: len(x.split('//')[-1].split('/')) - 1)
    
#     print(f"Enhanced dataset shape: {df.shape}")
#     print(f"Enhanced label distribution:\n{df['label'].value_counts()}")
    
#     # Separate URLs, features, and labels
#     urls = df['url'].values
#     feature_columns = [col for col in df.columns if col not in ['url', 'label']]
#     features = df[feature_columns].values
#     labels = df['label'].values
    
#     self.num_features = features.shape[1]
#     self.feature_columns = feature_columns
    
#     return urls, features, labels, feature_columns

# # Add the method to the class
# URLAnomalyDetector.enhanced_preprocessing_from_dataframe = enhanced_preprocessing_from_dataframe

# if __name__ == "__main__":
#     main()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
# import pandas as pd
# import numpy as np
# import sys
# import torch
# from pathlib import Path
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# # Add project root to path
# current_dir = Path(__file__).parent
# project_root = current_dir.parent.parent
# sys.path.append(str(project_root))

# from src.models.distilbert_url import URLAnomalyDetector, URLDataset, EnhancedDistilBERTURLClassifier, FocalLoss

# def load_url_data():
#     """Load URL data from CSV"""
#     data_path = Path("data/urls_preprocessed/urls_features.csv")
    
#     if not data_path.exists():
#         raise FileNotFoundError(f"URL data not found at {data_path}")
    
#     url_df = pd.read_csv(data_path)
#     print(f"Loaded URL data: {url_df.shape}")
#     print(f"Columns available: {list(url_df.columns)}")
#     print(f"Label distribution:\n{url_df['label'].value_counts()}")
    
#     return url_df

# def enhanced_preprocessing(url_df):
#     """Enhanced preprocessing with additional URL features"""
#     print("Adding enhanced URL features...")
    
#     # Add URL length as an additional feature
#     url_df['url_length'] = url_df['url'].apply(len)
    
#     # Character distribution features
#     url_df['digit_ratio'] = url_df['url'].apply(lambda x: sum(c.isdigit() for c in x) / len(x) if len(x) > 0 else 0)
#     url_df['special_char_ratio'] = url_df['url'].apply(lambda x: sum(not c.isalnum() for c in x) / len(x) if len(x) > 0 else 0)
    
#     print(f"Enhanced dataset shape: {url_df.shape}")
#     print(f"Enhanced label distribution:\n{url_df['label'].value_counts()}")
    
#     return url_df

# def main():
#     # Load your preprocessed data
#     print("Loading URL data...")
#     url_df = load_url_data()
    
#     # Apply enhanced preprocessing
#     url_df = enhanced_preprocessing(url_df)
    
#     # REPLACE RANDOM SAMPLING WITH BALANCED SAMPLING:
#     print("Creating balanced dataset...")
#     sampled_dfs = []
#     samples_per_class = 500  # Take 500 from each class
    
#     for label in [0, 1, 2, 3]:
#         class_df = url_df[url_df['label'] == label]
#         if len(class_df) > samples_per_class:
#             class_df = class_df.sample(samples_per_class, random_state=42)
#         else:
#             # Use all available samples if class has less than 500
#             class_df = class_df.sample(len(class_df), random_state=42)
#         sampled_dfs.append(class_df)
    
#     url_df = pd.concat(sampled_dfs)
#     print(f"Balanced dataset: {url_df.shape}")
#     print(f"New label distribution:\n{url_df['label'].value_counts().sort_index()}")
    
#     # Initialize detector
#     detector = URLAnomalyDetector()
    
#     # Extract data
#     urls = url_df['url'].values
#     feature_columns = [col for col in url_df.columns if col not in ['url', 'label']]
#     features = url_df[feature_columns].values
#     labels = url_df['label'].values
    
#     print(f"Number of features: {len(feature_columns)}")
#     print(f"Feature columns: {feature_columns}")
    
#     # Split data with stratification to maintain balance
#     X_train, X_test, y_train, y_test = train_test_split(
#         range(len(urls)), labels, test_size=0.2, random_state=42, stratify=labels
#     )
    
#     X_train, X_val, y_train, y_val = train_test_split(
#         X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
#     )
    
#     # Create datasets
#     print("Creating datasets...")
#     train_dataset = URLDataset(
#         urls[X_train], features[X_train], y_train, detector.tokenizer
#     )
#     val_dataset = URLDataset(
#         urls[X_val], features[X_val], y_val, detector.tokenizer
#     )
#     test_dataset = URLDataset(
#         urls[X_test], features[X_test], y_test, detector.tokenizer
#     )
    
#     print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
#     # Create enhanced model
#     detector.num_features = features.shape[1]
#     detector.create_enhanced_model(num_labels=4, dropout_rate=0.3)
    
#     # Optionally load existing weights to continue training
#     # checkpoint_path = 'results/checkpoints/distilbert_url_best.pth'
#     # if Path(checkpoint_path).exists():
#     #     print(f"Loading existing weights from {checkpoint_path}")
#     #     detector.load_model(checkpoint_path, num_labels=4)
    
#     print("Training Enhanced DistilBERT URL classifier...")
    
#     # Use enhanced training with optimized parameters
#     best_accuracy = detector.enhanced_train(
#         train_dataset, 
#         val_dataset, 
#         epochs=15, 
#         batch_size=8,  # Smaller batch size for CPU
#         learning_rate=1e-5,
#         warmup_epochs=2
#     )
    
#     print(f"Best validation accuracy: {best_accuracy:.4f}")
    
#     # Final evaluation on test set
#     print("\n" + "="*60)
#     print("FINAL EVALUATION ON TEST SET")
#     print("="*60)
    
#     test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=8)
#     test_accuracy, test_loss, test_report, test_cm, test_probs = detector.enhanced_evaluate(test_loader)
    
#     print(f"Test Accuracy: {test_accuracy:.4f}")
#     print(f"Test Loss: {test_loss:.4f}")
    
#     print("\nDetailed Classification Report:")
#     print(test_report)
    
#     print("\nConfusion Matrix:")
#     print(test_cm)
    
#     # Calculate and display per-class accuracy
#     print("\nPer-class Accuracy:")
#     cm = test_cm
#     for i, class_name in enumerate(['benign', 'phishing', 'malware', 'defacement']):
#         accuracy = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
#         print(f"  {class_name}: {accuracy:.4f}")
    
#     # Save final model
#     detector.save_model('results/checkpoints/distilbert_url_enhanced_final.pth')
#     print("\nEnhanced model saved to 'results/checkpoints/distilbert_url_enhanced_final.pth'")
    
#     # Also save predictions for error analysis
#     predictions_df = pd.DataFrame({
#         'url': urls[X_test],
#         'true_label': y_test,
#         'predicted_label': [pred for pred in test_loader.dataset.labels],  # Adjust based on your dataset structure
#         'confidence': [max(probs) for probs in test_probs]
#     })
    
#     predictions_path = 'results/predictions/url_predictions.csv'
#     Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
#     predictions_df.to_csv(predictions_path, index=False)
#     print(f"Predictions saved to {predictions_path}")

# if __name__ == "__main__":
#     main()
    
    
    
    
    

# import pandas as pd
# import numpy as np
# import sys
# import torch
# from pathlib import Path
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# # Add project root to path
# current_dir = Path(__file__).parent
# project_root = current_dir.parent.parent
# sys.path.append(str(project_root))

# from src.models.distilbert_url import URLAnomalyDetector, URLDataset, EnhancedDistilBERTURLClassifier, FocalLoss

# def load_url_data():
#     """Load URL data from CSV"""
#     data_path = Path("data/urls_preprocessed/urls_features.csv")
    
#     if not data_path.exists():
#         raise FileNotFoundError(f"URL data not found at {data_path}")
    
#     url_df = pd.read_csv(data_path)
#     print(f"Loaded URL data: {url_df.shape}")
#     print(f"Columns available: {list(url_df.columns)}")
#     print(f"Label distribution:\n{url_df['label'].value_counts()}")
    
#     return url_df

# def enhanced_preprocessing(url_df):
#     """Enhanced preprocessing with additional URL features"""
#     print("Adding enhanced URL features...")
    
#     # Add URL length as an additional feature
#     url_df['url_length'] = url_df['url'].apply(len)
    
#     # Character distribution features
#     url_df['digit_ratio'] = url_df['url'].apply(lambda x: sum(c.isdigit() for c in x) / len(x) if len(x) > 0 else 0)
#     url_df['special_char_ratio'] = url_df['url'].apply(lambda x: sum(not c.isalnum() for c in x) / len(x) if len(x) > 0 else 0)
    
#     print(f"Enhanced dataset shape: {url_df.shape}")
#     print(f"Enhanced label distribution:\n{url_df['label'].value_counts()}")
    
#     return url_df

# def main():
#     # Load your preprocessed data
#     print("Loading URL data...")
#     url_df = load_url_data()
    
#     # Apply enhanced preprocessing
#     url_df = enhanced_preprocessing(url_df)
    
#     # REPLACE RANDOM SAMPLING WITH BALANCED SAMPLING:
#     print("Creating balanced dataset...")
#     sampled_dfs = []
#     samples_per_class = 500  # Take 500 from each class
    
#     for label in [0, 1, 2, 3]:
#         class_df = url_df[url_df['label'] == label]
#         if len(class_df) > samples_per_class:
#             class_df = class_df.sample(samples_per_class, random_state=42)
#         else:
#             # Use all available samples if class has less than 500
#             class_df = class_df.sample(len(class_df), random_state=42)
#         sampled_dfs.append(class_df)
    
#     url_df = pd.concat(sampled_dfs)
#     print(f"Balanced dataset: {url_df.shape}")
#     print(f"New label distribution:\n{url_df['label'].value_counts().sort_index()}")
    
#     # Initialize detector
#     detector = URLAnomalyDetector()
    
#     # Extract data
#     urls = url_df['url'].values
#     feature_columns = [col for col in url_df.columns if col not in ['url', 'label']]
#     features = url_df[feature_columns].values
#     labels = url_df['label'].values
    
#     print(f"Number of features: {len(feature_columns)}")
#     print(f"Feature columns: {feature_columns}")
    
#     # Split data with stratification to maintain balance
#     X_train, X_test, y_train, y_test = train_test_split(
#         range(len(urls)), labels, test_size=0.2, random_state=42, stratify=labels
#     )
    
#     X_train, X_val, y_train, y_val = train_test_split(
#         X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
#     )
    
#     # Create datasets
#     print("Creating datasets...")
#     train_dataset = URLDataset(
#         urls[X_train], features[X_train], y_train, detector.tokenizer
#     )
#     val_dataset = URLDataset(
#         urls[X_val], features[X_val], y_val, detector.tokenizer
#     )
#     test_dataset = URLDataset(
#         urls[X_test], features[X_test], y_test, detector.tokenizer
#     )
    
#     print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
#     # Create enhanced model
#     detector.num_features = features.shape[1]
#     detector.create_enhanced_model(num_labels=4, dropout_rate=0.3)
    
#     # OPTION 2: LOAD EXISTING WEIGHTS TO CONTINUE TRAINING
#     checkpoint_path = 'results/checkpoints/distilbert_url_best.pth'
#     if Path(checkpoint_path).exists():
#         print(f"Loading existing weights from {checkpoint_path}")
#         # detector.load_model(checkpoint_path, num_labels=4)
#         detector.load_model_with_feature_fix(checkpoint_path, num_labels=4)
#     else:
#         print(f"Warning: Checkpoint not found at {checkpoint_path}, training from scratch")
    
#     print("Training Enhanced DistilBERT URL classifier...")
    
#     # Use enhanced training with optimized parameters
#     best_accuracy = detector.enhanced_train(
#         train_dataset, 
#         val_dataset, 
#         epochs=15, 
#         batch_size=8,  # Smaller batch size for CPU
#         learning_rate=1e-5,
#         warmup_epochs=2
#     )
    
#     print(f"Best validation accuracy: {best_accuracy:.4f}")
    
#     # Final evaluation on test set
#     print("\n" + "="*60)
#     print("FINAL EVALUATION ON TEST SET")
#     print("="*60)
    
#     test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=8)
#     test_accuracy, test_loss, test_report, test_cm, test_probs = detector.enhanced_evaluate(test_loader)
    
#     print(f"Test Accuracy: {test_accuracy:.4f}")
#     print(f"Test Loss: {test_loss:.4f}")
    
#     print("\nDetailed Classification Report:")
#     print(test_report)
    
#     print("\nConfusion Matrix:")
#     print(test_cm)
    
#     # Calculate and display per-class accuracy
#     print("\nPer-class Accuracy:")
#     cm = test_cm
#     for i, class_name in enumerate(['benign', 'phishing', 'malware', 'defacement']):
#         accuracy = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
#         print(f"  {class_name}: {accuracy:.4f}")
    
#     # Save final model
#     detector.save_model('results/checkpoints/distilbert_url_enhanced_final.pth')
#     print("\nEnhanced model saved to 'results/checkpoints/distilbert_url_enhanced_final.pth'")
    
#     # Also save predictions for error analysis
#     predictions_df = pd.DataFrame({
#         'url': urls[X_test],
#         'true_label': y_test,
#         'predicted_label': [pred for pred in test_loader.dataset.labels],  # Adjust based on your dataset structure
#         'confidence': [max(probs) for probs in test_probs]
#     })
    
#     predictions_path = 'results/predictions/url_predictions.csv'
#     Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
#     predictions_df.to_csv(predictions_path, index=False)
#     print(f"Predictions saved to {predictions_path}")

# if __name__ == "__main__":
#     main()