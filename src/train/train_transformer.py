import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import optuna
import joblib
import os
import time
from collections import Counter

# ==================== 1. CONFIGURATION ====================
class Config:
    # Paths
    DATA_PATH = r"C:\Users\fanne\Desktop\Multimodal Threat Detection\data\urls_preprocessed\urls_features_ultimate.csv"
    SAVE_DIR = r"C:\Users\fanne\Desktop\Multimodal Threat Detection\models\url_model_balanced"
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # Data
    SAMPLE_SIZE = 40000  # Balanced sample size
    TEST_SIZE = 0.20
    VAL_SIZE = 0.15
    
    # Training
    SEED = 42
    BATCH_SIZE = 256
    NUM_EPOCHS = 100
    EARLY_STOPPING_PATIENCE = 12
    
    # Optuna
    N_TRIALS = 15

# Set seed for reproducibility
torch.manual_seed(Config.SEED)
np.random.seed(Config.SEED)

# ==================== 2. DATA LOADING & BALANCED SUBSET ====================
print("Loading data and creating balanced subset...")
df = pd.read_csv(Config.DATA_PATH)

# Create balanced sample with equal distribution of labels
def create_balanced_subset(df, sample_size, label_col='label', random_state=42):
    labels = df[label_col].unique()
    samples_per_class = sample_size // len(labels)
    
    balanced_dfs = []
    for label in labels:
        label_df = df[df[label_col] == label]
        if len(label_df) > samples_per_class:
            label_df = label_df.sample(n=samples_per_class, random_state=random_state)
        balanced_dfs.append(label_df)
    
    return pd.concat(balanced_dfs, ignore_index=True).sample(frac=1, random_state=random_state)

balanced_df = create_balanced_subset(df, Config.SAMPLE_SIZE, random_state=Config.SEED)
print(f"Balanced dataset shape: {balanced_df.shape}")
print("Label distribution in balanced subset:")
print(balanced_df['label'].value_counts())

# Separate features and target
X = balanced_df.drop(columns=['label', 'url']).values
y = balanced_df['label'].values

# Scale numerical features
feature_names = balanced_df.drop(columns=['label', 'url']).columns.tolist()
numerical_indices = [i for i, name in enumerate(feature_names) if name not in ['tld_encoded']]

scaler = StandardScaler()
X[:, numerical_indices] = scaler.fit_transform(X[:, numerical_indices])
joblib.dump(scaler, os.path.join(Config.SAVE_DIR, 'feature_scaler.joblib'))
print("✅ Numerical features scaled.")

# Convert to PyTorch tensors
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)

# ==================== 3. DATASET AND WEIGHTED SAMPLER ====================
class URLDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# Train/Val/Test split
X_temp, X_test, y_temp, y_test = train_test_split(
    X_tensor, y_tensor, test_size=Config.TEST_SIZE, random_state=Config.SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=Config.VAL_SIZE, random_state=Config.SEED, stratify=y_temp
)

# Create weighted sampler to handle any residual imbalance
def create_weighted_sampler(labels):
    class_counts = np.bincount(labels.numpy())
    class_weights = 1. / torch.tensor(class_counts, dtype=torch.float32)
    sample_weights = class_weights[labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    return sampler, class_weights

train_sampler, class_weights = create_weighted_sampler(y_train)

train_dataset = URLDataset(X_train, y_train)
val_dataset = URLDataset(X_val, y_val)
test_dataset = URLDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, sampler=train_sampler)
val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

num_features = X.shape[1]
num_classes = len(np.unique(y))
print(f"✅ Data split complete. Features: {num_features}, Classes: {num_classes}")
print(f"    Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

# ==================== 4. ENHANCED TRANSFORMER MODEL ====================
class EnhancedFeatureTransformer(nn.Module):
    def __init__(self, num_features, d_model, nhead, num_layers, num_classes, dropout=0.1):
        super(EnhancedFeatureTransformer, self).__init__()
        
        # Enhanced feature embedding with layer normalization
        self.feature_embedding = nn.Linear(num_features, d_model)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        
        # Transformer encoder with more capacity
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dropout=dropout, 
            batch_first=True,
            dim_feedforward=d_model * 4,
            activation='gelu'  # Better activation
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Enhanced classification head
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
    def forward(self, x):
        # Feature embedding
        x = self.feature_embedding(x)
        x = self.layer_norm1(x)
        x = self.dropout1(x)
        x = x.unsqueeze(1)  # Add sequence dimension
        
        # Transformer
        x = self.transformer_encoder(x)
        x = x.squeeze(1)
        
        # Classification
        x = self.layer_norm2(x)
        x = self.dropout2(x)
        x = self.classifier(x)
        return x

# ==================== 5. TRAINING AND VALIDATION FUNCTIONS ====================
def train_epoch(model, loader, optimizer, criterion, device, class_weights=None):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(features)
        
        if class_weights is not None:
            weights = class_weights.to(device)
            loss = criterion(outputs, labels)
        else:
            loss = criterion(outputs, labels)
            
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
        optimizer.step()
        
        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    return avg_loss, accuracy, f1

def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    return avg_loss, accuracy, f1, all_preds, all_labels

# ==================== 6. HYPERPARAMETER TUNING ====================
def objective(trial):
    # Larger parameter space for better performance
    d_model = trial.suggest_categorical('d_model', [64, 128, 256])
    nhead = trial.suggest_categorical('nhead', [4, 8, 16])
    num_layers = trial.suggest_int('num_layers', 2, 6)
    dropout = trial.suggest_float('dropout', 0.1, 0.4)
    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EnhancedFeatureTransformer(num_features, d_model, nhead, num_layers, num_classes, dropout).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    
    best_f1 = 0
    patience_counter = 0
    patience = 8
    
    for epoch in range(25):  # Shorter tuning epochs
        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, optimizer, criterion, device, class_weights)
        val_loss, val_acc, val_f1, _, _ = validate_epoch(model, val_loader, criterion, device)
        
        trial.report(val_f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
                
    return best_f1

print("Starting Hyperparameter Tuning with Optuna...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=Config.N_TRIALS)

print("✅ Tuning complete.")
trial = study.best_trial
print(f'Best Validation F1: {trial.value:.4f}')
print('Best params:')
for key, value in trial.params.items():
    print(f'    {key}: {value}')

best_params = trial.params

# ==================== 7. FINAL TRAINING ====================
print("\nStarting Final Training with Best Parameters...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = EnhancedFeatureTransformer(
    num_features, 
    best_params['d_model'], 
    best_params['nhead'], 
    best_params['num_layers'], 
    num_classes, 
    best_params['dropout']
).to(device)

optimizer = optim.AdamW(model.parameters(), lr=best_params['lr'], weight_decay=best_params['weight_decay'])
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)

best_val_f1 = 0
patience_counter = 0
history = {'train_loss': [], 'train_acc': [], 'train_f1': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

print("Training started...")
start_time = time.time()

for epoch in range(Config.NUM_EPOCHS):
    train_loss, train_acc, train_f1 = train_epoch(model, train_loader, optimizer, criterion, device, class_weights)
    val_loss, val_acc, val_f1, _, _ = validate_epoch(model, val_loader, criterion, device)
    
    scheduler.step(val_f1)
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['train_f1'].append(train_f1)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    history['val_f1'].append(val_f1)
    
    print(f'Epoch {epoch+1:03d} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}')
    
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        patience_counter = 0
        torch.save(model.state_dict(), os.path.join(Config.SAVE_DIR, 'best_url_model.pth'))
        print(f'   🎯 New best model saved with Val F1: {val_f1:.4f}')
    else:
        patience_counter += 1
        
    if patience_counter >= Config.EARLY_STOPPING_PATIENCE:
        print(f'Early stopping triggered after {epoch+1} epochs.')
        break

total_time = time.time() - start_time
print(f"Total training time: {total_time/60:.2f} minutes.")

# ==================== 8. FINAL EVALUATION ====================
print("\n=== FINAL EVALUATION ON TEST SET ===")
model.load_state_dict(torch.load(os.path.join(Config.SAVE_DIR, 'best_url_model.pth')))
test_loss, test_acc, test_f1, test_preds, test_labels = validate_epoch(model, test_loader, criterion, device)

print(f"\n📊 **FINAL TEST RESULTS**")
print(f"Test Loss:    {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test F1-Score: {test_f1:.4f}\n")

print("📝 **Detailed Classification Report:**")
print(classification_report(test_labels, test_preds))

print("Confusion Matrix:")
print(confusion_matrix(test_labels, test_preds))

print(f"\n✅ Best model and metrics saved in: {Config.SAVE_DIR}")

# Save training history
history_df = pd.DataFrame(history)
history_df.to_csv(os.path.join(Config.SAVE_DIR, 'training_history.csv'), index=False)
print("✅ Training history saved.")