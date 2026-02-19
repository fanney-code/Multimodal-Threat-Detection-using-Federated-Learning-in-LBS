import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import torch

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.cross_attention_fusion import MultimodalFusionTrainer

def evaluate_fusion():
    print("📊 Evaluating Cross-Attention Fusion Model")
    print("=" * 50)
    
    trainer = MultimodalFusionTrainer()
    
    # Load individual models
    if not trainer.load_individual_models():
        return
    
    # Load fusion model
    trainer.load_fusion_model('results/checkpoints/cross_attention_fusion.pth')
    
    # Create test dataset (replace with your actual test data)
    test_dataset = trainer.create_aligned_dataset(num_samples=1000)
    
    # Evaluate
    trainer.fusion_model.eval()
    
    with torch.no_grad():
        gps_features = test_dataset['gps_features'].to(trainer.device)
        iot_features = test_dataset['iot_features'].to(trainer.device)
        url_features = test_dataset['url_features'].to(trainer.device)
        labels = test_dataset['labels'].to(trainer.device)
        
        predictions = trainer.fusion_model(gps_features, iot_features, url_features)
        
        # Calculate metrics
        binary_preds = (predictions > 0.5).float()
        accuracy = accuracy_score(labels.cpu(), binary_preds.cpu())
        auc = roc_auc_score(labels.cpu(), predictions.cpu())
        
        print(f"🎯 Fusion Model Performance:")
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   ROC-AUC:  {auc:.4f}")
        
        # Compare with individual models
        gps_acc = accuracy_score(labels.cpu(), (gps_features.mean(dim=1) > 0.5).float().cpu())
        iot_acc = accuracy_score(labels.cpu(), (iot_features.mean(dim=1) > 0.5).float().cpu())
        url_acc = accuracy_score(labels.cpu(), (url_features.mean(dim=1) > 0.5).float().cpu())
        
        print(f"\n📈 Individual Model Comparison:")
        print(f"   GPS Only:  {gps_acc:.4f}")
        print(f"   IoT Only:  {iot_acc:.4f}")
        print(f"   URL Only:  {url_acc:.4f}")
        print(f"   Fusion:    {accuracy:.4f}")

if __name__ == "__main__":
    evaluate_fusion()