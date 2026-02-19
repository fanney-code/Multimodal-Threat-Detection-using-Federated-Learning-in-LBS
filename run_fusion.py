from src.utils.save_predictions import save_all_predictions
from src.models.simple_fusion import train_simple_fusion

print("🎯 Starting Multimodal Fusion")
print("=" * 50)

# Step 1: Save predictions from all models
print("1. Saving predictions from individual models...")
success = save_all_predictions()

if success:
    # Step 2: Train fusion model
    print("\n2. Training fusion model...")
    fusion_accuracy = train_simple_fusion()
    
    print(f"\n🎉 Fusion completed! Final accuracy: {fusion_accuracy:.3%}")
else:
    print("❌ Failed to save predictions. Check individual models.")