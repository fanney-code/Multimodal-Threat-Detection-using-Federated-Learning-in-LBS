import numpy as np
import torch
import pandas as pd
from pathlib import Path

def save_all_predictions():
    """Save predictions from all three trained models"""
    print("💾 Saving predictions from all models...")
    
    # Create directory
    Path("results/predictions").mkdir(parents=True, exist_ok=True)
    
    # 1. Save IoT predictions (from your 98% model)
    try:
        iot_data = np.load('data/iot/processed/iot_sequences.npz')
        iot_sequences, iot_labels = iot_data['sequences'], iot_data['labels']
        
        # Load IoT model and predict
        from models.fedformer_iot import IoTAnomalyDetector
        iot_detector = IoTAnomalyDetector(input_dim=39, seq_len=10)
        iot_detector.load_model('results/checkpoints/fedformer_iot.pth')
        iot_predictions = iot_detector.predict(iot_sequences)
        
        np.save('results/predictions/iot_predictions.npy', iot_predictions)
        np.save('results/predictions/iot_labels.npy', iot_labels)
        print("✅ IoT predictions saved")
        
    except Exception as e:
        print(f"❌ IoT error: {e}")
        return False

    # 2. Save GPS predictions (from your 96% model)  
    try:
        gps_df = pd.read_csv('data/gps_preprocessed/gps_balanced.csv')
        
        # Load GPS model and predict
        from models.timesnet import GPSAnomalyDetector
        gps_detector = GPSAnomalyDetector()
        sequences, gps_labels = gps_detector.create_sequences(gps_df)
        gps_predictions = gps_detector.predict(sequences)
        
        np.save('results/predictions/gps_predictions.npy', gps_predictions)
        np.save('results/predictions/gps_labels.npy', gps_labels)
        print("✅ GPS predictions saved")
        
    except Exception as e:
        print(f"❌ GPS error: {e}")
        return False

    # 3. Save URL predictions (from your 94% model)
    try:
        url_df = pd.read_csv('data/urls/processed/urls_processed.csv')
        urls, url_labels = url_df['url'].values, url_df['label'].values
        
        # Load URL model and predict - USE YOUR 94% MODEL
        from models.distilbert_url import URLClassifier
        url_detector = URLClassifier()
        
        # Try to load the enhanced model, fallback to basic if needed
        try:
            url_detector.load_model('results/checkpoints/distilbert_url_enhanced_final.pth')
        except:
            # Fallback to basic model
            url_detector.load_model('results/checkpoints/distilbert_url.pth')
        
        url_predictions = url_detector.predict(urls)
        
        np.save('results/predictions/url_predictions.npy', url_predictions)
        np.save('results/predictions/url_labels.npy', url_labels)
        print("✅ URL predictions saved")
        
    except Exception as e:
        print(f"❌ URL error: {e}")
        return False

    print("🎉 All predictions saved successfully!")
    return True

if __name__ == "__main__":
    save_all_predictions()