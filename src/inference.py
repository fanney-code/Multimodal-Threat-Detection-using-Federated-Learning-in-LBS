import torch
import numpy as np
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.append(str(project_root))

from models.fusion_transformer import MultimodalDetector

def detect_threat(gps_sequence, iot_sequence, url):
    """Detect threats using multimodal fusion"""
    # Initialize detector
    detector = MultimodalDetector()
    detector.load_all_models()
    detector.load_fusion_model('results/checkpoints/multimodal_fusion.pth')
    
    # Make prediction
    threat_score = detector.predict(
        np.array([gps_sequence]),
        np.array([iot_sequence]), 
        [url]
    )[0]
    
    return {
        'threat_score': float(threat_score),
        'is_threat': threat_score > 0.5,
        'confidence': abs(threat_score - 0.5) * 2  # 0-1 confidence
    }

# Example usage
if __name__ == "__main__":
    # Example data (replace with real data)
    example_gps = np.random.randn(20, 5)  # GPS sequence
    example_iot = np.random.randn(10, 39)  # IoT sequence  
    example_url = "https://suspicious-site.com/login"
    
    result = detect_threat(example_gps, example_iot, example_url)
    print(f"🔍 Threat Detection Result: {result}")