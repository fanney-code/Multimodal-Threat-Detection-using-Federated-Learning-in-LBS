import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class GPSSampler:
    def __init__(self, input_path, output_path):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
    
    def load_and_sample(self, sample_fraction=0.02, random_state=42):
        """Load original data and take a small sample"""
        print("📊 Loading original GPS data...")
        df = pd.read_csv(self.input_path)
        print(f"   Original size: {df.shape} rows")
        
        # Take a small sample
        sampled_df = df.sample(frac=sample_fraction, random_state=random_state)
        print(f"   Sampled size: {sampled_df.shape} rows")
        
        return sampled_df
    
    def detect_anomalies(self, df):
        """Enhanced anomaly detection with multiple criteria"""
        print("🔍 Detecting anomalies with enhanced rules...")
        
        anomalies_list = []
        
        # Process each trajectory separately
        for (user_id, traj_id), group in tqdm(df.groupby(['user_id', 'trajectory_id']), 
                                             desc="Processing trajectories"):
            if len(group) < 5:  # Skip very short trajectories
                anomalies_list.extend([0] * len(group))
                continue
            
            group = group.sort_values(['date', 'time']).reset_index(drop=True)
            
            # Calculate features for anomaly detection
            speeds = group['speed'].values
            latitudes = group['latitude'].values
            longitudes = group['longitude'].values
            distances = group['distance'].values
            
            trajectory_anomalies = np.zeros(len(group), dtype=int)
            
            # Rule 1: High speed (> 35 m/s = 126 km/h)
            high_speed = speeds > 35
            
            # Rule 2: Rapid speed changes
            speed_diff = np.abs(np.diff(speeds, prepend=speeds[0]))
            rapid_changes = speed_diff > 10
            
            # Rule 3: Unusual movement patterns
            lat_std = np.std(latitudes) if len(latitudes) > 1 else 0
            lon_std = np.std(longitudes) if len(longitudes) > 1 else 0
            unusual_movement = (lat_std > 0.1) | (lon_std > 0.1)
            
            # Rule 4: Impossible distances (teleportation)
            if len(distances) > 1:
                avg_distance = np.mean(distances[1:])  # Skip first zero
                teleportation = distances > avg_distance * 5
                teleportation[0] = False  # First distance is always 0
            else:
                teleportation = np.zeros(len(group), dtype=bool)
            
            # Combine all rules
            anomaly_mask = high_speed | rapid_changes 
            if unusual_movement:
                anomaly_mask = anomaly_mask | True  # Mark entire trajectory as suspicious
            
            anomaly_mask = anomaly_mask | teleportation
            
            trajectory_anomalies[anomaly_mask] = 1
            anomalies_list.extend(trajectory_anomalies)
        
        return np.array(anomalies_list)
    
    def create_balanced_dataset(self, df, anomalies, target_anomaly_ratio=0.15):
        """Create a balanced dataset with specified anomaly ratio"""
        print("⚖️ Creating balanced dataset...")
        
        df = df.copy()
        df['is_anomaly'] = anomalies
        
        # Separate normal and anomalous data
        normal_data = df[df['is_anomaly'] == 0]
        anomaly_data = df[df['is_anomaly'] == 1]
        
        print(f"   Normal points: {len(normal_data)}")
        print(f"   Anomalous points: {len(anomaly_data)}")
        print(f"   Current anomaly ratio: {len(anomaly_data)/len(df):.3f}")
        
        # Calculate how many normal points to keep
        target_normal_size = int(len(anomaly_data) * (1 - target_anomaly_ratio) / target_anomaly_ratio)
        target_normal_size = min(target_normal_size, len(normal_data))
        
        # Sample normal data
        balanced_normal = normal_data.sample(n=target_normal_size, random_state=42)
        
        # Combine with all anomalies
        balanced_df = pd.concat([balanced_normal, anomaly_data])
        balanced_df = balanced_df.sample(frac=1, random_state=42)  # Shuffle
        
        print(f"   Balanced dataset: {balanced_df.shape}")
        print(f"   Final anomaly ratio: {balanced_df['is_anomaly'].mean():.3f}")
        
        return balanced_df
    
    def run(self, sample_fraction=0.02, target_anomaly_ratio=0.15):
        """Main pipeline"""
        print("🚀 Starting GPS data sampling pipeline...")
        print("=" * 50)
        
        # Step 1: Load and sample
        sampled_df = self.load_and_sample(sample_fraction)
        
        # Step 2: Detect anomalies
        anomalies = self.detect_anomalies(sampled_df)
        
        # Step 3: Create balanced dataset
        balanced_df = self.create_balanced_dataset(sampled_df, anomalies, target_anomaly_ratio)
        
        # Step 4: Save
        balanced_df.to_csv(self.output_path, index=False)
        print(f"💾 Saved balanced dataset to: {self.output_path}")
        
        # Print summary
        print("\n📈 Final Summary:")
        print("=" * 50)
        print(f"Total points: {len(balanced_df)}")
        print(f"Anomaly ratio: {balanced_df['is_anomaly'].mean():.3f}")
        print(f"Number of users: {balanced_df['user_id'].nunique()}")
        print(f"Number of trajectories: {balanced_df['trajectory_id'].nunique()}")
        
        return balanced_df

def main():
    # Configuration
    input_path = "data/gps_preprocessed/gps_preprocessed.csv"
    output_path = "data/gps_preprocessed/gps_balanced.csv"
    
    # Run sampler
    sampler = GPSSampler(input_path, output_path)
    balanced_data = sampler.run(
        sample_fraction=0.02,  # Use 2% of original data
        target_anomaly_ratio=0.15  # 15% anomalies
    )

if __name__ == "__main__":
    main()