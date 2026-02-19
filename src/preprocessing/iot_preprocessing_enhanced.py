import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class IoTPreprocessorEnhanced:
    def __init__(self, data_dir, output_dir):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
    
    def load_and_combine_files(self):
        """Load all CSV files and combine them with proper labels"""
        csv_files = list(self.data_dir.glob('*.pcap.csv'))
        print(f"Found {len(csv_files)} CSV files")
        
        all_data = []
        
        for csv_file in tqdm(csv_files, desc="Loading files"):
            try:
                # Load the CSV file
                df = pd.read_csv(csv_file)
                
                # Extract attack type from filename
                filename = csv_file.stem.lower().replace('.pcap', '')
                attack_type = self._extract_attack_type(filename)
                
                # Add labels
                df['attack_type'] = attack_type
                df['is_anomaly'] = 1 if attack_type != 'benign' else 0
                df['source_file'] = csv_file.name
                
                all_data.append(df)
                
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
                continue
        
        if not all_data:
            return pd.DataFrame()
        
        return pd.concat(all_data, ignore_index=True)
    
    def _extract_attack_type(self, filename):
        """Extract attack type from filename"""
        if 'benign' in filename:
            return 'benign'
        elif 'backdoor' in filename:
            return 'backdoor'
        elif 'browserhijacking' in filename:
            return 'browser_hijack'
        elif 'commandinjection' in filename:
            return 'command_injection'
        elif 'ddos' in filename:
            return 'ddos'
        elif 'dns_spoofing' in filename:
            return 'dns_spoofing'
        elif 'mirai' in filename:
            return 'mirai'
        elif 'mitm' in filename:
            return 'mitm'
        elif 'recon' in filename or 'portscan' in filename:
            return 'port_scan'
        elif 'sqlinjection' in filename:
            return 'sql_injection'
        else:
            return 'unknown'
    
    def clean_data(self, df):
        """Clean the data by handling infinite and large values"""
        print("Cleaning data...")
        
        # Separate features and labels
        feature_columns = [col for col in df.columns if col not in 
                          ['attack_type', 'is_anomaly', 'source_file']]
        
        X = df[feature_columns].copy()
        
        # Replace infinite values with NaN
        X = X.replace([np.inf, -np.inf], np.nan)
        
        # Check for extremely large values and cap them
        for col in X.columns:
            if X[col].dtype in [np.float64, np.int64]:
                # Calculate robust statistics (ignore outliers)
                q99 = X[col].quantile(0.99)
                q01 = X[col].quantile(0.01)
                
                # Cap extreme values
                X[col] = np.where(X[col] > q99, q99, X[col])
                X[col] = np.where(X[col] < q01, q01, X[col])
        
        # Fill remaining NaN values with median
        for col in X.columns:
            if X[col].isna().any():
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val)
        
        # Update the dataframe
        df[feature_columns] = X
        
        return df
    
    def preprocess_features(self, df):
        """Preprocess the features for machine learning"""
        print("Preprocessing features...")
        
        # Clean data first
        df_clean = self.clean_data(df)
        
        # Separate features and labels
        feature_columns = [col for col in df_clean.columns if col not in 
                          ['attack_type', 'is_anomaly', 'source_file']]
        
        X = df_clean[feature_columns].copy()
        y = df_clean['is_anomaly'].copy()
        attack_types = df_clean['attack_type'].copy()
        
        # Normalize features
        X_normalized = self.scaler.fit_transform(X)
        X_normalized = pd.DataFrame(X_normalized, columns=feature_columns)
        
        # Encode attack types if needed
        attack_types_encoded = self.label_encoder.fit_transform(attack_types)
        
        # Combine back
        processed_df = X_normalized.copy()
        processed_df['is_anomaly'] = y.values
        processed_df['attack_type'] = attack_types_encoded
        processed_df['attack_type_name'] = attack_types.values
        processed_df['source_file'] = df_clean['source_file'].values
        
        return processed_df
    
    def create_sequences(self, df, sequence_length=10, max_sequences_per_file=1000):
        """Create sequences for time series models (FEDformer)"""
        print("Creating sequences for time series analysis...")
        
        # Since we don't have timestamps, we'll create sequences based on file groups
        sequences = []
        labels = []
        attack_types = []
        
        feature_columns = [col for col in df.columns if col not in 
                         ['is_anomaly', 'attack_type', 'attack_type_name', 'source_file']]
        
        for file_name, group in tqdm(df.groupby('source_file'), desc="Creating sequences"):
            group_data = group.drop(['source_file', 'attack_type_name'], axis=1, errors='ignore')
            
            # Limit the number of sequences per file to avoid memory issues
            max_possible = max(0, len(group_data) - sequence_length)
            num_sequences = min(max_sequences_per_file, max_possible)
            
            if num_sequences == 0:
                continue
                
            # Create sequences
            for i in range(0, num_sequences):
                sequence = group_data.iloc[i:i+sequence_length]
                
                # Separate features and label
                seq_features = sequence[feature_columns]
                seq_label = sequence['is_anomaly'].iloc[-1]  # Use last element's label
                seq_attack_type = sequence['attack_type'].iloc[-1]
                
                sequences.append(seq_features.values)
                labels.append(seq_label)
                attack_types.append(seq_attack_type)
        
        return np.array(sequences), np.array(labels), np.array(attack_types)
    
    def process(self, sample_fraction=1.0):
        """Main processing pipeline"""
        # Step 1: Load and combine all data
        print("Step 1: Loading and combining files...")
        combined_data = self.load_and_combine_files()
        
        if combined_data.empty:
            print("No data loaded!")
            return None
        
        print(f"Combined data shape: {combined_data.shape}")
        print(f"Attack type distribution:\n{combined_data['attack_type'].value_counts()}")
        
        # Sample the data if needed (for faster testing)
        if sample_fraction < 1.0:
            combined_data = combined_data.sample(frac=sample_fraction, random_state=42)
            print(f"Sampled data shape: {combined_data.shape}")
        
        # Step 2: Preprocess features
        print("\nStep 2: Preprocessing features...")
        processed_data = self.preprocess_features(combined_data)
        
        # Step 3: Create sequences for FEDformer
        print("\nStep 3: Creating sequences...")
        sequences, labels, attack_types = self.create_sequences(processed_data)
        
        print(f"Created {len(sequences)} sequences")
        print(f"Sequence shape: {sequences.shape}")
        print(f"Labels distribution: {pd.Series(labels).value_counts()}")
        
        # Step 4: Save processed data
        print("\nStep 4: Saving processed data...")
        
        # Save the full processed dataset
        processed_data_path = self.output_dir / "iot_fully_processed.csv"
        processed_data.to_csv(processed_data_path, index=False)
        
        # Save sequences for FEDformer
        sequences_path = self.output_dir / "iot_sequences.npz"
        np.savez(sequences_path, 
                sequences=sequences, 
                labels=labels, 
                attack_types=attack_types)
        
        # Save feature names and label encoders
        feature_info = {
            'feature_columns': [col for col in processed_data.columns if col not in 
                              ['is_anomaly', 'attack_type', 'attack_type_name', 'source_file']],
            'label_encoder_classes': self.label_encoder.classes_.tolist(),
            'scaler_mean': self.scaler.mean_.tolist(),
            'scaler_scale': self.scaler.scale_.tolist()
        }
        
        import json
        with open(self.output_dir / "feature_info.json", 'w') as f:
            json.dump(feature_info, f)
        
        print(f"Saved processed data to: {processed_data_path}")
        print(f"Saved sequences to: {sequences_path}")
        
        return {
            'processed_data': processed_data,
            'sequences': sequences,
            'labels': labels,
            'attack_types': attack_types
        }

def main():
    # Initialize preprocessor
    preprocessor = IoTPreprocessorEnhanced(
        data_dir="C:/Users/fanne/Desktop/Multimodal Threat Detection/data/logs",
        output_dir="data/iot/processed"
    )
    
    # Run the processing pipeline with sampling (use 1.0 for full data)
    result = preprocessor.process(sample_fraction=0.1)  # Start with 10% for testing
    
    if result is not None:
        print("\nProcessing completed successfully!")
        print(f"Total sequences: {len(result['sequences'])}")
        print(f"Anomaly ratio: {result['labels'].mean():.3f}")

if __name__ == "__main__":
    main()