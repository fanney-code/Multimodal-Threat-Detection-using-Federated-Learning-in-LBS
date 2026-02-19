import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class IoTPreprocessor:
    def __init__(self, data_dir, output_dir):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def load_pcap_csv_files(self):
        """Load .pcap.csv files directly"""
        csv_files = list(self.data_dir.glob('*.pcap.csv'))
        print(f"Found {len(csv_files)} .pcap.csv files")
        return csv_files
    
    def process_csv_file(self, csv_file):
        """Process a single CSV file"""
        print(f"Processing {csv_file.name}...")
        
        try:
            # Load the CSV file
            df = pd.read_csv(csv_file)
            print(f"Loaded {len(df)} rows from {csv_file.name}")
            print(f"Columns: {list(df.columns)}")
            
            # Extract attack type from filename
            filename = csv_file.stem.lower()  # removes .csv, still has .pcap
            filename = filename.replace('.pcap', '')  # remove .pcap
            
            attack_type = 'benign'
            if 'backdoor' in filename:
                attack_type = 'backdoor'
            elif 'ddos' in filename:
                attack_type = 'ddos'
            elif 'mirai' in filename:
                attack_type = 'mirai'
            elif 'injection' in filename:
                attack_type = 'injection'
            elif 'scan' in filename:
                attack_type = 'scan'
            elif 'spoofing' in filename:
                attack_type = 'spoofing'
            elif 'mitm' in filename:
                attack_type = 'mitm'
            
            # Add labels
            df['attack_type'] = attack_type
            df['is_anomaly'] = 1 if attack_type != 'benign' else 0
            df['source_file'] = csv_file.name
            
            return df
            
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
            return pd.DataFrame()
    
    def extract_time_features(self, df, time_column='timestamp', window_size='1S'):
        """Extract time-based features if timestamp exists"""
        if time_column not in df.columns:
            print(f"Warning: {time_column} column not found. Using row-based features.")
            return self.extract_basic_features(df)
        
        print("Extracting time-based features...")
        
        # Convert timestamp
        df[time_column] = pd.to_datetime(df[time_column], unit='s', errors='coerce')
        df = df.dropna(subset=[time_column])
        
        if df.empty:
            return pd.DataFrame()
        
        df.set_index(time_column, inplace=True)
        
        features = []
        
        # Group by source-destination if available
        group_columns = []
        if 'src_ip' in df.columns:
            group_columns.append('src_ip')
        if 'dst_ip' in df.columns:
            group_columns.append('dst_ip')
        
        if group_columns:
            for group_name, group_data in df.groupby(group_columns):
                # Resample by time window
                resampled = group_data.resample(window_size)
                
                for time_window, window_data in resampled:
                    if len(window_data) > 0:
                        feature_row = {
                            'timestamp': time_window,
                            'packet_count': len(window_data),
                            'total_bytes': window_data['length'].sum() if 'length' in window_data.columns else 0,
                            'avg_packet_size': window_data['length'].mean() if 'length' in window_data.columns else 0,
                            'attack_type': window_data['attack_type'].iloc[0],
                            'is_anomaly': window_data['is_anomaly'].iloc[0]
                        }
                        
                        # Add group information
                        if len(group_columns) == 1:
                            feature_row[group_columns[0]] = group_name
                        else:
                            for i, col in enumerate(group_columns):
                                feature_row[col] = group_name[i]
                        
                        features.append(feature_row)
        else:
            # No grouping columns, just use time
            resampled = df.resample(window_size)
            for time_window, window_data in resampled:
                if len(window_data) > 0:
                    feature_row = {
                        'timestamp': time_window,
                        'packet_count': len(window_data),
                        'total_bytes': window_data['length'].sum() if 'length' in window_data.columns else 0,
                        'avg_packet_size': window_data['length'].mean() if 'length' in window_data.columns else 0,
                        'attack_type': window_data['attack_type'].iloc[0],
                        'is_anomaly': window_data['is_anomaly'].iloc[0]
                    }
                    features.append(feature_row)
        
        return pd.DataFrame(features)
    
    def extract_basic_features(self, df):
        """Extract basic features without time grouping"""
        print("Extracting basic features...")
        
        features = []
        
        # Group by source-destination if available
        group_columns = []
        if 'src_ip' in df.columns:
            group_columns.append('src_ip')
        if 'dst_ip' in df.columns:
            group_columns.append('dst_ip')
        
        if group_columns:
            for group_name, group_data in df.groupby(group_columns):
                feature_row = {
                    'packet_count': len(group_data),
                    'total_bytes': group_data['length'].sum() if 'length' in group_data.columns else 0,
                    'avg_packet_size': group_data['length'].mean() if 'length' in group_data.columns else 0,
                    'attack_type': group_data['attack_type'].iloc[0],
                    'is_anomaly': group_data['is_anomaly'].iloc[0]
                }
                
                # Add group information
                if len(group_columns) == 1:
                    feature_row[group_columns[0]] = group_name
                else:
                    for i, col in enumerate(group_columns):
                        feature_row[col] = group_name[i]
                
                features.append(feature_row)
        else:
            # No grouping, just overall statistics
            feature_row = {
                'packet_count': len(df),
                'total_bytes': df['length'].sum() if 'length' in df.columns else 0,
                'avg_packet_size': df['length'].mean() if 'length' in df.columns else 0,
                'attack_type': df['attack_type'].iloc[0],
                'is_anomaly': df['is_anomaly'].iloc[0]
            }
            features.append(feature_row)
        
        return pd.DataFrame(features)
    
    def process_all_files(self):
        """Process all .pcap.csv files"""
        csv_files = self.load_pcap_csv_files()
        
        if not csv_files:
            print("No .pcap.csv files found!")
            return None
        
        all_features = []
        
        for csv_file in csv_files:
            try:
                # Load and process the file
                df = self.process_csv_file(csv_file)
                
                if not df.empty:
                    # Try time-based features first, fall back to basic features
                    time_features = self.extract_time_features(df)
                    
                    if not time_features.empty:
                        all_features.append(time_features)
                        print(f"Extracted {len(time_features)} time windows from {csv_file.name}")
                    else:
                        basic_features = self.extract_basic_features(df)
                        all_features.append(basic_features)
                        print(f"Extracted {len(basic_features)} basic features from {csv_file.name}")
                        
            except Exception as e:
                print(f"Failed to process {csv_file.name}: {e}")
                continue
        
        if all_features:
            # Combine all features
            combined_df = pd.concat(all_features, ignore_index=True)
            
            # Save the processed data
            output_file = self.output_dir / "iot_processed_data.csv"
            combined_df.to_csv(output_file, index=False)
            print(f"\nSaved processed data to: {output_file}")
            print(f"Final dataset shape: {combined_df.shape}")
            
            return combined_df
        else:
            print("No files were successfully processed")
            return None

def main():
    # Initialize preprocessor
    preprocessor = IoTPreprocessor(
        data_dir="C:/Users/fanne/Desktop/Multimodal Threat Detection/data/logs",
        output_dir="data/iot/processed"
    )
    
    # Process all files
    result = preprocessor.process_all_files()
    
    if result is not None:
        print("\nFirst few rows of processed data:")
        print(result.head())
        print(f"\nAttack type distribution:")
        print(result['attack_type'].value_counts())

if __name__ == "__main__":
    main()