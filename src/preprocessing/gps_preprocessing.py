# src/preprocessing/gps_preprocessing.py

import os
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from tqdm import tqdm

class GPSPreprocessor:
    def __init__(self, input_dir, output_file):
        self.input_dir = input_dir
        self.output_file = output_file
        self.processed_data = []

    def get_all_plt_files(self):
        plt_files = []
        for root, dirs, files in os.walk(self.input_dir):
            for file in files:
                if file.endswith(".plt"):
                    plt_files.append(os.path.join(root, file))
        return plt_files

    def preprocess_file(self, file_path):
        try:
            df = pd.read_csv(file_path, skiprows=6, header=None,
                             names=["latitude", "longitude", "unused", "altitude", "date_days", "date", "time"])
            
            # Convert to numeric
            df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
            df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
            df = df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)

            # Compute distance and delta_time
            distances = [0.0]
            delta_times = [0.0]
            for i in range(1, len(df)):
                prev = (df.loc[i-1, "latitude"], df.loc[i-1, "longitude"])
                curr = (df.loc[i, "latitude"], df.loc[i, "longitude"])
                distances.append(geodesic(prev, curr).meters)
                
                t1 = pd.to_datetime(df.loc[i-1, "date"] + " " + df.loc[i-1, "time"])
                t2 = pd.to_datetime(df.loc[i, "date"] + " " + df.loc[i, "time"])
                delta_times.append((t2 - t1).total_seconds())

            df["distance"] = distances
            df["delta_time"] = delta_times
            df["speed"] = df.apply(lambda row: row["distance"]/row["delta_time"] if row["delta_time"] > 0 else 0, axis=1)

            # Extract user_id and trajectory_id
            user_id = os.path.basename(os.path.dirname(os.path.dirname(file_path)))  # folder two levels up
            trajectory_id = os.path.splitext(os.path.basename(file_path))[0]

            df["user_id"] = user_id
            df["trajectory_id"] = trajectory_id

            return df
        except Exception as e:
            print(f"❌ Error processing {file_path}: {e}")
            return None

    def run(self):
        print(f"🔍 Searching in: {self.input_dir}")
        files = self.get_all_plt_files()
        print(f"✅ Found {len(files)} GPS files.")

        for file_path in tqdm(files, desc="Processing GPS files"):
            df = self.preprocess_file(file_path)
            if df is not None:
                self.processed_data.append(df)

        if self.processed_data:
            final_df = pd.concat(self.processed_data, ignore_index=True)
            os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
            final_df.to_csv(self.output_file, index=False)
            print(f"🚀 Preprocessed GPS data saved to {self.output_file}")

if __name__ == "__main__":
    input_directory = r"C:\Users\fanne\Desktop\Multimodal Threat Detection\data\gps\Geolife Trajectories 1.3\Data"
    output_csv = r"C:\Users\fanne\Desktop\Multimodal Threat Detection\data\gps_preprocessed\gps_preprocessed.csv"
    
    preprocessor = GPSPreprocessor(input_directory, output_csv)
    preprocessor.run()
