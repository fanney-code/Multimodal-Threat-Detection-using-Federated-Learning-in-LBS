import pandas as pd
import os
from tqdm import tqdm
import numpy as np

# Input/Output paths
INPUT_CSV = "data/gps_preprocessed/gps_preprocessed.csv"
OUTPUT_CSV = "data/gps_preprocessed/gps_features.csv"

# Load preprocessed GPS data
df = pd.read_csv(INPUT_CSV)

# Group by user and trajectory
trajectory_groups = df.groupby(["user_id", "trajectory_id"])

# Feature extraction
features = []

for (user_id, traj_id), group in tqdm(trajectory_groups, desc="Extracting features"):
    group = group.sort_values("delta_time")  # ensure time order

    # Basic statistics
    total_distance = group["distance"].sum()
    duration = group["delta_time"].sum()
    avg_speed = group["speed"].mean()
    max_speed = group["speed"].max()
    min_speed = group["speed"].min()

    # Movement variability
    std_speed = group["speed"].std()
    mean_lat = group["latitude"].mean()
    mean_lon = group["longitude"].mean()

    # Number of stops (speed near zero)
    stops = (group["speed"] < 0.5).sum()

    # Prepare feature dict
    feature_dict = {
        "user_id": user_id,
        "trajectory_id": traj_id,
        "total_distance": total_distance,
        "duration": duration,
        "avg_speed": avg_speed,
        "max_speed": max_speed,
        "min_speed": min_speed,
        "std_speed": std_speed,
        "mean_lat": mean_lat,
        "mean_lon": mean_lon,
        "num_stops": stops,
        "num_points": len(group)
    }

    features.append(feature_dict)

# Create feature DataFrame
feature_df = pd.DataFrame(features)

# Save to CSV
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
feature_df.to_csv(OUTPUT_CSV, index=False)

print(f"✅ GPS trajectory features saved to {OUTPUT_CSV}")
