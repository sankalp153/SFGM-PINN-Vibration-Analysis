import pandas as pd
import numpy as np
import os

def generate_synthetic_data(num_samples=24000):
    np.random.seed(42)
    
    # 1. Categorical Inputs
    bcs = ['SSSS', 'SCSC', 'CSCS', 'CCCC']
    configs = [101, 111, 121, 161, 181]
    
    data = {
        'Boundary_Condition': np.random.choice(bcs, num_samples),
        'SFGM_Configuration': np.random.choice(configs, num_samples),
        'VFI': np.random.uniform(0, 100, num_samples),      # Volume Fraction Index
        'PVF': np.random.uniform(0, 0.5, num_samples),      # Porosity Volume Fraction
        'PDF': np.random.uniform(0, 1, num_samples),        # Porosity Distribution
        'Cutout_Radius': np.random.uniform(0, 0.5, num_samples) # Radius r
    }
    
    df = pd.DataFrame(data)
    
    # 2. Generate a physically "plausible" (but fake) NDFP target
    # NDFP usually goes down as cutout radius goes up, and up with stiffer configs
    base_ndfp = 1.5
    radius_penalty = df['Cutout_Radius'] * 0.5
    vfi_boost = df['VFI'] * 0.005
    
    df['NDFP'] = base_ndfp - radius_penalty + vfi_boost + np.random.normal(0, 0.05, num_samples)
    df['NDFP'] = df['NDFP'].clip(lower=0.1) # Ensure positive frequency
    
    # 3. Save to the correct folder
    save_path = "data/raw/sfgm_dataset.csv"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Successfully generated {num_samples} rows of synthetic data at {save_path}")

if __name__ == "__main__":
    generate_synthetic_data()