import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

def load_and_preprocess_data(data_path="data/raw/sfgm_dataset.csv", save_dir="backend/models/trained"):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please place your 24,000-row dataset here.")
    
    df = pd.read_csv(data_path)
    
    # Define columns
    cat_cols = ['Boundary_Condition', 'SFGM_Configuration']
    num_cols = ['VFI', 'PVF', 'PDF', 'Cutout_Radius']
    target_col = 'NDFP'
    
    # 1. One-Hot Encode Categorical Variables
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoded_cats = encoder.fit_transform(df[cat_cols])
    
    # 2. Scale Numerical Variables
    scaler = StandardScaler()
    scaled_nums = scaler.fit_transform(df[num_cols])
    
    # Combine features: [One-Hot Features, Scaled Numerical Features]
    # Note: Cutout_Radius is the LAST column in the input array. We need this index for the physics loss.
    X = np.hstack((encoded_cats, scaled_nums))
    y = df[target_col].values.reshape(-1, 1)
    
    # Save transformers for inference in Flask
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(encoder, os.path.join(save_dir, 'encoder.pkl'))
    joblib.dump(scaler, os.path.join(save_dir, 'scaler.pkl'))
    
    # Split data (70% train, 20% val, 10% test)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2222, random_state=42)
    
    # Convert to PyTorch tensors
    tensors = {
        'X_train': torch.FloatTensor(X_train), 'y_train': torch.FloatTensor(y_train),
        'X_val': torch.FloatTensor(X_val), 'y_val': torch.FloatTensor(y_val),
        'X_test': torch.FloatTensor(X_test), 'y_test': torch.FloatTensor(y_test)
    }
    
    return tensors, X.shape[1] # Return tensors and input dimension