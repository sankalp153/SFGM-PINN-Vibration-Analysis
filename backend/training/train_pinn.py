import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import load_and_preprocess_data
import sys
import os

# Safely get the absolute path to the project root
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))

# Add backend to path so it can find models
sys.path.append(os.path.join(project_root, "backend"))
from models.networks import PINN

def train_model():
    # 1. Load Data using absolute paths
    data_path = os.path.join(project_root, "data", "raw", "sfgm_dataset.csv")
    save_dir = os.path.join(project_root, "backend", "models", "trained")
    
    try:
        tensors, input_dim = load_and_preprocess_data(data_path, save_dir)
    except FileNotFoundError:
        print(f"Error: Could not find the dataset at {data_path}")
        return
        
    X_train, y_train = tensors['X_train'], tensors['y_train']
    
    # 2. Initialize Model
    model = PINN(input_dim=input_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    mse_loss = nn.MSELoss()
    
    epochs = 1000
    lambda_physics_1 = 0.1 # Weight for Monotonicity constraint
    lambda_physics_2 = 0.1 # Weight for Positivity constraint
    
    # In our feature array, Cutout_Radius is the last feature (-1)
    cutout_radius_idx = -1 

    model.train()
    print("Starting PINN Training...")
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Enable tracking history for input gradients (required for physics loss)
        X_train.requires_grad_(True)
        
        # Forward pass
        y_pred = model(X_train)
        
        # Data Loss (MSE)
        data_loss = mse_loss(y_pred, y_train)
        
        # --- PHYSICS LOSS FORMULATION ---
        phys_loss_pos = torch.mean(torch.relu(-y_pred))
        
        dy_dx = torch.autograd.grad(
            outputs=y_pred, 
            inputs=X_train, 
            grad_outputs=torch.ones_like(y_pred),
            create_graph=True
        )[0]
        
        dy_dr = dy_dx[:, cutout_radius_idx]
        phys_loss_mono = torch.mean(torch.relu(dy_dr))
        
        # Total Loss
        total_loss = data_loss + (lambda_physics_1 * phys_loss_mono) + (lambda_physics_2 * phys_loss_pos)
        
        total_loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d}: Total Loss: {total_loss.item():.4f} | Data Loss: {data_loss.item():.4f} | Phys (Mono): {phys_loss_mono.item():.4f}")

    # Save model
    save_path = os.path.join(save_dir, "pinn_model.pth")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Training complete. Model saved to {save_path}.")

if __name__ == "__main__":
    train_model()