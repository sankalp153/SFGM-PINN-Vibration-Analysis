import torch
import torch.nn as nn

class BaseANN(nn.Module):
    def __init__(self, input_dim):
        super(BaseANN, self).__init__()
        # Architecture approximating the paper's capacity but adapted for One-Hot encoded inputs
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)

class PINN(BaseANN):
    def __init__(self, input_dim):
        super(PINN, self).__init__(input_dim)
        # The PINN inherits the same architecture, but will be trained with a physics-informed loss function