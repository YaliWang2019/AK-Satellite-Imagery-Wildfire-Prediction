import torch
from src.models.cnn import SimpleCNN

model = SimpleCNN()

x = torch.randn(2, 1, 256, 256)
y = model(x)

print(y.shape)  # (2, 1)