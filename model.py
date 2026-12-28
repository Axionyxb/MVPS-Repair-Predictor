"""Полносвязные нейронные сети PyTorch для прогноза длительности ремонта."""
import torch
from torch import nn


class RepairNet(nn.Module):
    def __init__(self, input_size, layers, dropout=0.0):
        super().__init__()
        blocks = []
        for width in layers:
            blocks.extend([nn.Linear(input_size, width), nn.ReLU()])
            if dropout:
                blocks.append(nn.Dropout(dropout))
            input_size = width
        blocks.append(nn.Linear(input_size, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict_hours(model, x, mean, scale):
    model.eval()
    with torch.no_grad():
        prediction = model(torch.as_tensor(x, dtype=torch.float32)).numpy()
    return (prediction * scale + mean).clip(0.1)
