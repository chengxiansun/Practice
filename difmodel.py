import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# 定义扩散模型的核心参数（加噪调度器）
class DiffusionConfig:
    def __init__(self, num_steps):
        self.num_steps = num_steps
        # 生成等差数列
        self.betas = torch.linspace(1e-4, 0.02, num_steps)
        self.alphas = 1 - self.betas
        # 累乘
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)

    def forward_diffusion(self, x_0, t):
        noise = torch.randn_like(x_0)
        sqrt_alphas_cumprod = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        x = x_0 * sqrt_alphas_cumprod + sqrt_one_minus_alphas_cumprod * noise
        return x, noise


class DiffusionMLP(nn.Module):
    def __init__(self, hidden_dim=128, input_dim=3, output_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x, t):
        t_input = t.view(-1, 1).float() // 100
        inputs = torch.cat([x, t_input], dim=0)
        return self.net(inputs)


def train():
    dataset = []
    config = DiffusionConfig(100)
    model = DiffusionMLP()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_func = nn.MSELoss()
    for epoch in range(100):
        idx = torch.randint(0, len(dataset), (512,))
        x_0 = dataset[idx]
        t = torch.randint(0, config.num_steps, (512,))
        # 向前加噪声
        x_t, noise = config.forward_diffusion(x_0, t, config)
        pre_noise = model(x_t, t)
        loss = loss_func(pre_noise, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
