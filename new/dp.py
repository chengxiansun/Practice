import torch
import toch.nn as nn
import torch.nn.functional as F


class DiffusionConfig:
    def __init__(self, steps):
        self.steps = steps
        # 修正拼写 + 按原论文设置beta上限为0.02
        self.betas = torch.linspace(1e-4, 0.02, steps)
        self.alphas = 1 - self.betas
        # 修正拼写 + 显式指定维度 + 规范命名
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        
        # 单步扩散的系数
        self.sqrt_alphas = torch.sqrt(self.alphas)
        # 修正公式：正确计算 sqrt(1 - alpha_t)
        self.sqrt_1_minus_alphas = torch.sqrt(1 - self.alphas)
        
        # 【DDPM最常用的预计算项：从x0直接推xt的系数】
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_1_minus_alpha_bars = torch.sqrt(1 - self.alpha_bars)

    def forward_diffussion(self, x_0, t):
        noise = torch.randn_like(x_0)
        x = x_0 * self.sqrt_alphas[t].view(-1, 1) + noise * self.sqrt_1_sub_alphas[t].view(-1, 1)
        return x, noise


class Diffusion(nn.Module):
    def __init__(self, hidden_dim, input_dim, output_dim):
        super().__init__()
        self.nn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

        def forward(self, x, t):
            t_input = t.view(-1, 1).float() // 100
            inputs = torch.cat([x, t_input], dim=0)
            return self.nn(inputs)


def train():
    deteset = []
    config = DiffusionConfig(100)
    model = Diffusion(128, 64, 32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()
    for step in range(config.steps):
        idx = torch.randint(0, len(deteset), (512,))
        x_0 = deteset[idx]
        t = torch.randint(0, config.steps, (512,))
        x_t, noise = config.forward_diffussion(x_0, t)
        pre_noise = model(x_t, t)
        loss = loss_fn(pre_noise, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
