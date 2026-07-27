import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. 准备数据集（双螺旋二维数据点）
# ==========================================
def generate_spiral_data(num_samples=2000):
    theta = np.linspace(0, 4 * np.pi, num_samples)
    r = theta / (4 * np.pi)

    # 臂 1
    x1 = r * np.cos(theta) + np.random.randn(num_samples) * 0.03
    y1 = r * np.sin(theta) + np.random.randn(num_samples) * 0.03
    # 臂 2
    x2 = -r * np.cos(theta) + np.random.randn(num_samples) * 0.03
    y2 = -r * np.sin(theta) + np.random.randn(num_samples) * 0.03

    data = np.vstack([np.hstack([x1, x2]), np.hstack([y1, y2])]).T
    return torch.tensor(data, dtype=torch.float32)


# ==========================================
# 2. 定义扩散模型的核心参数（加噪调度器）
# ==========================================
class DiffusionConfig:
    def __init__(self, num_steps=100):
        self.num_steps = num_steps
        # 线性加噪策略（从 0.0001 到 0.02）
        self.betas = torch.linspace(1e-4, 0.02, num_steps)
        self.alphas = 1.0 - self.betas
        # 计算累计乘积 alpha_bar
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # 为了方便后续计算，预先算好平方根
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)


config = DiffusionConfig(num_steps=100)


# ==========================================
# 3. 前向过程：一步到位加噪公式
# ==========================================
def forward_diffusion(x_0, t, config):
    """根据公式直接从 x_0 算第 t 步的噪声图"""
    noise = torch.randn_like(x_0)

    # 提取对应时间步的系数
    sqrt_alpha_bar = config.sqrt_alphas_cumprod[t].view(-1, 1)
    sqrt_one_minus_alpha_bar = config.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)

    # 加噪公式：x_t = √α_bar * x_0 + √(1 - α_bar) * ε
    x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
    return x_t, noise


# ==========================================
# 4. 定义神经网络（预测噪声）
# ==========================================
class DiffusionMLP(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        # 因为要输入坐标(x,y)和时间t，所以输入维度是 2 + 1 = 3
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # 输出预测的噪声 (ε_x, ε_y)
        )

    def forward(self, x_t, t):
        # t 的形状通常是 [batch_size]，需要扩展成 [batch_size, 1] 才能和 x_t 拼接
        t_input = t.view(-1, 1).float() / 100.0  # 归一化时间步
        inputs = torch.cat([x_t, t_input], dim=-1)
        return self.net(inputs)


# ==========================================
# 5. 训练模型
# ==========================================
dataset = generate_spiral_data()
model = DiffusionMLP()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

print("开始训练...")
for epoch in range(3000):
    # 随机采样一个 batch
    idx = torch.randint(0, len(dataset), (512,))
    x_0 = dataset[idx]

    # 随机给每个样本生成一个时间步 t
    t = torch.randint(0, config.num_steps, (512,))

    # 1. 前向加噪
    x_t, true_noise = forward_diffusion(x_0, t, config)

    # 2. 预测噪声
    pred_noise = model(x_t, t)

    # 3. 算损失并更新
    loss = loss_fn(pred_noise, true_noise)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch + 1}/3000, Loss: {loss.item():.4f}")


# ==========================================
# 6. 反向采样过程：从纯高斯噪声中生成双螺旋
# ==========================================
@torch.no_grad()
def sample(model, config, num_samples=1000):
    model.eval()
    # 1. 从纯高斯噪声开始 x_T
    x = torch.randn(num_samples, 2)

    # 2. 从 T-1 一路倒退回 0
    for t_idx in reversed(range(config.num_steps)):
        t = torch.full((num_samples,), t_idx, dtype=torch.long)

        # 预测噪声
        pred_noise = model(x, t)

        # 提取系数
        beta = config.betas[t_idx]
        alpha = config.alphas[t_idx]
        sqrt_one_minus_alpha_bar = config.sqrt_one_minus_alphas_cumprod[t_idx]

        # DDPM 采样公式算上一步的 x_{t-1}
        mean = (1 / torch.sqrt(alpha)) * (x - (beta / sqrt_one_minus_alpha_bar) * pred_noise)

        if t_idx > 0:
            # 加上方差噪声（最后一步 t=0 不加）
            noise = torch.randn_like(x)
            sigma = torch.sqrt(beta)
            x = mean + sigma * noise
        else:
            x = mean
    return x


# 生成并可视化
generated_data = sample(model, config)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.scatter(dataset[:, 0], dataset[:, 1], c='g', s=2, alpha=0.5)
plt.title("True Data (Spiral)")
plt.xlim(-1.5, 1.5);
plt.ylim(-1.5, 1.5)

plt.subplot(1, 2, 2)
plt.scatter(generated_data[:, 0], generated_data[:, 1], c='r', s=2, alpha=0.5)
plt.title("Generated Data via Diffusion")
plt.xlim(-1.5, 1.5);
plt.ylim(-1.5, 1.5)
plt.show()