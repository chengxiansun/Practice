import torch
import torch.nn as nn  # 修正拼写：toch → torch
import torch.nn.functional as F


class DiffusionConfig:
    def __init__(self, steps):
        # steps: 扩散总步数 int
        self.steps = steps

        # 线性beta调度，形状: [steps]
        self.betas = torch.linspace(1e-4, 0.02, steps)
        # 单步alpha = 1 - beta，形状: [steps]
        self.alphas = 1 - self.betas
        # 累积alpha乘积 (alpha_bar)，形状: [steps]
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        # ========== 单步扩散系数（x_{t-1} → x_t） ==========
        # sqrt(alpha_t)，形状: [steps]
        self.sqrt_alphas = torch.sqrt(self.alphas)
        # sqrt(1 - alpha_t)，形状: [steps]
        self.sqrt_1_minus_alphas = torch.sqrt(1 - self.alphas)

        # ========== 直接扩散系数（x_0 → x_t，训练用核心公式） ==========
        # sqrt(alpha_bar_t)，形状: [steps]
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        # sqrt(1 - alpha_bar_t)，形状: [steps]
        self.sqrt_1_minus_alpha_bars = torch.sqrt(1 - self.alpha_bars)

    def forward_diffusion(self, x_0, t):
        """
        DDPM前向扩散：从x_0直接计算x_t（重参数化技巧）
        Args:
            x_0: 原始数据，形状 [batch_size, feature_dim]
            t: 每个样本的时间步，形状 [batch_size] (int64)
        Returns:
            x_t: 加噪后的数据，形状 [batch_size, feature_dim]
            noise: 生成的高斯噪声，形状 [batch_size, feature_dim]
        """
        # 生成与x_0同形状的标准高斯噪声，形状: [batch_size, feature_dim]
        noise = torch.randn_like(x_0)

        # 按时间步取出对应系数，并扩展维度用于广播
        # sqrt_alpha_bar_t: [batch_size] → [batch_size, 1]
        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t].view(-1, 1)
        # sqrt_1_minus_alpha_bar_t: [batch_size] → [batch_size, 1]
        sqrt_1m_alpha_bar_t = self.sqrt_1_minus_alpha_bars[t].view(-1, 1)

        # DDPM核心公式: x_t = sqrt(ᾱ_t)·x_0 + sqrt(1-ᾱ_t)·ε
        # 输出形状: [batch_size, feature_dim]，*是矩阵内数值乘法
        x_t = x_0 * sqrt_alpha_bar_t + noise * sqrt_1m_alpha_bar_t
        return x_t, noise


class Diffusion(nn.Module):
    def __init__(self, hidden_dim, input_dim, output_dim):
        super().__init__()
        # 拼接了1维时间特征，因此输入维度 = 原始特征维度 + 1
        self.nn = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),  # 修正：输入维度+1（拼接时间步）
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    # 修正：将forward方法移出__init__，作为类的成员方法
    def forward(self, x, t):
        """
        噪声预测网络前向传播
        Args:
            x: 加噪数据，形状 [batch_size, feature_dim]
            t: 时间步，形状 [batch_size] (int64)
        Returns:
            预测的噪声，形状 [batch_size, output_dim]
        """
        # 时间步归一化到[0,1]区间，作为额外特征
        # t: [batch_size] → [batch_size, 1]，float类型
        # 修正：原代码 t//100 会导致所有t变为0，完全丢失时间信息
        t_input = t.view(-1, 1).float() / 100.0

        # 在特征维度(dim=1)拼接输入x和时间特征
        # 修正：原代码dim=0会在batch维度拼接，导致batch翻倍、特征维度不变
        # x: [batch_size, feature_dim], t_input: [batch_size, 1]
        # 拼接后: [batch_size, feature_dim + 1]
        inputs = torch.cat([x, t_input], dim=1)

        # 网络输出形状: [batch_size, output_dim]
        return self.nn(inputs)


def train():
    # 修正拼写：deteset → dataset；构造示例数据集，形状 [样本总数, 特征维度64]
    dataset = torch.randn(10000, 64)  # 示例：10000个64维样本
    config = DiffusionConfig(steps=100)
    model = Diffusion(hidden_dim=128, input_dim=64, output_dim=64)  # 输出维度需与特征维度一致（预测噪声）
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()

    num_train_steps = 2000  # 修正：训练迭代数独立于扩散步数，原循环只跑100步不符合训练逻辑
    for step in range(num_train_steps):
        # 随机采样batch索引，形状 [batch_size=512]
        idx = torch.randint(0, len(dataset), (512,))
        # 取出batch的原始数据x_0，形状 [512, 64]
        x_0 = dataset[idx]
        # 为每个样本随机采样时间步t，形状 [512]，范围[0, steps)
        t = torch.randint(0, config.steps, (512,))

        # 前向扩散得到x_t和真实噪声，形状均为 [512, 64]
        x_t, noise = config.forward_diffusion(x_0, t)
        # 网络预测噪声，形状 [512, 64]
        pred_noise = model(x_t, t)

        # MSE损失：预测噪声与真实噪声的均方误差
        loss = loss_fn(pred_noise, noise)

        # 反向传播+参数更新
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 每100步打印损失
        if step % 100 == 0:
            print(f"Step {step:4d} | Loss: {loss.item():.4f}")


if __name__ == "__main__":
    train()