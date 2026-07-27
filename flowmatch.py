import torch
import torch.nn as nn


class FlowMatchingCore(nn.Module):
    def __init__(self, vector_field_net: nn.Module):
        super().__init__()
        # vector_field_net 是用户自定义的神经网络（例如 UNet 或 DiT）
        # 输入: x_t (形状与数据相同), t (标量或时间嵌入)
        # 输出: 预测的速度向量 v (形状与数据相同)
        self.net = vector_field_net

    def compute_loss(self, x_1: torch.Tensor) -> torch.Tensor:
        """
        训练阶段：计算条件流匹配损失 (Optimal Transport CFM)
        Args:
            x_1: 真实的干净数据样本, 形状为 [batch_size, channels, ...]
        """
        batch_size = x_1.shape[0]

        # 1. 采样随机噪声 x_0
        x_0 = torch.randn_like(x_1)

        # 2. 随机采样时间步 t，均匀分布在 [0, 1] 之间
        t = torch.rand(batch_size)

        # 为了方便与张量进行广播相乘，将 t 的维度扩展为 [batch_size, 1, 1, ...]
        # 自动适配一维、图像或音频等任意维度数据
        view_shape = [batch_size] + [1] * (x_1.ndim - 1)
        t_expanded = t.view(*view_shape)

        # 3. 核心公式：流路径线性插值，得到 t 时刻的中间状态 x_t
        x_t = (1.0 - t_expanded) * x_0 + t_expanded * x_1

        # 4. 核心公式：直线向量场的真实目标速度 (Target Velocity)
        target_velocity = x_1 - x_0

        # 5. 让神经网络根据当前状态 x_t 和时间 t，预测速度
        predicted_velocity = self.net(x_t, t)

        # 6. 计算 MSE 损失
        loss = torch.mean((predicted_velocity - target_velocity) ** 2)
        return loss

    @torch.no_grad()
    def sample(self, shape: torch.Size, steps: int = 50, device: str = "cuda") -> torch.Tensor:
        """
        推理阶段：从纯噪声出发，通过欧拉积分（Euler Integration）沿向量场走直线生成数据
        Args:
            shape: 期望生成的张量形状，例如 (batch_size, channels, height, width)
            steps: ODE 求解的步数（步数越多越准）
        """
        # 1. 从纯噪声 x_0 开始
        x_t = torch.randn(shape, device=device)

        # 2. 定义时间步长 dt
        dt = 1.0 / steps

        # 3. 模拟常微分方程 (ODE) 积分过程，从 t=0 走到 t=1
        for i in range(steps):
            # 当前时间 t
            t_val = i / steps
            # 构造输入给网络的 batch 级别的 t 张量
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.float32)

            # 预测当前位置的速度
            vt = self.net(x_t, t)

            # 欧拉一步：下一个位置 = 当前位置 + 速度 * 时间步长
            x_t = x_t + vt * dt

        # 4. 此时的 x_t 即为 t=1 时的生成数据 x_1
        return x_t