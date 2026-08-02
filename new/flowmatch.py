import torch
import torch.nn as nn


class FlowMatch(nn.Module):
    def __init__(self, vector_field_net: nn.Module):
        super().__init__()
        self.vector_field_net = vector_field_net

    def compute_loss(self, x_1):
        # 假设 x_1 维度为: (B, D_1, D_2, ..., D_N)，其中 B 是批次大小 (batch_size)
        batch_size = x_1.size(0)  # 标量 (int)

        # 生成与 x_1 形状完全相同的标准正态分布噪声
        x_0 = torch.randn_like(x_1)  # (B, D_1, D_2, ..., D_N)

        # 为 Batch 中每个样本随机采样一个时间步 t
        t = torch.randn(batch_size)  # (B,)

        # 构造广播形状，只有第 0 维是 B，其余维度均为 1
        # 维度数与 x_1 相同，即: [B, 1, 1, ..., 1] (共 N+1 个维度)
        view_shape = [batch_size] + [1] * (x_1.dim() - 1)

        # 将 t 重构形状以支持自动广播机制 (Broadcasting)
        t_expand = t.view(*view_shape)  # (B, 1, 1, ..., 1)
        x_t = (1.0 - t_expand) * x_1 + t_expand * x_0
        target_vector = x_1 - x_0
        predict_vector = self.vector_field_net(x_t, t)
        loss = torch.mean((target_vector - predict_vector) ** 2)
        return loss

    def sample(self, shape, steps):
        # 1. 从标准正态分布随机生成起始噪声点 x_0 (通常对应时间 t=0)
        x_t = torch.randn(shape)

        # 2. 计算每一步的时间增量 dt (例如 steps=100，则 dt=0.01)
        dt = 1.0 / steps

        # 3. 开启循环，按时间步从 0 逐渐走向 1
        for i in range(steps):
            t_val = i / steps  # 当前时间点 t_val，范围在 [0, 1) 之间

            # 构造 batch 级别的标量时间张量，形状为 (batch_size,)，确保每个样本都有对应的时间步
            t = torch.full((shape[0],), t_val)

            # 4. 将当前状态 x_t 和时间 t 送入神经网络，预测该位置的速度向量 vt
            vt = self.vector_field_net(x_t, t)

            # 5. 欧拉更新步骤：沿着预测的速度方向向前迈出一小步 (位置 += 速度 * 时间增量)
            x_t += dt * vt

        # 6. 经过 steps 次迭代后，x_t 已从噪声演变为逼真的生成数据，将其返回
        return x_t
