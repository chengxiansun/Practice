import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRa(nn.Module):

    def __init__(self, original_layer: nn.Linear, rank: int = 8, alpha: float = 16.0):
        """
          LoRA 低秩适配线性层
          :param original_layer: 原始预训练的 nn.Linear 层
          :param rank: 低秩秩数 r，远小于输入/输出维度
          :param alpha: 缩放系数，最终缩放比例 = alpha / rank
        """
        super().__init__()
        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        self.rank = rank
        self.scaling = alpha / rank

        # 冻结原始权重
        self.weight = original_layer.weight.detach().requires_grad_(False)
        self.bias = original_layer.bias.detach().requires_grad_(False) if original_layer.bias else None
        # 创建秩低矩阵
        self.lorA = nn.Parameter(torch.empty(rank, self.in_features))
        self.lorB = nn.Parameter(torch.zeros(rank, self.out_features))
        # 高斯初始化
        nn.init.normal_(self.lorA, mean=0.0, std=0.01)

    def forward(self, input):
        base_out = F.linear(input, self.weight, self.bias)
        lora_out = input @ self.lorA.T @ self.lorB.T * self.scaling
        return lora_out + base_out
