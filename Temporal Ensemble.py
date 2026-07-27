from collections import deque
import numpy as np


class TemporalEnsembler:
    def __init__(self, chunk_size: int, action_dim: int, decay: float = 0.1):
        """
        Temporal Ensemble 时序融合器
        :param chunk_size: 单个动作块（action chunk）包含的时间步长度 K
        :param action_dim: 单步动作向量的维度（如7自由度机械臂为7）
        :param decay: 指数衰减系数 m；值越大越偏向最新预测，值越小越平滑
        """
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.decay = decay
        # 定长队列：最多保存 chunk_size 个历史动作块，超出自动丢弃最旧块
        self.chunk_buffer = deque(maxlen=chunk_size)

    def step(self, new_chunk: np.ndarray) -> np.ndarray:
        """
        输入新预测的动作块，输出融合后的当前时刻动作
        :param new_chunk: 模型最新输出的动作块，形状 [chunk_size, action_dim]
        :return: 融合后的单步动作，形状 [action_dim]
        """
        # 最新动作块加入队列头部
        self.chunk_buffer.appendleft(new_chunk)

        weights = []
        action_candidates = []

        # 遍历所有历史块：i=0 为最新块，i 越大块越旧
        for i, chunk in enumerate(self.chunk_buffer):
            # 第 i 个旧块中，对应当前时刻的预测位于索引 i 处
            action_candidates.append(chunk[i])
            # 指数权重：w_i = exp(-decay * i)
            weights.append(np.exp(-self.decay * i))

        weights = np.array(weights)
        action_candidates = np.array(action_candidates)

        # 加权平均得到最终融合动作
        fused_action = np.sum(weights[:, None] * action_candidates, axis=0) / np.sum(weights)
        return fused_action