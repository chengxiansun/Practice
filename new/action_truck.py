from collections import deque
import numpy as np


class TemporalEnsembler:
    def __init__(self, chunk_size, action_dim, decay):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.decay = decay
        self.memory = deque(maxlen=chunk_size)

    def step(self, new_chunk):
        self.memory.append(new_chunk)
        weights = []
        action_candidates = []
        for i, chunk in enumerate(self.memory):
            # 第i个旧块中， 对应当前时刻的预测处于索引i处
            action_candidates.append(chunk[i])
            weights.append(np.exp(-self.decay * i))
        weights = np.array(weights)
        action_candidates = np.array(action_candidates)
        fused_action = np.sum(weights[:, None] * action_candidates, axis=0) / np.sum(weights)
        return fused_action
