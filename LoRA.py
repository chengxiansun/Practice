import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random
import numpy as np
import torch.optim as optim


class LoRALinear(nn.Module):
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

        # 1. 冻结原始权重与偏置，全程不参与梯度更新
        self.weight = original_layer.weight.detach().requires_grad_(False)
        self.bias = original_layer.bias.detach().requires_grad_(False) \
            if original_layer.bias is not None else None

        # 2. 新增两个低秩可训练矩阵
        # lora_A: 降维 [rank, in_dim]，随机初始化
        # lora_B: 升维 [out_dim, rank]，初始化为0（保证初始状态与原模型完全一致）
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))

        # 初始化 A 矩阵（原论文采用高斯初始化）
        nn.init.normal_(self.lora_A, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 主干通路：原始线性层输出
        base_out = F.linear(x, self.weight, self.bias)
        # LoRA 旁路：低秩变换 + 缩放
        lora_out = x @ self.lora_A.T @ self.lora_B.T * self.scaling
        # 两路相加得到最终输出
        return base_out + lora_out


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state):
        return self.model(state)



class ReplayMemory:
    def __init__(self, capacity):
        self.capacity = deque(maxlen=capacity)

    def push(self, state, action, reward, state_next, done):
        self.capacity.append((state, action, reward, state_next, done))

    def sample(self, batch_size):
        batch = random.sample(self.capacity, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (torch.FloatTensor(np.array(states)),
                torch.LongTensor(np.array(actions)),
                torch.FloatTensor(np.array(rewards)),
                torch.FloatTensor(np.array(next_states)),
                torch.FloatTensor(np.array(dones))
                )
    def __len__(self):
        return len(self.capacity)



class Agent(nn.Module):
    def __init__(self, state_dim, action_dim, lr, gamma, epsilon_start, epsilon_end, epsilon_decay, buffer_size,
                 batch_size, target_update):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_dim = action_dim
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon_start  # 探索率
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update  # 目标网络更新频率

        self.Q= DQN(self.state_dim, self.action_dim,128)
        self.target_Q = DQN(self.state_dim, self.action_dim,128)
        self.target_Q.load_state_dict(self.Q.state_dict())
        self.optimizer = optim.Adam(self.Q.parameters(), lr=lr)
        self.memory = ReplayMemory(buffer_size)

        # 记录训练步数
        self.steps = 0
    def select_action(self, state, training=True):
        if random.random() < self.epsilon and training:
            return random.randrange(self.action_dim)
        else:
            with torch.no_grad():
                state = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.Q(state)
                return torch.argmax(q_values).item()
    def update(self):
        if len(self.memory) < self.batch_size:
            return None  # 经验不够，不更新
        # 从缓冲区采样更新
        tates, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        #计算当前Q-value
        q_values = self.Q(next_states)
        q_value=q_values.gather(1, actions.unsqueeze(1)).squeeze(1)#生成状态动作对
        # 单q贝尔曼方程： Q_target=reward+gamma*Q_max(s‘，A’)*(1-done)
        with torch.no_grad():
            next_q_value = self.target_Q(next_states)
            q_max = next_q_value.max(1)[0]
            target_q_value = rewards + self.gamma * q_max * (1-dones)
        # 双q写法： Q_tagert= reward+ gamma*Q_network(s',argmax Q_cuurent(s',a'))*(1-done)
        with torch.no_grad():
            next_action= self.Q(next_states).max(1)[1].unsqueeze(1)
            next_q_max = self.target_Q(next_states).gather(1, next_action).squeeze(1)
            target_q_value = rewards + self.gamma * next_q_max * (1-dones)
        loss=nn.MSELoss()(q_value,target_q_value)
        self.optimizer.zero_grad()
        loss.backward()
        #梯度裁剪
        self.optimizer.step()
        self.epsilon=max(self.epsilon_end,self.epsilon_decay*self.epsilon)
        self.steps+=1
        if self.steps%self.target_update==0:
            self.target_Q.load_state_dict(self.Q.state_dict())
        return loss.item()

