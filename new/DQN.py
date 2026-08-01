import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import random


class Buffer:
    """经验回放池"""
    def __init__(self):
        # 存储格式：list[(state, action, reward, next_state, done), ...]
        self.buffer = []

    def push(self, state, action, reward, next_state, done):
        """存入单条经验
        state:      [state_dim]   单步状态
        action:     int           离散动作索引
        reward:     float         单步奖励
        next_state: [state_dim]   下一时刻状态
        done:       bool/float    终止标志
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """采样一个batch的经验
        Args:
            batch_size: int 批次大小
        Returns:
            state:      [batch_size, state_dim]
            action:     [batch_size]  int64类型
            reward:     [batch_size]
            next_state: [batch_size, state_dim]
            done:       [batch_size]
        """
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)

        return (
            torch.FloatTensor(np.array(state)),      # [batch_size, state_dim]
            torch.LongTensor(np.array(action)),      # [batch_size] 动作索引必须为长整型
            torch.FloatTensor(np.array(reward)),     # [batch_size]
            torch.FloatTensor(np.array(next_state)), # [batch_size, state_dim]
            torch.FloatTensor(np.array(done))        # [batch_size]
        )

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    """Q值网络：输入状态，输出每个动作的Q值
    原始DQN与DDQN共用同一套网络结构，差异仅在目标Q值计算逻辑
    """
    def __init__(self, input_size, output_size, hidden_size):
        """
        input_size:  int 状态维度
        output_size: int 离散动作总数
        hidden_size: int 隐藏层维度
        """
        super().__init__()
        self.nn = nn.Sequential(
            nn.Linear(input_size, hidden_size),  # [batch, input_size] → [batch, hidden_size]
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), # [batch, hidden_size] → [batch, hidden_size]
            nn.ReLU(),
            nn.Linear(hidden_size, output_size), # [batch, hidden_size] → [batch, output_size]
        )

    def forward(self, x):
        """
        Args:
            x: [batch_size, input_size] 输入状态批次
        Returns:
            [batch_size, output_size] 每个动作对应的Q值
        """
        return self.nn(x)


class DQNAgent:
    """
    智能体实现：当前代码为 DDQN（Double DQN）版本
    原始 DQN 的计算方式已以注释形式标注在 update 函数中
    """
    def __init__(self, epsilon_decay, target_frequency, input_size, output_size, hidden_size, lr, gamma, epsilon):
        self.Q = DQN(input_size, output_size, hidden_size)        # 当前Q网络（实时更新）
        self.Target_Q = DQN(input_size, output_size, hidden_size) # 目标Q网络（延迟更新）
        self.Target_Q.load_state_dict(self.Q.state_dict())        # 初始化目标网络权重
        self.Target_Q.eval()                                      # 目标网络设为评估模式，不计算梯度

        # 超参数
        self.epsilon = epsilon                # 初始探索概率
        self.gamma = gamma                    # 奖励折扣因子
        self.lr = lr                          # 学习率
        self.input_size = input_size          # 状态维度
        self.output_size = output_size        # 离散动作数量
        self.step = 0                         # 更新步数计数器
        self.epsilon_decay = epsilon_decay    # epsilon衰减系数
        self.target_frequency = target_frequency  # 目标网络更新频率（每多少步同步一次）

        # 优化器和损失函数
        self.optimizer = optim.Adam(self.Q.parameters(), lr=self.lr)
        self.loss_fn = nn.MSELoss()

        self.buffer = Buffer()  # 经验回放池

    def select_action(self, state, training=True):
        """epsilon-贪心策略选择动作
        原始DQN与DDQN的动作选择逻辑完全一致
        Args:
            state: [state_dim] 单步状态（numpy数组/list）
            training: bool 是否为训练模式（训练时启用随机探索）
        Returns:
            action: int 动作索引
        """
        if training and random.random() < self.epsilon:
            # 随机探索：等概率选一个动作
            return random.randrange(self.output_size)
        else:
            with torch.no_grad():
                # 单样本增加batch维度，转为float张量
                # state: [state_dim] → [1, state_dim]
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                # q_value: [1, output_size]
                q_value = self.Q(state_tensor)
                # 取Q值最大的动作索引，转为int标量
                return torch.argmax(q_value, dim=1).item()

    def update(self):
        """执行一步网络更新
        Returns:
            loss: float 当前批次损失，buffer不足时返回None
        """
        batch_size = 100
        if len(self.buffer) < batch_size:
            return None

        # ========== 1. 从回放池采样经验 ==========
        # state:      [100, input_size]
        # action:     [100]  每个样本执行的动作索引
        # reward:     [100]  每个样本获得的即时奖励
        # next_state: [100, input_size]
        # done:       [100]  每个样本是否终止
        state, action, reward, next_state, done = self.buffer.sample(batch_size)

        # ========== 2. 计算当前网络的Q值 ==========
        # 原始DQN与DDQN该步骤完全一致
        # q_value: [100, output_size] 每个样本所有动作的Q值
        q_value = self.Q(state)
        # 取出每个样本「实际执行动作」对应的Q值
        # action: [100] → [100, 1] 适配gather的索引维度
        action_index = action.unsqueeze(1)
        # current_q: [100, 1] → [100]
        current_q = q_value.gather(dim=1, index=action_index).squeeze(1)

        # ==================================================
        # ---------------- 原始 DQN 写法 ----------------
        # 核心逻辑：直接用目标网络对下一状态取最大Q值
        # 缺点：会导致Q值过高估计（overestimation）
        # --------------------------------------------------
        # with torch.no_grad():
        #     # 目标网络计算下一状态所有动作的Q值
        #     next_q_target = self.Target_Q(next_state)  # [100, output_size]
        #     # 直接取每个样本的最大Q值
        #     max_next_q = next_q_target.max(dim=1)[0]   # [100]
        #     # 贝尔曼方程计算目标Q值，终止状态未来奖励为0
        #     target_q = reward + self.gamma * max_next_q * (1 - done)  # [100]
        # ==================================================

        # ==================================================
        # ---------------- DDQN 写法（当前生效）----------------
        # 核心逻辑：动作选择和动作评估解耦
        # 1. 用当前Q网络（Q）选择下一状态的最优动作
        # 2. 用目标Q网络（Target_Q）计算该动作的Q值
        # 优点：缓解Q值过高估计的问题
        # --------------------------------------------------
        with torch.no_grad():
            # 步骤1：用「当前Q网络」选出next_state下最优动作的索引
            next_q_eval = self.Q(next_state)        # [100, output_size]
            next_action = next_q_eval.argmax(dim=1).unsqueeze(1)  # [100, 1]

            # 步骤2：用「目标Q网络」计算该动作对应的Q值
            next_q_target = self.Target_Q(next_state)  # [100, output_size]
            # 按索引取值，max_next_q: [100, 1] → [100]
            max_next_q = next_q_target.gather(dim=1, index=next_action).squeeze(1)

            # 步骤3：贝尔曼方程计算目标Q值，终止状态(done=1)未来奖励为0
            target_q = reward + self.gamma * max_next_q * (1 - done)  # [100]
        # ==================================================

        # ========== 4. 损失计算与参数更新 ==========
        # 原始DQN与DDQN该步骤完全一致
        # current_q: [100], target_q: [100] 维度完全对齐
        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # ========== 5. 定期同步目标网络 + epsilon衰减 ==========
        # 原始DQN与DDQN均采用目标网络延迟更新机制
        self.step += 1
        # 每target_frequency步，将当前网络权重同步到目标网络
        if self.step % self.target_frequency == 0:
            self.Target_Q.load_state_dict(self.Q.state_dict())

        # epsilon指数衰减，逐步降低探索概率
        self.epsilon *= (1 - self.epsilon_decay)

        return loss.item()