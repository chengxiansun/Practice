import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCriticNet(nn.Module):
    """一个简单的共享主干网络，分别输出 Actor 和 Critic"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )
        self.actor = nn.Linear(hidden_dim, action_dim)  # 输出动作 logits
        self.critic = nn.Linear(hidden_dim, 1)  # 输出状态价值 V(s)

    def forward(self, state):
        features = self.backbone(state)
        action_logits = self.actor(features)
        state_value = self.critic(features)
        return action_logits, state_value


class A2CCore:
    def __init__(self, model, lr=1e-3, gamma=0.99, entropy_coef=0.01):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.entropy_coef = entropy_coef  # 熵权重的系数

    def update(self, state, action, reward, next_state, done):
        """
        单步更新核心逻辑 (One-step TD Update)
        所有输入均为张量形式
        """
        # 1. 前向传播，获取当前状态的动作分布和价值
        logits, value = self.model(state)
        dist = Categorical(logits=logits)

        # 2. 获取下一步状态的价值 V(s_t+1)
        with torch.no_grad():
            _, next_value = self.model(next_state)
            # 如果回合结束，下一步的未来价值为 0
            next_value = next_value * (1 - done)

            # 3. 核心计算：计算 TD 目标值和优势值 Advantage
        td_target = reward + self.gamma * next_value
        advantage = td_target - value

        # 4. 计算 Critic 损失 (想要让 V(s) 逼近真实的 td_target)
        critic_loss = 0.5 * advantage.pow(2).mean()

        # 5. 计算 Actor 损失 (优势值越大，越鼓励该动作)
        log_prob = dist.log_prob(action)
        # 强化学习中通常使用梯度上升，PyTorch 默认是梯度下降，所以加负号
        actor_loss = -(log_prob * advantage.detach()).mean()

        # 6. 计算策略熵 (Entropy)，增加策略的多样性，鼓励探索
        entropy = dist.entropy().mean()

        # 7. 联合总损失
        total_loss = actor_loss + critic_loss - self.entropy_coef * entropy

        # 8. 反向传播更新网络
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return total_loss.item(), actor_loss.item(), critic_loss.item()