import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributions
import Categorical


class A2C(nn.Module):
    def __init__(self, state_size, action_size, hidden_size):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state):
        action = self.actor(state)
        value = self.critic(state)
        return action, value


class Agent(nn.Module):
    def __init__(self, lr, gamma, entropy_coef, state_size, action_size, hidden_size):
        super().__init__()
        self.model = A2C(state_size, action_size, hidden_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.entropy_coef = entropy_coef

    def update(self, state, action, reward, next_state, done):
        logits, value = self.model(state)

        # 1. 前向传播，获取当前状态的动作分布和价值
        dist = Categorical(logits=logits)
        # 2. 获取下一步状态的价值 V(s_t+1)
        with torch.no_grad():
            _, next_value = self.model(next_state)
            next_value = next_value * (1 - done)
        td_target = reward + next_value * self.gamma
        advantage = td_target - value
        # 4. 计算 Critic 损失 (想要让 V(s) 逼近真实的 td_target)
        critic_loss = 0.5 * torch.pow(advantage, 2).mean()
        # 5. 计算 Actor 损失 (优势值越大，越鼓励该动作)
        log_prob = dist.log_prob(action)
        # 强化学习中通常使用梯度上升，PyTorch 默认是梯度下降，所以加负号
        actor_loss = -torch.mean(log_prob * advantage)

