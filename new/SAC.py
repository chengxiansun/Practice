import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
import random


class Policy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, log_std_min, log_std_max):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.std = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.mean(x)
        log_std = self.std(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        action = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-8)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob

    def evaluate_actions(self, state):
        # 修正：使用重参数化采样，与 sample 逻辑相同
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        action = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-8)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob


class Buffer:
    def __init__(self):
        self.buffer = deque(maxlen=100000)  # 可适当增大容量

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (torch.FloatTensor(np.array(state)),
                torch.FloatTensor(np.array(action)),
                torch.FloatTensor(np.array(reward)).unsqueeze(1),  # 保持二维
                torch.FloatTensor(np.array(next_state)),
                torch.FloatTensor(np.array(done)).unsqueeze(1))

    def __len__(self):
        return len(self.buffer)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # Q 函数：输入 state 和 action，输出一个标量 Q 值
        self.model = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.model(x)


class SAC(nn.Module):
    def __init__(self, hidden_dim, tau, state_dim, action_dim, gamma, alpha, lr, batch_size):
        super().__init__()
        self.critic1 = Critic(state_dim, action_dim)
        self.critic2 = Critic(state_dim, action_dim)
        self.target_critic1 = Critic(state_dim, action_dim)
        self.target_critic2 = Critic(state_dim, action_dim)
        self.actor = Policy(state_dim, action_dim, hidden_dim, -20, 2)

        # 修正优化器名称一致
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=lr)

        self.buffer = Buffer()
        self.tau = tau
        self.gamma = gamma
        self.alpha = alpha
        self.batch_size = batch_size

        # 目标网络初始化为对应 critic 的参数
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

    def select_action(self, state, deterministic=False):
        if deterministic:
            with torch.no_grad():
                mean, _ = self.actor.forward(state)
                action = torch.tanh(mean)
                log_prob = None  # 确定性动作不计算 log_prob
            return action.detach(), log_prob
        else:
            action, log_prob = self.actor.sample(state)
            return action.detach(), log_prob

    def update(self):
        if len(self.buffer) < self.batch_size:
            return

        state, action, reward, next_state, done = self.buffer.sample(self.batch_size)

        with torch.no_grad():
            next_action, next_log = self.actor.sample(next_state)
            target_q1 = self.target_critic1(next_state, next_action)
            target_q2 = self.target_critic2(next_state, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward + (1.0 - done) * self.gamma * target_q

        # 更新 Critic
        q1_loss = F.mse_loss(self.critic1(state, action), target_q)
        q2_loss = F.mse_loss(self.critic2(state, action), target_q)

        self.critic1_optimizer.zero_grad()
        self.critic2_optimizer.zero_grad()
        q1_loss.backward()
        q2_loss.backward()
        self.critic1_optimizer.step()
        self.critic2_optimizer.step()

        # 更新 Actor
        new_action, log_prob = self.actor.evaluate_actions(state)
        q1_new = self.critic1(state, new_action)   # 修正：使用 critic1，输入 state 和 new_action
        q2_new = self.critic2(state, new_action)
        q_new = torch.min(q1_new, q2_new)
        #   鼓励探索
        policy_loss = -(q_new-self.alpha * log_prob ).mean()

        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        self.actor_optimizer.step()

        # 软更新目标网络
        for target_param, local_param in zip(self.target_critic1.parameters(), self.critic1.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1.0 - self.tau) * target_param.data)

        for target_param, local_param in zip(self.target_critic2.parameters(), self.critic2.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1.0 - self.tau) * target_param.data)