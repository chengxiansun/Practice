from pickletools import optimize

import torch
import numpy as np
from collections import deque
import random
import torch.nn as nn
import torch.nn.functional as F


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
        std = self.std(x)
        log_std = torch.clamp(std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t
        # 考虑tanh 变化，进行概率修正
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - y_t ** 2 + 1e-8)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob

    def evaluate_actions(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        action = torch.tanh(mean)
        log_prob = normal.log_prob(action)
        log_prob -= torch.log(1 - action ** 2 + 1e-8)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob


class Buffer():
    def __init__(self):
        self.buffer = deque(maxlen=100)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (torch.FloatTensor(np.array(state)),
                torch.FloatTensor(np.array(action)),
                torch.FloatTensor(np.array(reward)),
                torch.FloatTensor(np.array(next_state)),
                torch.FloatTensor(np.array(done)))

    def __len__(self):
        return len(self.buffer)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, state):
        return self.model(state)


class SAC(nn.Module):
    def __init__(self, hidden_dim, tau, state_dim, action_dim, gamma, lr, batch_size):
        super().__init__()
        self.critic1 = Critic(state_dim, action_dim)
        self.critic2 = Critic(state_dim, action_dim)
        self.target_critic1 = Critic(state_dim, action_dim)
        self.target_critic2 = Critic(state_dim, action_dim)
        self.actor = Policy(state_dim, hidden_dim, action_dim, -20, 2)
        self.actor_adm = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=lr)
        self.buffer = Buffer()
        self.tau = tau
        self.batch_size = batch_size
        self.target_critic1.load_state_dict(self.actor.state_dict())
        self.target_critic2.load_state_dict(self.actor.state_dict())

    def select_action(self, state, deterministic=False):
        if deterministic:
            action, log_prob = self.actor.evaluate_actions(state)
        else:
            action, log_prob = self.actor.sample(state)
        return action.detch(), log_prob

    def update(self):
        if len(self.buffer) < self.batch_size:
            return
        state, action, reward, next_state, done = self.buffer.sample(self.batch_size)
        with torch.no_grad():
            next_action, next_log = self.actor.sample(next_state)
            target_q1 = self.target_critic1(next_action)
            target_q2 = self.target_critic2(next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward + (1.0 - done) * self.gamma * target_q
        q1_loss = F.mse_loss(self.critic1(state, action), target_q)
        q2_loss = F.mse_loss(self.critic2(state, action), target_q)
        self.critic1_optimizer.zero_grad()
        self.critic2_optimizer.zero_grad()
        q1_loss.backward()
        q2_loss.backward()
        self.critic1_optimizer.step()
        self.critic2_optimizer.step()
        new_action, log_prob = self.actor.evaluate_actions(state)
        q1_new = self.q1(next_state, new_action)
        q2_new = self.q2(next_state, new_action)
        q_new = torch.min(q1_new, q2_new)
        policy_loss = (self.alpha * log_prob - q_new).mean()
        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        self.actor_optimizer.step()
        for target_param, local_param in zip(self.target_critic1.parameters(), self.critic1.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1 - self.tau) * target_param.data)

        for target_param, local_param in zip(self.target_critic2.parameters(), self.critic2.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1 - self.tau) * target_param.data)
