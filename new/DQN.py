import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributions
import Categorical
import numpy as np
import random


class Buffer:
    def __init__(self):
        self.buffer = []

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = random.sample(self.buffer, batch_size)
        return (torch.FloatTensor(np.array(state)),
                torch.FloatTensor(np.array(action)),
                torch.FloatTensor(np.array(reward)),
                torch.FloatTensor(np.array(next_state)),
                torch.FloatTensor(np.array(done)))

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, input_size, output_size, hidden_size):
        super().__init__()
        self.nn = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.nn(x)


class DQNAgent:
    def __init__(self, epsilon_delacy, target_frequency, input_size, output_size, hidden_size, lr, gamma, epsilon):
        self.Q = DQN(input_size, output_size, hidden_size)
        self.Target_Q = DQN(input_size, output_size, hidden_size)
        self.epsilon = epsilon
        self.gamma = gamma
        self.lr = lr
        self.input_size = input_size
        self.output_size = output_size
        self.step = 0
        self.epsilon_delacy = epsilon_delacy
        self.target_frequency = target_frequency
        self.Target_Q.load_state_dict(self.Q.state_dict())
        self.buffer = Buffer()

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randrange(self.output_size)
        else:
            with torch.no_grad():
                q_value = self.Q(state)
                return torch.argmax(q_value)

    def update(self):
        if len(self.buffer) < self.target_frequency:
            return None

        state, action, reward, next_state, done = self.buffer.sample(batch_size=100)
        q_value = self.Q(state)
        with torch.no_grad():
            next_q = self.Target_Q(next_state)
            max_q = next_q.max(1)[0]
            target_q = reward + self.gamma * max_q * (1 - done)
        # DDQN
        with torch.no_grad():
            next_q = self.Q(next_state)
            next_action = next_q.argmax(1).unsqueeze(1)
            # gather(dim, index) 函数会按照 index 提供的坐标，从 next_q_target 中把值取出来。
            max_q = self.Target_Q(next_state).gather(1, next_action).squeeze(1)

            target_q = reward + self.gamma * max_q * (1 - done)
        loss = nn.MSELoss()(q_value, target_q)
        optimizer = optim.Adam(self.Q.parameters(), lr=self.lr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if self.step % 3 == 0:
            self.Target_Q.load_state_dict(self.Q.state_dict())
        self.step += 1
        self.epsilon -= self.epsilon * self.epsilon_delacy
