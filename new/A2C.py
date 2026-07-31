import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gym


# 1. 定义 Actor-Critic 联合网络
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        # 共享特征提取层
        self.fc = nn.Linear(state_dim, 128)
        # Actor 输出动作概率 (Logits)
        self.actor = nn.Linear(128, action_dim)
        # Critic 输出状态价值 V(s)
        self.critic = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.fc(x))
        policy_logits = self.actor(x)
        state_value = self.critic(x)
        return policy_logits, state_value


# 2. 初始化环境与网络
env = gym.make('CartPole-v1')
model = ActorCritic(env.observation_space.shape[0], env.action_space.n)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

gamma = 0.99  # 折扣因子

# 3. 训练主循环
for episode in range(500):
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        state_t = torch.FloatTensor(state).unsqueeze(0)

        # 前向传播：获取策略 Logits 和当前状态价值 V(s)
        policy_logits, value = model(state_t)

        # 根据 Actor 输出概率采样动作
        dist = Categorical(logits=policy_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        # 与环境交互
        next_state, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated
        total_reward += reward

        # 获取下一个状态的价值 V(s')
        next_state_t = torch.FloatTensor(next_state).unsqueeze(0)
        _, next_value = model(next_state_t)

        # --- A2C 核心计算 ---
        # 如果游戏结束，下一个状态价值为 0
        target_value = reward + (0 if done else gamma * next_value.item())

        # 计算优势函数 Advantage: A(s, a) = TD_Target - V(s)
        advantage = target_value - value.squeeze(0)

        # 损失函数组装
        # 1. Actor Loss: - log_prob * Advantage (使用 detach() 阻止 Advantage 计算网络梯度)
        actor_loss = -log_prob * advantage.detach()

        # 2. Critic Loss: MSE(TD_Target, V(s))
        critic_loss = F.mse_loss(value.squeeze(0), torch.tensor([target_value]))

        # 3. Entropy Loss: 鼓励探索（可选，增强稳定性）
        entropy_loss = -dist.entropy()

        # 组合总 Loss
        loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss

        # 反向传播更新网络参数
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        state = next_state

    if (episode + 1) % 50 == 0:
        print(f"Episode {episode + 1}, Total Reward: {total_reward}")

env.close()