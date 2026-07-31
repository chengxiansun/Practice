import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

# 1. 定义 Actor-Critic 联合网络
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.fc = nn.Linear(state_dim, 64)
        self.actor = nn.Linear(64, action_dim)   # 输出动作 logits
        self.critic = nn.Linear(64, 1)          # 输出状态价值 V(s)

    def forward(self, x):
        x = F.relu(self.fc(x))
        return self.actor(x), self.critic(x)

    def get_action_and_value(self, state, action=None):
        """给定状态，采样动作并计算 log_prob、entropy 和 value"""
        logits, value = self.forward(state)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value.squeeze(-1)


# 2. PPO 核心更新过程（单次训练 Step 示例）
def ppo_update(model, optimizer, states, actions, old_log_probs, returns, advantages,
               ppo_epochs=4, batch_size=32, clip_eps=0.2):
    """
    states, actions, old_log_probs, returns, advantages: 来自 Buffer 收集的一批轨迹数据
    """
    dataset_size = states.size(0)

    # 优势函数归一化（加速收敛与稳定性）
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # 对同一批 Rollout 数据进行多轮 (ppo_epochs) 梯度更新
    for _ in range(ppo_epochs):
        # 随机打乱索引，分批次 (Mini-batch) 更新
        permutation = torch.randperm(dataset_size)
        for start_idx in range(0, dataset_size, batch_size):
            batch_indices = permutation[start_idx : start_idx + batch_size]

            b_states = states[batch_indices]
            b_actions = actions[batch_indices]
            b_old_log_probs = old_log_probs[batch_indices]
            b_returns = returns[batch_indices]
            b_advantages = advantages[batch_indices]

            # --- 1. 用当前新策略重新前向传播 ---
            _, new_log_probs, entropy, new_values = model.get_action_and_value(b_states, b_actions)

            # --- 2. 重要性采样：计算概率比率 ratio = pi_theta(a|s) / pi_theta_old(a|s) ---
            # log(a) - log(b) = log(a/b)，求 exp 还原为比率
            ratios = torch.exp(new_log_probs - b_old_log_probs)

            # --- 3. 计算 Actor Loss (PPO Clipped Surrogate Objective) ---
            surr1 = ratios * b_advantages
            surr2 = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * b_advantages
            # 取 min 限制策略更新步长（加上负号转化为最小化 Loss）
            actor_loss = -torch.min(surr1, surr2).mean()

            # --- 4. 计算 Critic Loss (MSE) ---
            critic_loss = F.mse_loss(new_values, b_returns)

            # --- 5. 总 Loss 组合 (包含熵惩罚鼓励探索) ---
            entropy_loss = -entropy.mean()
            total_loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss

            # --- 6. 反向传播与参数更新 ---
            optimizer.zero_grad()
            total_loss.backward()
            # 梯度裁剪（防止梯度爆炸）
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()


# 3. 极简伪代码调用示例
if __name__ == "__main__":
    # 初始化环境参数与模型
    state_dim, action_dim = 4, 2
    model = ActorCritic(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    # 模拟从 Buffer 采样的 N 步轨迹数据（通常由在环境采集得到）
    N = 128
    dummy_states = torch.randn(N, state_dim)
    dummy_actions = torch.randint(0, action_dim, (N,))
    dummy_old_log_probs = torch.randn(N)
    dummy_returns = torch.randn(N)          # 计算出的 TD Target / Discounted Returns
    dummy_advantages = torch.randn(N)       # 计算出的 GAE 优势值

    # 执行 PPO 核心更新（同一批数据跑 4 次 Epochs）
    ppo_update(model, optimizer,
               dummy_states, dummy_actions, dummy_old_log_probs,
               dummy_returns, dummy_advantages,
               ppo_epochs=4, batch_size=32, clip_eps=0.2)

    print("PPO 核心更新流程完成！")