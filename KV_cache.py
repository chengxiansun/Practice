import torch
import torch.nn as nn
import math


class SimpleSelfAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, kv_cache=None, use_cache=False):
        """
        x: 输入序列 [batch, seq_len, d_model]
        kv_cache: (K_cache, V_cache) 或 None
        use_cache: 是否使用/生成缓存
        """
        batch_size, seq_len, _ = x.shape

        # 计算Q, K, V
        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k)

        # 如果使用KV Cache
        if kv_cache is not None:
            K_cache, V_cache = kv_cache
            K = torch.cat([K_cache, K], dim=1)  # 拼接历史K
            V = torch.cat([V_cache, V], dim=1)  # 拼接历史V

        # 保存新的cache
        new_cache = (K, V) if use_cache else None

        # 计算注意力
        # 调整维度: [batch, heads, seq_len, d_k]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Scaled Dot-Product Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )

        output = self.W_o(attn_output)
        return output, new_cache


# 模拟VLA模型的token生成过程
class SimpleVLATokenGenerator:
    def __init__(self, d_model=512, vocab_size=1000):
        self.attention = SimpleSelfAttention(d_model)
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.action_head = nn.Linear(d_model, vocab_size)

    def generate(self, vision_tokens, max_new_tokens=10):
        """
        vision_tokens: 视觉编码后的token [batch, vis_seq_len, d_model]
        生成动作序列
        """
        batch_size = vision_tokens.shape[0]
        generated_tokens = []

        # 第一阶段：处理视觉token（prefill）
        print("=== Prefill阶段：处理视觉tokens ===")
        current_input = vision_tokens
        hidden_states, kv_cache = self.attention(current_input, use_cache=True)

        # 获取第一个动作token
        action_logits = self.action_head(hidden_states[:, -1:, :])
        next_token = torch.argmax(action_logits, dim=-1)
        generated_tokens.append(next_token.item())
        print(f"生成token 1: {next_token.item()}")

        # 第二阶段：逐token生成（decode）
        print("\n=== Decode阶段：使用KV Cache逐token生成 ===")
        for i in range(1, max_new_tokens):
            # 只传入新生成的token
            token_embedding = torch.randn(batch_size, 1, self.d_model)

            # 使用缓存的K,V
            hidden_states, kv_cache = self.attention(
                token_embedding,
                kv_cache=kv_cache,
                use_cache=True
            )

            # 预测下一个token
            action_logits = self.action_head(hidden_states[:, -1:, :])
            next_token = torch.argmax(action_logits, dim=-1)
            generated_tokens.append(next_token.item())
            print(f"生成token {i + 1}: {next_token.item()}, "
                  f"KV Cache大小: K.shape={kv_cache[0].shape}")

        return generated_tokens



