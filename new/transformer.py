import math

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


def scaled_dot_product_attention(query, key, value, mask):
    d_k = query.size(-1)
    score = torch.matmul(query, key.transport(-1, -2))
    score = score / math.sqrt(d_k)
    if mask is not None:
        score = score.masked_fill(mask == 0, -1e9)
    attention_weights = F.softmax(score, dim=-1)
    output = torch.matmul(attention_weights, value)
    return output, attention_weights


class PositionEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        dim = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * dim)
        pe[:, 1::2] = torch.cos(position * dim)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, x.size(1), :]
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.n_head = n_head
        self.d_model = d_model
        self.d_k = d_model // n_head
        self.Q = nn.Linear(d_model, d_model)
        self.K = nn.Linear(d_model, d_model)
        self.V = nn.Linear(d_model, d_model)
        self.O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x, batch_size):
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.n_head, self.d_k)
        return x.transpose(2, 1)

    def combine_heads(self, x, batch_size):
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(2, 1)
        return x.view(batch_size, seq_len, self.d_model)

    def forward(self, q, k, v, mask):
        Q = self.Q(q)
        K = self.K(k)
        V = self.V(v)
        Q = self.split_heads(Q, batch_size=self.n_head)
        K = self.split_heads(K, batch_size=self.n_head)
        V = self.split_heads(V, batch_size=self.n_head)
        # 如果使用KV Cache
        if self.kv_cache is not None:
            K_cache, V_cache = self.kv_cache
            K = torch.cat([K_cache, K], dim=1)  # 拼接历史K
            V = torch.cat([V_cache, V], dim=1)  # 拼接历史V
        # 保存新的cache
        new_cache = (K, V)

        attn_output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)
        attn_output = self.combine_heads(attn_output, batch_size=self.n_head)
        output = self.O(attn_output)
        output = self.dropout(output)
        return output, attention_weights


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),

            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Encoder(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.n_head = n_head
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff=d_model, dropout=dropout)
        self.attention = MultiHeadAttention(d_model, n_head=n_head, dropout=dropout)

    def forward(self, x, mask):
        attn_output, attn_weight = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x, attn_weight


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.n_head = n_head
        self.d_model = d_model
        self.embedding = nn.Embedding(d_model, d_model)
        self.pe = PositionEmbedding(d_model, max_len=5000)
        self.encoder = nn.ModuleList(
            Encoder(d_model, n_head=n_head, dropout=dropout)
            for _ in range(3)
        )

    def forward(self, x, mask):
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pe(x)
        atten_w = []
        for encoder in self.encoder:
            x, attention_weights = encoder(x, mask, mask)
            atten_w.append(attention_weights)
        return x, atten_w


def generate_sub_mask(seq_len):
    return torch.triu(torch.ones(seq_len, seq_len), diagonal=0)


def padding_mask(seq, idx):
    mask = (seq != idx).float().unsqueeze(1).unsqueezxe(2)
    return mask


class Decoder(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_head=n_head, dropout=dropout)
        self.feed_forward = FeedForward(d_model, d_ff=d_model, dropout=dropout)
        self.cross_attention = MultiHeadAttention(d_model, n_head=n_head, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, q, memory, tgt_mask, memory_mask):
        # 因果掩码，交叉掩码
        x, atten_w = self.attention(q, q, q, tgt_mask)
        x = self.norm1(x + atten_w)
        cross_output, cross_atten = self.cross_attention(x, memory, memory, memory_mask)
        x = self.norm2(x + cross_output)
        x = self.norm3(x + cross_atten)
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(d_model, d_model)
        self.pe = PositionEmbedding(d_model, max_len=5000)

        self.decoder = nn.ModuleList(
            Decoder(d_model, n_head=n_head, dropout=dropout)
            for _ in range(3)
        )
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, x, memory, tgt_mask, memory_mask):
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pe(x)
        x = self.dropout(x)
        attention_weights = []
        for decoder in self.decoder:
            x, attention_weights = decoder(x, memory, tgt_mask, memory_mask)
            attention_weights.append(attention_weights)
        return x, attention_weights
