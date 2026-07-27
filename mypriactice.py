import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


def softmax(x, axis=-1):
    max_x = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - max_x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
        Attention(Q, K, V) = softmax(QK^T / √d_k) V

        Args:
            Q: Query  [batch, heads, seq_len, d_k]
            K: Key    [batch, heads, seq_len, d_k]
            V: Value  [batch, heads, seq_len, d_v]
            mask:     注意力掩码（0 表示需要掩码的位置）
        Returns:
            output: 注意力输出 [batch, heads, seq_len, d_v]
            attention_weights: 注意力权重 [batch, heads, seq_len, seq_len]
    """
    d_k = Q.shape(-1)
    scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attention_weights = F.softmax(scores, dim=-1)
    attention = attention_weights @ V
    return attention, attention_weights


# 1--位置编码--#
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        """
        正弦位置编码
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        """
        # 创建初始掩码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        # 分母
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000) / d_model))
        # 计算位置编码
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 增加批次维度
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        # Transformer 内部的注意力机制（Attention）在计算时，会进行向量的内积运算。
        # 内积展开后，语义和位置的信息会交织在一起。模型完全有能力在后续的线性层中，把“语义信号”和“位置信号”重新分离开来。
        return x + self.pe[:, :x.size(1), :]


#  多头注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        batch_size, seq_len, d_model = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        return x.transpose(2, 1)  # [batch_size, self.num_heads, seq_len, self.d_k]

    def combine_heads(self, x):
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(2, 1).contiguous()
        return x.view(batch_size, seq_len, self.d_model)

    def forward(self, Q, K, V, mask=None,kv_cache=None,use_kv=True):
        W_Q = self.W_Q(Q)
        W_K = self.W_K(K)
        W_V = self.W_V(V)
        if kv_cache:
            K_cahe,V_chae=kv_cache
            K=torch.cat((K,K_cahe),dim=1)
            V=torch.cat((V,V_chae),dim=1)
        new_cache=(K,V) if use_kv else None
        Q = self.split_heads(W_Q)
        K = self.split_heads(W_K)
        V = self.split_heads(W_V)
        atten_output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)
        atten_output = self.combine_heads(atten_output)
        output = self.W_O(atten_output)
        return output, attention_weights,new_cache


# 前馈网络
class FeedForward(nn.Module):
    """
      FFN(x) = ReLU(xW1 + b1)W2 + b2
      通常 d_ff = 4 * d_model
      """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.liner1 = nn.Linear(d_model, d_ff)
        self.liner2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.liner2(self.dropout(self.liner1(x)))


# 编码器
class EncoderLayer(nn.Module):
    """
    Transformer 编码器层
    自注意力 + 前馈网络 + 残差连接 + 层归一化
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.MultiHeadAttention = MultiHeadAttention(d_model, num_heads, dropout)
        self.FeedForward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 1. 多头自注意力 + 残差连接 + LayerNorm
        attention, attention_weights,_ = self.MultiHeadAttention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attention))
        # 2. 前馈网络 + 残差连接 + LayerNorm
        ff_output = self.FeedForward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x, attention_weights


#  Transformer 编码器 ====================
class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers,
                 d_ff, max_len, dropout=0.1):
        super().__init__()
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        # 多层编码器
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, x, mask=None):
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        # 3. 通过所有编码器层
        attention_weights = []
        for layer in self.layers:
            x, attention_weight = layer(x, mask)
            attention_weights.append(attention_weight)
        return x, attention_weights


# 生成因果掩码
def generate_square_subsequent_mask(seq_len):
    """
    生成解码器因果掩码（Look-ahead Mask），防止看到未来位置的 token
    返回形状 [seq_len, seq_len]，可见位置为 1，掩码位置为 0
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.float32))
    return mask


# 生成填充掩码
def generate_square_padding_mask(seq, indx):
    """
        生成 Padding 掩码，填充位置为 0，有效位置为 1
        Args:
            seq: 输入序列 [batch, seq_len]
            pad_idx: 填充 token 的索引
        Returns:
            mask: [batch, 1, 1, seq_len]，适配注意力矩阵的广播维度
        """
    mask = (seq != indx).float().unsqueeze(1).unsqueeze(2)
    return mask


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # 掩码自注意力（解码器自身的自注意力，带因果掩码）
        self.MultiHeadAttention = MultiHeadAttention(d_model, num_heads, dropout)

        # 交叉注意力（编码器-解码器注意力，Q来自解码器，K/V来自编码器输出）
        self.MultiHeadAttention = MultiHeadAttention(d_model, num_heads, dropout)
        # 前馈网络
        self.FeedForward = FeedForward(d_model, d_ff, dropout)
        # 三层归一化

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None,cache=None):
        """
        Args:
            x: 解码器输入特征 [batch, tgt_seq_len, d_model]
            memory: 编码器输出特征 [batch, src_seq_len, d_model]
            tgt_mask: 目标序列掩码（因果掩码 + Padding掩码）
            memory_mask: 源序列掩码（用于交叉注意力的Padding掩码）
        Returns:
            x: 解码器层输出特征
            self_attn_weights: 自注意力权重
            cross_attn_weights: 交叉注意力权重
        """
        self_attn_weights,new_cache = self.MultiHeadAttention(x, x, x, tgt_mask,kv_cache=cache,use_cache=True)
        x = self.norm1(x + self.dropout(self_attn_weights))
        cross_attn_weights = self.MultiHeadAttention(x, memory, memory, tgt_mask)
        x = self.norm2(x + self.dropout(cross_attn_weights))
        ff_output = self.FeedForward(x)

        x = self.norm3(x + self.dropout(ff_output))
        return x, self_attn_weights, cross_attn_weights,new_cache


# Transformer 解码器
class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers,
                 d_ff, max_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        attention_weights = []
        cross_attn_weights = []
        for layer in self.layers:
            x, attention_weight, cross_attn_weight = layer(x, memory, tgt_mask, memory_mask)

            attention_weights.append(attention_weight)
            cross_attn_weights.append(cross_attn_weight)
        return x, attention_weights, cross_attn_weights
