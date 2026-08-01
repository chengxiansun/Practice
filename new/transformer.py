import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


def softmax(x):
    """
    numpy版softmax（本代码未实际使用，仅保留）
    Args:
        x: [dim] numpy数组
    Returns:
        [dim] 归一化后结果
    """
    e_x = np.exp(x - np.max(x))  # [dim] 数值稳定：减去最大值
    return e_x / e_x.sum(axis=0)  # [dim] 沿第0维归一化


def scaled_dot_product_attention(query, key, value, mask=None):
    """
    缩放点积注意力
    Args:
        query: [batch_size, n_head, seq_q, d_k]
        key:   [batch_size, n_head, seq_k, d_k]
        value: [batch_size, n_head, seq_k, d_v]  通常d_v = d_k
        mask:  [batch_size, 1, 1, seq_k] 或 [1, 1, seq_q, seq_k] 广播即可
    Returns:
        output: [batch_size, n_head, seq_q, d_v]
        attention_weights: [batch_size, n_head, seq_q, seq_k]
    """
    d_k = query.size(-1)  # int，单头的特征维度

    # Q·K^T 计算注意力分数
    # key.transpose(-1, -2): [batch_size, n_head, d_k, seq_k]
    # score: [batch_size, n_head, seq_q, seq_k]
    scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(d_k)

    if mask is not None:
        # mask==0 的位置填充负无穷，softmax后趋近于0
        scores = scores.masked_fill(mask == 0, -1e9)  # [batch_size, n_head, seq_q, seq_k]

    # 沿最后一维（key序列维度）做softmax
    attention_weights = F.softmax(scores, dim=-1)  # [batch_size, n_head, seq_q, seq_k]

    # 注意力权重乘Value
    output = torch.matmul(attention_weights, value)  # [batch_size, n_head, seq_q, d_v]
    return output, attention_weights


class PositionEmbedding(nn.Module):
    """正弦位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model  # int，模型总维度

        # pe: [max_len, d_model] 初始化位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        # position: [max_len, 1] 位置索引列向量
        position = torch.arange(0, max_len).unsqueeze(1).float()

        # 计算正弦/余弦的分母项: [d_model//2]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 偶数维用sin，奇数维用cos
        pe[:, 0::2] = torch.sin(position * div_term)  # [max_len, d_model//2]
        pe[:, 1::2] = torch.cos(position * div_term)  # [max_len, d_model//2]

        # 增加batch维度，方便广播: [1, max_len, d_model]
        pe = pe.unsqueeze(0)
        # 注册为buffer（不参与梯度更新，随模型保存/移动设备）
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, d_model] 输入嵌入
        Returns:
            [batch_size, seq_len, d_model] 嵌入+位置编码
        """
        # 取前seq_len个位置编码，与x广播相加
        # self.pe[:, :x.size(1), :]: [1, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]  # [batch_size, seq_len, d_model]
        return x


class MultiHeadAttention(nn.Module):
    """多头注意力"""

    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.n_head = n_head  # int，注意力头数
        self.d_model = d_model  # int，总特征维度
        self.d_k = d_model // n_head  # int，单头特征维度

        # Q/K/V/O 线性投影层，输入输出均为d_model
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.kv_cache = None  # KV缓存，推理时使用

    def split_heads(self, x):
        """
        将最后一维拆分为 n_head * d_k，并交换到头维度在前
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            [batch_size, n_head, seq_len, d_k]
        """
        batch_size = x.size(0)
        # [batch_size, seq_len, n_head, d_k]
        x = x.view(batch_size, -1, self.n_head, self.d_k)
        # 交换seq_len和n_head维度 → [batch_size, n_head, seq_len, d_k]
        return x.transpose(1, 2)

    def combine_heads(self, x):
        """
        多头合并回单向量
        Args:
            x: [batch_size, n_head, seq_len, d_k]
        Returns:
            [batch_size, seq_len, d_model]
        """
        batch_size = x.size(0)
        # 交换回seq_len在前 → [batch_size, seq_len, n_head, d_k]
        x = x.transpose(1, 2).contiguous()
        # 合并最后两维 → [batch_size, seq_len, d_model]
        return x.view(batch_size, -1, self.d_model)

    def forward(self, q, k, v, mask=None):
        """
        Args:
            q: [batch_size, seq_q, d_model]
            k: [batch_size, seq_k, d_model]
            v: [batch_size, seq_k, d_model]
            mask: 注意力掩码
        Returns:
            output: [batch_size, seq_q, d_model]
            attention_weights: [batch_size, n_head, seq_q, seq_k]
        """
        batch_size = q.size(0)

        # 线性投影 → 拆分为多头
        Q = self.split_heads(self.W_Q(q))  # [batch_size, n_head, seq_q, d_k]
        K = self.split_heads(self.W_K(k))  # [batch_size, n_head, seq_k, d_k]
        V = self.split_heads(self.W_V(v))  # [batch_size, n_head, seq_k, d_k]

        # KV Cache 推理加速
        if self.kv_cache is not None:
            K_cache, V_cache = self.kv_cache
            # 在序列维度(dim=2)拼接历史缓存
            K = torch.cat([K_cache, K], dim=2)  # [batch_size, n_head, seq_k+cache_len, d_k]
            V = torch.cat([V_cache, V], dim=2)  # [batch_size, n_head, seq_k+cache_len, d_k]
        self.kv_cache = (K, V)  # 更新缓存

        # 缩放点积注意力
        # attn_output: [batch_size, n_head, seq_q, d_k]
        # attn_weights: [batch_size, n_head, seq_q, seq_k]
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # 合并多头 → 输出投影
        attn_output = self.combine_heads(attn_output)  # [batch_size, seq_q, d_model]
        output = self.W_O(attn_output)  # [batch_size, seq_q, d_model]
        output = self.dropout(output)

        return output, attn_weights


class FeedForward(nn.Module):
    """前馈网络：两层线性+ReLU"""

    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model  # 默认扩展4倍
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),  # [batch, seq_len, d_ff]
            nn.ReLU(),
            nn.Linear(d_ff, d_model),  # [batch, seq_len, d_model]
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            [batch_size, seq_len, d_model]
        """
        return self.net(x)


class EncoderLayer(nn.Module):
    """单层Encoder：自注意力 + 前馈 + 残差归一化"""

    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout)
        self.ffn = FeedForward(d_model, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Args:
            x: [batch_size, seq_len, d_model]
            mask: [batch_size, 1, 1, seq_len] padding掩码
        Returns:
            x: [batch_size, seq_len, d_model]
            attn_weights: [batch_size, n_head, seq_len, seq_len]
        """
        # 自注意力子层：残差 + 归一化（Post-LN结构）
        attn_output, attn_weights = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))  # [batch_size, seq_len, d_model]

        # 前馈子层：残差 + 归一化
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))  # [batch_size, seq_len, d_model]

        return x, attn_weights


class TransformerEncoder(nn.Module):
    """完整Encoder：嵌入 + 位置编码 + 多层EncoderLayer"""

    def __init__(self, vocab_size, d_model, n_head, num_layers=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        # 词嵌入层：vocab_size个词，每个映射为d_model维向量
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionEmbedding(d_model)

        # 多层Encoder堆叠
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_head, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, mask=None):
        """
        Args:
            x: [batch_size, seq_len] 输入token索引
            mask: [batch_size, 1, 1, seq_len] padding掩码
        Returns:
            x: [batch_size, seq_len, d_model] 编码输出
            all_attn_weights: list，每层的注意力权重
        """
        # 词嵌入 + 缩放（原Transformer论文技巧）
        x = self.embedding(x) * math.sqrt(self.d_model)  # [batch_size, seq_len, d_model]
        x = self.pos_emb(x)  # [batch_size, seq_len, d_model]

        all_attn_weights = []
        for layer in self.layers:
            x, attn_weights = layer(x, mask)
            all_attn_weights.append(attn_weights)

        return x, all_attn_weights


def generate_subsequent_mask(seq_len):
    """
    生成因果掩码（下三角掩码），Decoder自注意力用，禁止看到未来token
    Args:
        seq_len: int，序列长度
    Returns:
        [1, 1, seq_len, seq_len] 掩码矩阵，下三角为1，上三角为0
    """
    # 上三角矩阵（不包含对角线）置0，下三角为1
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
    # 增加batch和head维度，方便广播: [1, 1, seq_len, seq_len]
    return mask.unsqueeze(0).unsqueeze(0)


def padding_mask(seq, pad_idx=0):
    """
    生成padding掩码，标记填充位置
    Args:
        seq: [batch_size, seq_len] token索引序列
        pad_idx: int，填充符的索引
    Returns:
        [batch_size, 1, 1, seq_len] padding掩码，非填充为1，填充为0
    """
    # seq != pad_idx: [batch_size, seq_len] bool类型
    # 扩展维度以匹配注意力分数形状
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask  # [batch_size, 1, 1, seq_len]


class DecoderLayer(nn.Module):
    """单层Decoder：自注意力 + 交叉注意力 + 前馈 + 残差归一化"""

    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout)  # 自注意力
        self.cross_attn = MultiHeadAttention(d_model, n_head, dropout)  # 交叉注意力
        self.ffn = FeedForward(d_model, dropout=dropout)  # 前馈网络

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        """
        Args:
            x: [batch_size, tgt_seq_len, d_model] Decoder端输入
            memory: [batch_size, src_seq_len, d_model] Encoder输出
            tgt_mask: [1, 1, tgt_seq_len, tgt_seq_len] 因果掩码
            memory_mask: [batch_size, 1, 1, src_seq_len] 源端padding掩码
        Returns:
            x: [batch_size, tgt_seq_len, d_model]
            self_attn_weights: [batch_size, n_head, tgt_seq_len, tgt_seq_len]
            cross_attn_weights: [batch_size, n_head, tgt_seq_len, src_seq_len]
        """
        # 1. 自注意力子层
        self_attn_out, self_attn_w = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(self_attn_out))  # [batch_size, tgt_seq_len, d_model]

        # 2. 交叉注意力子层：Query来自Decoder，Key/Value来自Encoder输出
        cross_attn_out, cross_attn_w = self.cross_attn(x, memory, memory, memory_mask)
        x = self.norm2(x + self.dropout(cross_attn_out))  # [batch_size, tgt_seq_len, d_model]

        # 3. 前馈子层
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))  # [batch_size, tgt_seq_len, d_model]

        return x, self_attn_w, cross_attn_w


class TransformerDecoder(nn.Module):
    """完整Decoder：嵌入 + 位置编码 + 多层DecoderLayer"""

    def __init__(self, vocab_size, d_model, n_head, num_layers=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionEmbedding(d_model)

        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_head, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        """
        Args:
            x: [batch_size, tgt_seq_len] 目标端token索引
            memory: [batch_size, src_seq_len, d_model] Encoder输出
            tgt_mask: 因果掩码
            memory_mask: 源端padding掩码
        Returns:
            x: [batch_size, tgt_seq_len, d_model] 解码输出
            all_attn_weights: list，每层自注意力+交叉注意力权重
        """
        x = self.embedding(x) * math.sqrt(self.d_model)  # [batch_size, tgt_seq_len, d_model]
        x = self.pos_emb(x)  # [batch_size, tgt_seq_len, d_model]
        x = self.dropout(x)

        all_attn_weights = []
        for layer in self.layers:
            x, self_attn_w, cross_attn_w = layer(x, memory, tgt_mask, memory_mask)
            all_attn_weights.append((self_attn_w, cross_attn_w))

        return x, all_attn_weights