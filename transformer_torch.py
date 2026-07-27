import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==================== 1. 位置编码 ====================
class PositionalEncoding(nn.Module):
    """
    正弦位置编码
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        # 创建位置编码矩阵 [max_len, d_model]
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # [max_len, 1]

        # 计算分母：10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )  # [d_model/2]

        # 偶数位置用 sin，奇数位置用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 增加 batch 维度 [1, max_len, d_model]
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        return x + self.pe[:, :x.size(1), :]


# ==================== 2. 缩放点积注意力 ====================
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
    d_k = Q.size(-1)

    # 1. 计算注意力分数: Q @ K^T
    scores = torch.matmul(Q, K.transpose(-2, -1))  # [batch, heads, seq_len, seq_len]

    # 2. 缩放
    scores = scores / math.sqrt(d_k)

    # 3. 应用掩码（将 masked 位置设为 -inf）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # 4. Softmax 得到注意力权重
    attention_weights = F.softmax(scores, dim=-1)

    # 5. 加权求和
    output = torch.matmul(attention_weights, V)

    return output, attention_weights


# ==================== 3. 多头注意力 ====================
class MultiHeadAttention(nn.Module):
    """
    多头注意力：并行计算多组注意力，捕捉不同子空间的信息
    """

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # 线性变换矩阵
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        """将 d_model 拆分为 num_heads 个头"""
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # [batch, heads, seq_len, d_k]

    def combine_heads(self, x):
        """将多个头合并回 d_model"""
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.d_model)

    def forward(self, Q, K, V, mask=None):
        # 1. 线性变换
        Q = self.W_Q(Q)  # [batch, seq_len, d_model]
        K = self.W_K(K)
        V = self.W_V(V)

        # 2. 拆分多头
        Q = self.split_heads(Q)  # [batch, heads, seq_len, d_k]
        K = self.split_heads(K)
        V = self.split_heads(V)

        # 3. 计算注意力
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # 4. 合并多头
        attn_output = self.combine_heads(attn_output)

        # 5. 最终线性变换
        output = self.W_O(attn_output)

        return output, attn_weights


# ==================== 4. 前馈网络 ====================
class FeedForward(nn.Module):
    """
    FFN(x) = ReLU(xW1 + b1)W2 + b2
    通常 d_ff = 4 * d_model
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ==================== 5. 编码器层 ====================
class EncoderLayer(nn.Module):
    """
    Transformer 编码器层
    自注意力 + 前馈网络 + 残差连接 + 层归一化
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 1. 多头自注意力 + 残差连接 + LayerNorm
        attn_output, attn_weights = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # 2. 前馈网络 + 残差连接 + LayerNorm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x, attn_weights


# ==================== 6. 完整 Transformer 编码器 ====================
class TransformerEncoder(nn.Module):
    """
    多层堆叠的 Transformer 编码器
    """

    def __init__(self, vocab_size, d_model, num_heads, num_layers,
                 d_ff, max_len, dropout=0.1):
        super().__init__()

        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)

        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_len)

        # 多层编码器
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, x, mask=None):
        # 1. 词嵌入 + 缩放
        x = self.embedding(x) * math.sqrt(self.d_model)

        # 2. 位置编码
        x = self.positional_encoding(x)
        x = self.dropout(x)

        # 3. 通过所有编码器层
        attention_weights = []
        for layer in self.encoder_layers:
            x, attn = layer(x, mask)
            attention_weights.append(attn)

        return x, attention_weights


# ==================== 7. 掩码生成工具 ====================
def generate_square_subsequent_mask(seq_len):
    """
    生成解码器因果掩码（Look-ahead Mask），防止看到未来位置的 token
    返回形状 [seq_len, seq_len]，可见位置为 1，掩码位置为 0
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.float32))
    return mask


def generate_padding_mask(seq, pad_idx=0):
    """
    生成 Padding 掩码，填充位置为 0，有效位置为 1
    Args:
        seq: 输入序列 [batch, seq_len]
        pad_idx: 填充 token 的索引
    Returns:
        mask: [batch, 1, 1, seq_len]，适配注意力矩阵的广播维度
    """
    mask = (seq != pad_idx).float().unsqueeze(1).unsqueeze(2)
    return mask


# ==================== 8. 解码器层 ====================
class DecoderLayer(nn.Module):
    """
    Transformer 解码器层
    包含：掩码自注意力、交叉注意力、前馈网络，各带残差连接与层归一化
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # 掩码自注意力（解码器自身的自注意力，带因果掩码）
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        # 交叉注意力（编码器-解码器注意力，Q来自解码器，K/V来自编码器输出）
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        # 前馈网络
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        # 三层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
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
        # 1. 掩码自注意力 + 残差连接 + 层归一化
        attn_output, self_attn_weights = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # 2. 交叉注意力 + 残差连接 + 层归一化
        cross_output, cross_attn_weights = self.cross_attention(x, memory, memory, memory_mask)
        x = self.norm2(x + self.dropout(cross_output))

        # 3. 前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))

        return x, self_attn_weights, cross_attn_weights


# ==================== 9. 完整 Transformer 解码器 ====================
class TransformerDecoder(nn.Module):
    """
    多层堆叠的 Transformer 解码器
    """

    def __init__(self, vocab_size, d_model, num_heads, num_layers,
                 d_ff, max_len, dropout=0.1):
        super().__init__()

        # 目标语言词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)

        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_len)

        # 多层解码器
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        """
        Args:
            x: 目标序列索引 [batch, tgt_seq_len]
            memory: 编码器输出 [batch, src_seq_len, d_model]
            tgt_mask: 目标序列掩码
            memory_mask: 源序列掩码
        Returns:
            x: 解码器最终输出特征
            self_attn_weights_list: 每层自注意力权重列表
            cross_attn_weights_list: 每层交叉注意力权重列表
        """
        # 1. 词嵌入 + 缩放（和编码器保持一致的缩放）
        x = self.embedding(x) * math.sqrt(self.d_model)

        # 2. 位置编码
        x = self.positional_encoding(x)
        x = self.dropout(x)

        # 3. 通过所有解码器层
        self_attn_weights_list = []
        cross_attn_weights_list = []
        for layer in self.decoder_layers:
            x, self_attn, cross_attn = layer(x, memory, tgt_mask, memory_mask)
            self_attn_weights_list.append(self_attn)
            cross_attn_weights_list.append(cross_attn)

        return x, self_attn_weights_list, cross_attn_weights_list


# ==================== 10. 完整 Encoder-Decoder Transformer ====================
class Transformer(nn.Module):
    """
    完整的 Transformer 编码器-解码器架构（对应原论文标准结构）
    适用于序列到序列任务（机器翻译、文本摘要、对话生成等）
    """

    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, num_heads, num_layers,
                 d_ff, max_len, dropout=0.1, share_embedding=False):
        """
        Args:
            src_vocab_size: 源语言词表大小
            tgt_vocab_size: 目标语言词表大小
            d_model: 模型特征维度
            num_heads: 多头注意力头数
            num_layers: 编码器/解码器的层数
            d_ff: 前馈网络隐藏层维度
            max_len: 支持的最大序列长度
            dropout: Dropout 概率
            share_embedding: 是否共享源/目标词嵌入与输出投影权重（词表相同时可开启）
        """
        super().__init__()

        # 编码器
        self.encoder = TransformerEncoder(
            src_vocab_size, d_model, num_heads, num_layers,
            d_ff, max_len, dropout
        )

        # 解码器
        self.decoder = TransformerDecoder(
            tgt_vocab_size, d_model, num_heads, num_layers,
            d_ff, max_len, dropout
        )

        # 输出投影层：将解码器输出映射到目标词表空间
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

        # 权重共享（原论文中使用，减少参数量）
        if share_embedding:
            assert src_vocab_size == tgt_vocab_size, "共享嵌入要求源语言与目标语言词表大小一致"
            # 共享编码器与解码器的词嵌入
            self.encoder.embedding.weight = self.decoder.embedding.weight
            # 共享解码器词嵌入与输出投影层权重
            self.output_proj.weight = self.decoder.embedding.weight

        self.d_model = d_model

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        """
        Args:
            src: 源序列索引 [batch, src_seq_len]
            tgt: 目标序列索引 [batch, tgt_seq_len]（训练时为右移的目标序列）
            src_mask: 源序列 Padding 掩码
            tgt_mask: 目标序列 因果+Padding 掩码
            memory_mask: 交叉注意力掩码（默认与 src_mask 一致）
        Returns:
            logits: 输出词表logits [batch, tgt_seq_len, tgt_vocab_size]
            enc_attn_weights: 编码器各层自注意力权重
            dec_self_attn_weights: 解码器各层自注意力权重
            dec_cross_attn_weights: 解码器各层交叉注意力权重
        """
        # 编码器前向传播，得到语义记忆
        memory, enc_attn_weights = self.encoder(src, src_mask)

        # 解码器前向传播
        # 交叉注意力默认使用源序列的掩码
        if memory_mask is None:
            memory_mask = src_mask
        dec_output, dec_self_attn_weights, dec_cross_attn_weights = self.decoder(
            tgt, memory, tgt_mask, memory_mask
        )

        # 映射到词表空间得到logits
        logits = self.output_proj(dec_output)

        return logits, enc_attn_weights, dec_self_attn_weights, dec_cross_attn_weights


# ==================== 11. 编码器分类模型（保留原有功能） ====================
class TransformerClassifier(nn.Module):
    """
    基于编码器的 Transformer 分类模型（类似 BERT 风格）
    """

    def __init__(self, vocab_size, d_model, num_heads, num_layers,
                 d_ff, max_len, num_classes, dropout=0.1):
        super().__init__()

        # Transformer 编码器
        self.encoder = TransformerEncoder(
            vocab_size, d_model, num_heads, num_layers,
            d_ff, max_len, dropout
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x, mask=None):
        # 编码
        encoded, attention_weights = self.encoder(x, mask)

        # 取 第一个 token（类似  CLS）用于分类
        cls_output = encoded[:, 0, :]

        # 分类
        logits = self.classifier(cls_output)

        return logits, attention_weights


# ==================== 12. 使用示例 ====================
if __name__ == "__main__":
    # ---------- 1. 完整 Encoder-Decoder Transformer 测试 ----------
    print("=== 完整 Encoder-Decoder Transformer 测试 ===")
    # 超参数
    config = {
        'src_vocab_size': 10000,   # 源语言词表
        'tgt_vocab_size': 12000,   # 目标语言词表
        'd_model': 512,
        'num_heads': 8,
        'num_layers': 6,
        'd_ff': 2048,
        'max_len': 128,
        'dropout': 0.1,
        'share_embedding': False
    }

    # 创建模型
    model = Transformer(**config)

    # 模拟输入
    batch_size = 32
    src_seq_len = 50   # 源序列长度
    tgt_seq_len = 60   # 目标序列长度

    src_ids = torch.randint(0, config['src_vocab_size'], (batch_size, src_seq_len))
    tgt_ids = torch.randint(0, config['tgt_vocab_size'], (batch_size, tgt_seq_len))

    # 生成掩码
    src_pad_mask = generate_padding_mask(src_ids)                # 源序列padding掩码
    tgt_pad_mask = generate_padding_mask(tgt_ids)                # 目标序列padding掩码
    tgt_subseq_mask = generate_square_subsequent_mask(tgt_seq_len)  # 因果掩码
    tgt_mask = tgt_pad_mask * tgt_subseq_mask                    # 合并掩码

    # 前向传播
    logits, enc_attn, dec_self_attn, dec_cross_attn = model(
        src_ids, tgt_ids,
        src_mask=src_pad_mask,
        tgt_mask=tgt_mask
    )

    # 打印形状
    print(f"源序列形状: {src_ids.shape}")                     # [32, 50]
    print(f"目标序列形状: {tgt_ids.shape}")                   # [32, 60]
    print(f"输出logits形状: {logits.shape}")                  # [32, 60, 12000]
    print(f"编码器注意力层数: {len(enc_attn)}")               # 6
    print(f"编码器单层注意力形状: {enc_attn[0].shape}")       # [32, 8, 50, 50]
    print(f"解码器自注意力层数: {len(dec_self_attn)}")         # 6
    print(f"解码器自注意力单层形状: {dec_self_attn[0].shape}") # [32, 8, 60, 60]
    print(f"解码器交叉注意力层数: {len(dec_cross_attn)}")       # 6
    print(f"解码器交叉注意力单层形状: {dec_cross_attn[0].shape}") # [32, 8, 60, 50]

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # ---------- 2. 编码器分类模型测试 ----------
    print("\n=== 编码器分类模型测试 ===")
    cls_config = {
        'vocab_size': 10000,
        'd_model': 512,
        'num_heads': 8,
        'num_layers': 6,
        'd_ff': 2048,
        'max_len': 128,
        'num_classes': 10,
        'dropout': 0.1
    }
    cls_model = TransformerClassifier(**cls_config)
    input_ids = torch.randint(0, cls_config['vocab_size'], (batch_size, src_seq_len))
    logits_cls, attn_cls = cls_model(input_ids)
    print(f"输入形状: {input_ids.shape}")
    print(f"分类输出形状: {logits_cls.shape}")