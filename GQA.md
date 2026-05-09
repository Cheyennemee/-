# GQA



``

```
import torch
from torch import nn
from xxx import RoPEEmbedding  # 假设的RoPE模块


class GroupedQueryAttention(nn.Module):
    """
    分组查询注意力机制 (Grouped Query Attention, GQA)

    GQA 是多头注意力(MHA)和多人查询注意力(MQA)的折中方案：
    - MHA: 每个query都有自己的key和value头，计算量大但效果好
    - MQA: 所有query共享一组key和value，计算量小但效果稍差
    - GQA: 将query头分成多组，每组内共享key和value，平衡效果和效率

    例如：num_heads=8, num_groups=2, 则每组有4个query头共享一对K/V
    """

    def __init__(self, hidden_dim, num_heads, num_groups, max_seq_len, dropout=0.0):
        """
        初始化 GQA 模块

        Args:
            hidden_dim: 隐藏层维度，即输入和输出的特征维度
            num_heads: 注意力头的总数
            num_groups: KV头的组数，必须能整除 num_heads
            max_seq_len: 最大序列长度，用于RoPE位置编码
            dropout: 注意力权重的dropout比率
        """
        super().__init__()

        # 维度检查，确保配置正确
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        assert num_heads % num_groups == 0, "num_heads must be divisible by num_groups"

        # 保存配置参数
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_groups = num_groups

        # 计算每个头的维度
        self.head_dim = hidden_dim // num_heads

        # 每组内query头的数量（每个KV头需要服务多少个Q头）
        self.num_q_per_kv = num_heads // num_groups

        # 缩放因子，避免点积结果过大导致softmax梯度消失
        self.scale = self.head_dim ** -0.5

        # 线性投影层
        # Q: 投影到完整的多头维度 (hidden_dim -> hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)

        # K: 投影到组数 * 头维度，只生成 num_groups 个K头
        self.k_proj = nn.Linear(hidden_dim, self.head_dim * num_groups)

        # V: 投影到组数 * 头维度，只生成 num_groups 个V头
        self.v_proj = nn.Linear(hidden_dim, self.head_dim * num_groups)

        # 输出投影层
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)

        # Dropout层，用于注意力权重的正则化
        self.dropout = nn.Dropout(dropout)

        # 旋转位置编码 (Rotary Position Embedding)
        # 为每个位置提供相对位置信息
        self.rope = RoPEEmbedding(self.head_dim, max_seq_len)

    def forward(self, x, mask=None):
        """
        前向传播

        Args:
            x: 输入张量，形状为 (batch_size, seq_len, hidden_dim)
            mask: 注意力掩码，形状为 (batch_size, 1, seq_len, seq_len) 或 (seq_len, seq_len)
                  值为0的位置会被掩码，值为1的位置正常计算

        Returns:
            output: 输出张量，形状为 (batch_size, seq_len, hidden_dim)
            attn_scores: 注意力权重，形状为 (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape

        # ==================== 1. 线性投影 ====================
        # 将输入投影到Q、K、V空间

        # Q: (batch, seq_len, hidden_dim) -> (batch, seq_len, num_heads, head_dim)
        # 然后转置为 (batch, num_heads, seq_len, head_dim) 方便计算
        Q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # K: 只生成 num_groups 个KV头
        # (batch, seq_len, hidden_dim) -> (batch, seq_len, num_groups, head_dim)
        # 转置为 (batch, num_groups, seq_len, head_dim)
        K = self.k_proj(x).view(batch_size, seq_len, self.num_groups, self.head_dim).transpose(1, 2)

        # V: 同样只生成 num_groups 个KV头
        V = self.v_proj(x).view(batch_size, seq_len, self.num_groups, self.head_dim).transpose(1, 2)

        # ==================== 2. GQA核心操作：复制KV头 ====================
        # 将每组KV头复制 num_q_per_kv 次，使其与Q的头数匹配
        # 例如：num_heads=8, num_groups=2, num_q_per_kv=4
        # K 从 (batch, 2, seq, head_dim) -> (batch, 8, seq, head_dim)
        # 这样每组内的4个Q头共享同一个KV头

        # repeat_interleave: 在指定维度上重复每个元素
        # dim=1 表示在头的维度上复制
        K = K.repeat_interleave(self.num_q_per_kv, dim=1)  # 修复：拼写错误
        V = V.repeat_interleave(self.num_q_per_kv, dim=1)

        # ==================== 3. 应用旋转位置编码 ====================
        # RoPE 给每个位置的token添加相对位置信息
        # 保持形状不变: (batch, num_heads, seq_len, head_dim)
        Q = self.rope(Q)
        K = self.rope(K)

        # ==================== 4. 计算注意力分数 ====================
        # 计算 Q 和 K 的点积，得到注意力分数
        # Q: (batch, num_heads, seq_len, head_dim)
        # K: (batch, num_heads, seq_len, head_dim)
        # Q @ K^T: (batch, num_heads, seq_len, seq_len)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # ==================== 5. 应用掩码 ====================
        # 掩码处理：将需要遮蔽的位置设为负无穷，这样softmax后权重接近0
        # 修复：判断 mask 是否为 None，而不是直接 if mask
        if mask is not None:
            # 假设 mask 中 0 表示需要遮蔽，1 表示保留
            # masked_fill: 将 mask==0 的位置填充为 -inf
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        # ==================== 6. Softmax 和 Dropout ====================
        # 在最后一个维度（序列长度维度）上做softmax，使权重和为1
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # 应用dropout防止过拟合
        # 修复：使用 self.dropout 而不是 self.dropout_attn
        attn_weights = self.dropout(attn_weights)

        # ==================== 7. 计算输出 ====================
        # 注意力权重与 V 相乘，得到加权后的表示
        # attn_weights: (batch, num_heads, seq_len, seq_len)
        # V: (batch, num_heads, seq_len, head_dim)
        # 结果: (batch, num_heads, seq_len, head_dim)
        output = torch.matmul(attn_weights, V)

        # 转换回原始维度格式
        # (batch, num_heads, seq_len, head_dim) -> (batch, seq_len, num_heads, head_dim)
        output = output.transpose(1, 2).contiguous()

        # 合并多头维度: (batch, seq_len, num_heads * head_dim) = (batch, seq_len, hidden_dim)
        output = output.reshape(batch_size, seq_len, self.hidden_dim)

        # 最终线性投影：将多头表示映射回 hidden_dim
        output = self.o_proj(output)

        # 返回输出和注意力权重（注意力权重可用于可视化或分析）
        return output, attn_weights


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 配置参数
    hidden_dim = 512  # 模型维度
    num_heads = 8  # 8个查询头
    num_groups = 2  # 2个KV组，每组服务4个查询头
    max_seq_len = 128  # 最大序列长度
    batch_size = 2  # 批次大小
    seq_len = 10  # 当前序列长度

    # 创建模型
    model = GroupedQueryAttention(hidden_dim, num_heads, num_groups, max_seq_len)

    # 创建随机输入
    x = torch.randn(batch_size, seq_len, hidden_dim)

    # 可选：创建因果掩码（防止看到未来信息）
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)

    # 前向传播
    output, attn_weights = model(x, mask=causal_mask)

    print(f"输入形状: {x.shape}")  # [2, 10, 512]
    print(f"输出形状: {output.shape}")  # [2, 10, 512]
    print(f"注意力权重形状: {attn_weights.shape}")  # [2, 8, 10, 10]

    # 验证KV cache节省效果
    kv_cache_size_mha = 2 * num_heads  # MHA: 2*8=16
    kv_cache_size_mqa = 2 * 1  # MQA: 2*1=2
    kv_cache_size_gqa = 2 * num_groups  # GQA: 2*2=4
    print(f"\nKV Cache 大小对比 (每token):")
    print(f"  MHA: {kv_cache_size_mha} 个向量")
    print(f"  GQA: {kv_cache_size_gqa} 个向量 (节省 {kv_cache_size_mha - kv_cache_size_gqa})")
    print(f"  MQA: {kv_cache_size_mqa} 个向量 (节省 {kv_cache_size_mha - kv_cache_size_mqa})")
    print(f"  GQA 在效果和效率间取得了平衡")
```

## 补充说明：GQA 的三种变体对比

python

```
# 1. 多头注意力 (MHA) - 标准方案
class MultiHeadAttention(nn.Module):
    def forward(self, x):
        Q = q_proj(x).view(B, L, H, D)  # (B, L, 8, 64)
        K = k_proj(x).view(B, L, H, D)  # (B, L, 8, 64)
        V = v_proj(x).view(B, L, H, D)  # (B, L, 8, 64)
        # 不需要复制操作

# 2. 多查询注意力 (MQA) - 极致效率
class MultiQueryAttention(nn.Module):
    def forward(self, x):
        Q = q_proj(x).view(B, L, H, D)  # (B, L, 8, 64)
        K = k_proj(x).view(B, L, 1, D)  # (B, L, 1, 64)
        V = v_proj(x).view(B, L, 1, D)  # (B, L, 1, 64)
        K = K.expand(-1, -1, H, -1)     # 复制到8个头
        V = V.expand(-1, -1, H, -1)

# 3. 分组查询注意力 (GQA) - 本文实现
class GroupedQueryAttention(nn.Module):
    def forward(self, x):
        Q = q_proj(x).view(B, L, H, D)          # (B, L, 8, 64)
        K = k_proj(x).view(B, L, G, D)          # (B, L, 2, 64)
        V = v_proj(x).view(B, L, G, D)          # (B, L, 2, 64)
        K = K.repeat_interleave(H//G, dim=2)    # 复制到8个头
        V = V.repeat_interleave(H//G, dim=2)
```



## 关键设计决策解释

1. **为什么K/V只投影到 num_groups 维度？**
   - 节省参数量：从 `hidden_dim * hidden_dim` 降到 `hidden_dim * (head_dim * num_groups)`
   - 减少KV cache：推理时只需缓存 num_groups 组K/V
2. **为什么使用 repeat_interleave 而不是 expand？**
   - `repeat_interleave` 会复制内存，适合训练
   - `expand` 不复制内存，适合推理（需要小心梯度）
3. **为什么 Q 要保持完整数量？**
   - 保持模型的表达能力
   - 每组内的不同Q头可以关注不同特征，虽然共享KV
4. **为什么 RoPE 在复制之后应用？**
   - 保证每个头都有独立的位置编码
   - 如果先应用RoPE再复制，会导致所有头共享相同位置编码



# 如何牢记并手撕 GQA 代码 - 面试通关指南

## 一、理解本质：GQA 就是 MHA 的"省内存版"

### 核心记忆框架（面试时在脑中快速构建）

```
MHA（标准多头注意力）:
Q: [B, H, L, D]  ← H个头
K: [B, H, L, D]  ← H个头  
V: [B, H, L, D]  ← H个头

GQA（分组查询注意力）:
Q: [B, H, L, D]  ← H个头（不变）
K: [B, G, L, D]  ← G个头（G < H）
V: [B, G, L, D]  ← G个头

核心操作：K和V需要复制 H/G 次来匹配Q
```

## 二、三步记忆法：投影 → 复制 → 计算

### 口诀："先投影，后复制，再加RoPE"

```python
# 面试时按这个模板写，保证不漏步骤
class GroupedQueryAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_groups):
        super().__init__()
        # 【记忆点1】维度检查和计算
        assert hidden_dim % num_heads == 0
        assert num_heads % num_groups == 0
        
        self.head_dim = hidden_dim // num_heads
        self.num_q_per_kv = num_heads // num_groups  # 关键：每组几个Q
        
        # 【记忆点2】三个投影（Q全投影，KV只投影到groups）
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)  # Q: 全尺寸
        self.k_proj = nn.Linear(hidden_dim, self.head_dim * num_groups)  # K: groups个
        self.v_proj = nn.Linear(hidden_dim, self.head_dim * num_groups)  # V: groups个
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, x, mask=None):
        B, L, _ = x.shape
        H, G = self.num_heads, self.num_groups
        
        # 【记忆点3】投影并reshape（记住transpose）
        Q = self.q_proj(x).view(B, L, H, -1).transpose(1, 2)
        K = self.k_proj(x).view(B, L, G, -1).transpose(1, 2)
        V = self.v_proj(x).view(B, L, G, -1).transpose(1, 2)
        
        # 【记忆点4】GQA核心：复制KV（告诉面试官这里节省内存）
        K = K.repeat_interleave(H // G, dim=1)
        V = V.repeat_interleave(H // G, dim=1)
        
        # 【记忆点5】标准注意力计算
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        
        # 【记忆点6】输出
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(out)
```

## 三、手绘记忆图（面试前在草稿纸上画）

```
输入 x [B, L, D]
    ↓
┌─────────────────────────────┐
│  Q_proj: D → D              │
│  K_proj: D → G*(D/H)        │  ← G = groups数量
│  V_proj: D → G*(D/H)        │
└─────────────────────────────┘
    ↓
Q: [B, H, L, D/H]
K: [B, G, L, D/H]
V: [B, G, L, D/H]
    ↓
【复制】K和V在head维度重复 H/G 次
    ↓
K': [B, H, L, D/H]
V': [B, H, L, D/H]  ← 现在和Q维度一致
    ↓
标准Attention计算
    ↓
输出 [B, L, D]
```

## 四、对比记忆法（面试时解释为什么用GQA）

```python
# 三种变体对比（用数字举例）
hidden_dim=512, heads=8, head_dim=64

# 1. MHA (标准)
Q = Linear(512→512)  # 参数量: 512*512
K = Linear(512→512)  # 参数量: 512*512
V = Linear(512→512)  # 参数量: 512*512
# KV cache: 2*8=16 个向量/token

# 2. MQA (极致压缩)
Q = Linear(512→512)  # 参数量: 512*512
K = Linear(512→64)   # 参数量: 512*64  ← 小10倍
V = Linear(512→64)   # 参数量: 512*64
# KV cache: 2*1=2 个向量/token

# 3. GQA (折中) ← 面试手撕这个
Q = Linear(512→512)   # 参数量: 512*512
K = Linear(512→128)   # 参数量: 512*128 (groups=2)
V = Linear(512→128)
# KV cache: 2*2=4 个向量/token
```

## 五、面试应答模板

### 当面试官让你手撕GQA时，这样说：

1. **先说定义**："GQA是MHA和MQA的折中，把Q头分成K组，每组共享一对KV"

2. **边写边解释**：
   ```python
   # 我现在写一个完整的GQA实现
   
   # 第一步：参数验证（保证整除）
   assert num_heads % num_groups == 0
   head_dim = hidden_dim // num_heads
   q_per_kv = num_heads // num_groups
   
   # 第二步：投影层（Q全投影，KV只投影到groups）
   self.q_proj = nn.Linear(hidden_dim, hidden_dim)
   self.k_proj = nn.Linear(hidden_dim, head_dim * num_groups)  # 关键：节省参数
   self.v_proj = nn.Linear(hidden_dim, head_dim * num_groups)
   
   # 第三步：前向传播
   # 投影并reshape
   Q = q_proj(x).view(B, L, H, D).transpose(1,2)
   K = k_proj(x).view(B, L, G, D).transpose(1,2)
   V = v_proj(x).view(B, L, G, D).transpose(1,2)
   
   # 核心操作：复制KV匹配Q的头数
   K = K.repeat_interleave(q_per_kv, dim=1)
   V = V.repeat_interleave(q_per_kv, dim=1)
   
   # 后续就是标准注意力...
   ```

3. **主动提优化**："这里可以用repeat_interleave而不是expand，因为..."

4. **说明复杂度**："时间复杂度O(L²H)，空间复杂度O(L²H)，但KV cache减少到原来的G/H"

## 六、背诵顺口溜

```
GQA 实现并不难，牢记三步在心间：
投影 Q 头全保留，K V 只投影几组。
复制 KV 匹配 Q，一个 group 服务多个头。
标准注意力跟上算，输出投影就完事。
参数量省效果好，面试手撕不慌张。
```

## 七、常见错误 checklist（面试前默念）

```
□ 拼写：repeat_interleave 不是 reapet_interleave
□ 维度：K/V 投影到 head_dim * num_groups，不是 hidden_dim
□ 判断：mask is not None 不是 if mask
□ 除法：确保 num_heads % num_groups == 0
□ transpose：K.transpose(-2, -1) 不是 -1, -2
```

## 八、极简版（5分钟能写完的版本）

```python
class GQA(nn.Module):
    def __init__(self, dim, heads, groups):
        super().__init__()
        assert heads % groups == 0
        self.heads = heads
        self.groups = groups
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, self.head_dim * groups)
        self.v = nn.Linear(dim, self.head_dim * groups)
        self.o = nn.Linear(dim, dim)
        
    def forward(self, x, mask=None):
        B, L, _ = x.shape
        q = self.q(x).view(B, L, self.heads, -1).transpose(1,2)
        k = self.k(x).view(B, L, self.groups, -1).transpose(1,2)
        v = self.v(x).view(B, L, self.groups, -1).transpose(1,2)
        
        # 核心：复制 KV
        k = k.repeat_interleave(self.heads // self.groups, dim=1)
        v = v.repeat_interleave(self.heads // self.groups, dim=1)
        
        # 注意力计算
        attn = (q @ k.transpose(-2,-1)) * self.scale
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v).transpose(1,2).reshape(B, L, -1)
        return self.o(out)
```

## 九、实战技巧

### 1. 用具体数字帮助记忆
```python
# 记住一个例子
dim=512, heads=8, groups=2
head_dim=64
q_per_kv=4  # 每个KV服务4个Q

# K投影输出: 64*2=128维
# 复制后: 从2个头变成8个头
```

### 2. 面试时先说框架再填细节
```
我说一下GQA的总体结构：
1. __init__: 定义投影层（Q全、KV分组）
2. forward: 
   a) 投影并reshape
   b) 复制KV
   c) 标准attention
   d) 输出投影
现在我开始写具体代码...
```

### 3. 主动展示理解深度
- "相比MHA，GQA减少了KV cache 75%"
- "LLaMA2使用了GQA来加速推理"
- "repeat_interleave会让梯度正确传播"

## 十、每周复习计划

- **第1天**：手写完整版（15分钟）
- **第2天**：闭卷写极简版（5分钟）
- **第3天**：口头解释并画图（10分钟）
- **第4天**：加入mask和dropout（10分钟）
- **第5天**：对比MHA/MQA/GQA差异（10分钟）
- **周末**：模拟面试，边写边说（20分钟）

**关键**：面试前一周每天写一遍，形成肌肉记忆！

祝面试顺利！记住核心就是"投影、复制、计算"三步，一定能手撕成功！💪