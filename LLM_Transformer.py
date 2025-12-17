# # ---------------------------------------------------------------
# Decoder-only GPT
# 输入一串 token，模型输出每个位置“下一个 token 的概率分布”
# # ---------------------------------------------------------------

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# # ---------------------------------------------------------------
# B	Batch size（批次大小）
# H	Number of attention heads（注意力头数）
# T	Sequence length（序列长度，即已生成/缓存的 token 数）
# Hd Head dimension（每个注意力头的维度，通常 = d_model // nhead）
# # ---------------------------------------------------------------
KV = Tuple[torch.Tensor, torch.Tensor]  # (k, v), each: (B, H, T, Hd)
KVCache = List[Optional[KV]]            # per-layer cache

# 生成一个因果注意力掩码（causal attention mask），用于确保在自回归语言模型（如 GPT）中，
# 每个 query 只能关注它“之前”或“当前”的 key/value，而不能看到“未来的” token
def _make_causal_mask(q_len: int, kv_len: int, device: torch.device) -> torch.Tensor:
    """
    Returns bool mask with shape (1, 1, q_len, kv_len)
    True means "masked out".
    For prefill (q_len == kv_len), it's upper triangular.
    For decode step (q_len == 1), it masks future positions (none in kv_len),
    so it becomes all False.
    """
    # positions: query indices [0..q_len-1] attend to key indices [0..kv_len-1]
    # allow attention when key_index <= (kv_len - q_len + query_index)
    # easiest: build full upper-tri mask for (q_len, kv_len) when q_len==kv_len
    if q_len == 1:
        return torch.zeros((1, 1, 1, kv_len), dtype=torch.bool, device=device)

    # general causal mask: block attending to "future keys" relative to query position
    # We assume queries correspond to last q_len tokens of the kv sequence (prefill case).
    # For prefill, q_len == kv_len.
    mask = torch.triu(torch.ones((q_len, kv_len), dtype=torch.bool, device=device), diagonal=1)
    return mask.view(1, 1, q_len, kv_len)

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # explicit projections (clean and stable)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,                 # (B, T, D)
        past_kv: Optional[KV] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KV]]:
        B, T, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        device = x.device

        # project to q,k,v then reshape to (B,H,T,Hd)
        q = self.q_proj(x).view(B, T, H, Hd).transpose(1, 2)  # (B,H,T,Hd)
        k = self.k_proj(x).view(B, T, H, Hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, Hd).transpose(1, 2)

        # append cache
        if past_kv is not None:
            past_k, past_v = past_kv  # (B,H,Tpast,Hd)
            k = torch.cat([past_k, k], dim=2)  # (B,H,Tpast+T,Hd)
            v = torch.cat([past_v, v], dim=2)

        kv_len = k.size(2)
        q_len = q.size(2)  # == T

        # causal mask (bool) -> apply to scores
        attn_mask = _make_causal_mask(q_len=q_len, kv_len=kv_len, device=device)  # (1,1,q,kv)

        # scaled dot product attention
        # scores: (B,H,q,kv)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (Hd ** 0.5)
        scores = scores.masked_fill(attn_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        y = torch.matmul(attn, v)  # (B,H,q,Hd)
        y = y.transpose(1, 2).contiguous().view(B, q_len, D)  # (B,q,D)

        y = self.resid_drop(self.out_proj(y))

        present = (k, v) if use_cache else None
        return y, present
    
class MLP(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    
class GPTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_hidden: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, mlp_hidden, dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KV] = None,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[KV]]:
        # Pre-LN transformer
        a, present = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + a
        m = self.mlp(self.ln2(x))
        x = x + m
        return x, present

# 网络参数配置
@dataclass
class GPTConfig:
    vocab_size: int = 8192      # 8192 表示 tokenizer 将文本映射到 0~8191 的整数 ID
    max_seq_len: int = 1024     # 模型一次最多能处理多少个 token
    n_layers: int = 4
    n_heads: int = 4
    d_model: int = 256
    mlp_hidden: int = 1024
    dropout: float = 0.0  # benchmark 时建议 0.0
    tie_weights: bool = True


class MiniGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            GPTBlock(cfg.d_model, cfg.n_heads, cfg.mlp_hidden, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,                 # (B,T)
        past_key_values: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        B, T = input_ids.shape
        device = input_ids.device

        if past_key_values is None:
            past_key_values = [None] * len(self.blocks)

        # compute position ids with cache length
        past_len = 0
        if past_key_values[0] is not None:
            past_len = past_key_values[0][0].size(2)  # cached K length

        pos = torch.arange(past_len, past_len + T, device=device).unsqueeze(0)  # (1,T)

        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = self.drop(x)

        presents: Optional[KVCache] = [] if use_cache else None

        for i, blk in enumerate(self.blocks):
            x, present = blk(x, past_kv=past_key_values[i], use_cache=use_cache)
            if use_cache:
                assert presents is not None
                presents.append(present)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B,T,V)
        return logits, presents

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, KVCache]:
        """
        Prefill: run prompt tokens once, return last-token logits and kv cache.
        """
        logits, cache = self.forward(input_ids, past_key_values=None, use_cache=True)
        assert cache is not None
        last_logits = logits[:, -1, :]  # (B,V)
        return last_logits, cache

    @torch.no_grad()
    def decode_step(self, next_token: torch.Tensor, cache: KVCache) -> Tuple[torch.Tensor, KVCache]:
        """
        Decode one token step with cache.
        next_token: (B,1) int64
        """
        logits, new_cache = self.forward(next_token, past_key_values=cache, use_cache=True)
        assert new_cache is not None
        step_logits = logits[:, -1, :]  # (B,V)
        return step_logits, new_cache

if __name__ == "__main__":
    # quick sanity
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = GPTConfig(vocab_size=10000, max_seq_len=512, n_layers=3, n_heads=4, d_model=256, mlp_hidden=1024, dropout=0.0)
    model = MiniGPT(cfg).to(device).eval()

    B, T = 2, 16
    prompt = torch.randint(0, cfg.vocab_size, (B, T), device=device)

    with torch.inference_mode():
        last_logits, cache = model.prefill(prompt)
        print("prefill last_logits:", last_logits.shape, "layers:", len(cache))

        next_tok = torch.randint(0, cfg.vocab_size, (B, 1), device=device)
        step_logits, cache = model.decode_step(next_tok, cache)
        print("decode step_logits:", step_logits.shape)