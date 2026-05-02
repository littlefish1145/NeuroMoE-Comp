import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from .config import MoEModelConfig


class ExpertFFN(nn.Module):
    def __init__(self, config: MoEModelConfig):
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=config.use_bias)
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=config.use_bias)
        self.w3 = nn.Linear(config.d_model, config.d_ff, bias=config.use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class NoisyTopKRouter(nn.Module):
    def __init__(self, config: MoEModelConfig):
        super().__init__()
        self.top_k = config.top_k
        self.n_experts = config.n_experts
        self.noise_epsilon = config.router_noise
        self.linear = nn.Linear(config.d_model, config.n_experts, bias=False)

    def forward(self, x: torch.Tensor, training: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (..., d_model)
        router_logits = self.linear(x)

        if training and self.noise_epsilon > 0:
            noise = torch.randn_like(router_logits) * self.noise_epsilon
            router_logits = router_logits + noise

        probabilities = F.softmax(router_logits, dim=-1)
        top_k_values, top_k_indices = torch.topk(probabilities, self.top_k, dim=-1)

        # Normalize top-k values to sum to 1
        top_k_values = top_k_values / (top_k_values.sum(dim=-1, keepdim=True) + 1e-9)

        return top_k_values, top_k_indices


class SparseMoELayer(nn.Module):
    def __init__(self, config: MoEModelConfig):
        super().__init__()
        self.config = config
        self.router = NoisyTopKRouter(config)
        self.experts = nn.ModuleList([ExpertFFN(config) for _ in range(config.n_experts)])

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)
        
        top_k_weights, top_k_indices = self.router(x_flat, training=training)
        
        final_output = torch.zeros_like(x_flat)
        
        for k in range(self.config.top_k):
            indices_k = top_k_indices[:, k]
            weights_k = top_k_weights[:, k]
            
            unique_experts = indices_k.unique()
            
            for expert_id in unique_experts.tolist():
                token_mask = (indices_k == expert_id)
                token_positions = torch.nonzero(token_mask, as_tuple=False).squeeze(-1)
                
                expert_input = x_flat[token_positions]
                expert_output = self.experts[expert_id](expert_input)
                
                weights = weights_k[token_positions].unsqueeze(-1)
                final_output.index_add_(0, token_positions, expert_output * weights)
                
        return final_output.view(batch_size, seq_len, d_model)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len, dtype=inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MultiHeadAttention(nn.Module):
    def __init__(self, config: MoEModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model

        self.q_proj = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=config.use_bias)
        self.k_proj = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=config.use_bias)
        self.v_proj = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=config.use_bias)
        self.o_proj = nn.Linear(config.n_heads * config.head_dim, config.d_model, bias=config.use_bias)

        self.rotary_emb = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, past_kv: Tuple[torch.Tensor, torch.Tensor] = None) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            total_len = past_k.shape[2] + seq_len
            cos, sin = self.rotary_emb(x, total_len)
            cos, sin = cos[-seq_len:], sin[-seq_len:]
        else:
            cos, sin = self.rotary_emb(x, seq_len)
        
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = attn_weights + mask[:, :, :seq_len, :k.shape[2]]
        attn_weights = F.softmax(attn_weights, dim=-1)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        attn_output = self.o_proj(attn_output)

        return attn_output, present_kv


class MoETransformerBlock(nn.Module):
    def __init__(self, config: MoEModelConfig):
        super().__init__()
        self.attn = MultiHeadAttention(config)
        self.config = config
        
        if config.use_moe:
            self.moe = SparseMoELayer(config)
        else:
            self.moe = ExpertFFN(config)
            
        self.attn_norm = nn.LayerNorm(config.d_model)
        self.moe_norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, past_kv: Tuple[torch.Tensor, torch.Tensor] = None, training: bool = True) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_in = self.attn_norm(x)
        attn_out, present_kv = self.attn(attn_in, mask, past_kv)
        x = x + self.dropout(attn_out)

        moe_in = self.moe_norm(x)
        if self.config.use_moe:
            moe_out = self.moe(moe_in, training=training)
        else:
            moe_out = self.moe(moe_in)
            
        x = x + self.dropout(moe_out)

        return x, present_kv
