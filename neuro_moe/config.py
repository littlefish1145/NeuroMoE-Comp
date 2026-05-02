from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MoEModelConfig:
    layers: int = 8
    d_model: int = 256
    n_heads: int = 8
    head_dim: int = 32
    n_experts: int = 8
    top_k: int = 2
    expert_ffn_dim: int = 512
    vocab_size: int = 256
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    dropout: float = 0.15
    router_noise: float = 0.15
    use_bias: bool = False
    use_moe: bool = True

    @property
    def d_ff(self) -> int:
        return self.expert_ffn_dim

    @property
    def total_params_estimate(self) -> int:
        attn_params = self.layers * 4 * (self.d_model * self.d_model)
        if self.use_moe:
            expert_params = self.n_experts * self.layers * 3 * (self.d_model * self.d_ff)
            router_params = self.layers * (self.d_model * self.n_experts)
        else:
            expert_params = self.layers * 3 * (self.d_model * self.d_ff)
            router_params = 0
            
        norm_params = self.layers * 4 * self.d_model
        embedding_params = 2 * self.vocab_size * self.d_model

        total = attn_params + expert_params + router_params + norm_params + embedding_params
        return total // 4

    @property
    def active_params_estimate(self) -> int:
        if self.use_moe:
            return self.total_params_estimate * self.top_k // self.n_experts
        return self.total_params_estimate


@dataclass
class TrainingConfig:
    learning_rate: float = 5e-5
    weight_decay: float = 0.2
    warmup_steps: int = 500
    max_steps: int = 200000
    batch_size: int = 64
    seq_len: int = 64
    gradient_clip: float = 1.0
    stage1_steps: int = 500
    stage2_steps: int = 4000
    stage3_bootstrap_interval: int = 10000
    stage3_confidence_threshold: float = 0.8
    checkpoint_interval: int = 1000
    log_interval: int = 100
    device: str = "cpu"
    mixed_precision: bool = False
    gradient_accumulation_steps: int = 2
    num_workers: int = 0
    pin_memory: bool = False


@dataclass
class CompressionConfig:
    context_window: int = 512
    rans_precision_bits: int = 16
    stream_chunk_size: int = 512
