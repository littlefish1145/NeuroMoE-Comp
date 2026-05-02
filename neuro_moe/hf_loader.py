import torch
import os
import json
from pathlib import Path
from typing import Optional, Tuple

try:
    from transformers import AutoModelForCausalLM, AutoConfig
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from .model import MoEContextModel
from .config import MoEModelConfig
from .tokenizer import ByteTokenizer


def load_from_hf_model(model_path: str, device: str = "cpu") -> Tuple:
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library is required to load HuggingFace models. Install with: pip install transformers")

    config = AutoConfig.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = ByteTokenizer()

    model = model.to(device)
    model.eval()

    return model, tokenizer, config


def load_from_checkpoint(checkpoint_path: str, device: str = "cpu") -> MoEContextModel:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]

    config = MoEModelConfig()
    if "config" in checkpoint:
        cfg = checkpoint["config"]
        config = MoEModelConfig(
            layers=cfg.get("layers", 8),
            d_model=cfg.get("d_model", 384),
            n_heads=cfg.get("n_heads", 8),
            head_dim=cfg.get("head_dim", 48),
            n_experts=cfg.get("n_experts", 32),
            top_k=cfg.get("top_k", 2),
            expert_ffn_dim=cfg.get("expert_ffn_dim", 512),
        )

    model = MoEContextModel(config).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    return model


def convert_checkpoint_to_hf(
    checkpoint_path: str,
    output_path: str,
    config_override: Optional[dict] = None
):
    from safetensors.torch import save_file

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_state_dict"]

    os.makedirs(output_path, exist_ok=True)

    hf_state_dict = {}
    hf_state_dict["model.embed_tokens.weight"] = state_dict["embedding.weight"]

    for layer_idx in range(8):
        prefix = f"layers.{layer_idx}"

        hf_state_dict[f"model.layers.{layer_idx}.self_attn.q_proj.weight"] = state_dict[f"{prefix}.attn.q_proj.weight"]
        hf_state_dict[f"model.layers.{layer_idx}.self_attn.k_proj.weight"] = state_dict[f"{prefix}.attn.k_proj.weight"]
        hf_state_dict[f"model.layers.{layer_idx}.self_attn.v_proj.weight"] = state_dict[f"{prefix}.attn.v_proj.weight"]
        hf_state_dict[f"model.layers.{layer_idx}.self_attn.o_proj.weight"] = state_dict[f"{prefix}.attn.o_proj.weight"]

        hf_state_dict[f"model.layers.{layer_idx}.block_sparse.moe.router.layer.weight"] = state_dict[f"{prefix}.moe.router.linear.weight"]

        for expert_idx in range(8):
            expert_prefix = f"{prefix}.moe.experts.{expert_idx}"
            moe_prefix = f"model.layers.{layer_idx}.block_sparse.moe.experts"

            hf_state_dict[f"{moe_prefix}.{expert_idx}.w1.weight"] = state_dict[f"{expert_prefix}.w1.weight"]
            hf_state_dict[f"{moe_prefix}.{expert_idx}.w3.weight"] = state_dict[f"{expert_prefix}.w3.weight"]
            hf_state_dict[f"{moe_prefix}.{expert_idx}.w2.weight"] = state_dict[f"{expert_prefix}.w2.weight"]

        hf_state_dict[f"model.layers.{layer_idx}.input_layernorm.weight"] = state_dict[f"{prefix}.attn_norm.weight"]
        hf_state_dict[f"model.layers.{layer_idx}.post_attention_layernorm.weight"] = state_dict[f"{prefix}.moe_norm.weight"]

    hf_state_dict["model.norm.weight"] = state_dict["final_norm.weight"]
    hf_state_dict["lm_head.weight"] = state_dict["lm_head.weight"]

    hf_config = {
        "architectures": ["MistralForCausalLM"],
        "model_type": "mistral",
        "vocab_size": 256,
        "hidden_size": 384,
        "intermediate_size": 512,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_experts": 8,
        "num_local_experts": 8,
        "top_k": 2,
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "rope_theta": 10000.0,
        "sliding_window": 512,
        "torch_dtype": "float32",
        "transformers_version": "4.36.0",
    }
    if config_override:
        hf_config.update(config_override)

    config_path = os.path.join(output_path, "config.json")
    with open(config_path, "w") as f:
        json.dump(hf_config, f, indent=2)

    model_path = os.path.join(output_path, "model.safetensors")
    save_file(hf_state_dict, model_path)

    tokenizer_config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
        "model_max_length": 512,
        "tokenizer_class": "PreTrainedTokenizerFast",
        "vocab_size": 256,
    }

    tokenizer_config_path = os.path.join(output_path, "tokenizer_config.json")
    with open(tokenizer_config_path, "w") as f:
        json.dump(tokenizer_config, f, indent=2)

    vocab = {chr(i): i for i in range(256)}
    vocab_file = os.path.join(output_path, "vocab.json")
    with open(vocab_file, "w") as f:
        json.dump(vocab, f)

    return output_path