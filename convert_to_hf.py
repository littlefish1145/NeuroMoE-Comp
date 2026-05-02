import torch
import json
import os
from pathlib import Path
from safetensors.torch import save_file

def convert_euro_moe_to_hf(input_path: str, output_path: str):
    """Convert Euro MoE checkpoint to HuggingFace format."""
    print(f"Loading checkpoint from {input_path}")
    checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_state_dict"]

    print(f"Creating HuggingFace model directory: {output_path}")
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    print("Converting state dict...")
    hf_state_dict = {}

    # Embeddings
    hf_state_dict["model.embed_tokens.weight"] = state_dict["embedding.weight"]

    # Transformer layers
    for layer_idx in range(8):
        prefix = f"layers.{layer_idx}"

        # Attention
        hf_state_dict[f"model.layers.{layer_idx}.self_attn.q_proj.weight"] = state_dict[f"{prefix}.attn.q_proj.weight"]
        hf_state_dict[f"model.layers.{layer_idx}.self_attn.k_proj.weight"] = state_dict[f"{prefix}.attn.k_proj.weight"]
        hf_state_dict[f"model.layers.{layer_idx}.self_attn.v_proj.weight"] = state_dict[f"{prefix}.attn.v_proj.weight"]
        hf_state_dict[f"model.layers.{layer_idx}.self_attn.o_proj.weight"] = state_dict[f"{prefix}.attn.o_proj.weight"]

        # Router
        hf_state_dict[f"model.layers.{layer_idx}.block_sparse.moe.router.layer.weight"] = state_dict[f"{prefix}.moe.router.linear.weight"]

        # Experts
        for expert_idx in range(8):
            expert_prefix = f"{prefix}.moe.experts.{expert_idx}"
            moe_prefix = f"model.layers.{layer_idx}.block_sparse.moe.experts"

            # FFN weights (w1, w2, w3) -> gate, up, down
            hf_state_dict[f"{moe_prefix}.{expert_idx}.w1.weight"] = state_dict[f"{expert_prefix}.w1.weight"]
            hf_state_dict[f"{moe_prefix}.{expert_idx}.w3.weight"] = state_dict[f"{expert_prefix}.w3.weight"]
            hf_state_dict[f"{moe_prefix}.{expert_idx}.w2.weight"] = state_dict[f"{expert_prefix}.w2.weight"]

        # LayerNorms
        hf_state_dict[f"model.layers.{layer_idx}.input_layernorm.weight"] = state_dict[f"{prefix}.attn_norm.weight"]
        hf_state_dict[f"model.layers.{layer_idx}.post_attention_layernorm.weight"] = state_dict[f"{prefix}.moe_norm.weight"]

    # Final norm
    hf_state_dict["model.norm.weight"] = state_dict["final_norm.weight"]

    # LM head
    hf_state_dict["lm_head.weight"] = state_dict["lm_head.weight"]

    print(f"Converted {len(hf_state_dict)} keys")

    print("Saving HuggingFace model...")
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

    config_path = output_path / "config.json"
    with open(config_path, "w") as f:
        json.dump(hf_config, f, indent=2)
    print(f"Saved config to {config_path}")

    # Save model files in safetensors format
    model_path = output_path / "model.safetensors"
    save_file(hf_state_dict, model_path)
    print(f"Saved model to {model_path}")

    # Save tokenizer files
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

    tokenizer_config_path = output_path / "tokenizer_config.json"
    with open(tokenizer_config_path, "w") as f:
        json.dump(tokenizer_config, f, indent=2)
    print(f"Saved tokenizer config to {tokenizer_config_path}")

    # Create vocab file (simple byte-level)
    vocab = [chr(i) for i in range(256)]
    vocab_file = output_path / "vocab.json"
    with open(vocab_file, "w") as f:
        json.dump({chr(i): i for i in range(256)}, f)
    print(f"Saved vocab to {vocab_file}")

    print(f"\nModel saved to {output_path}")
    print("\nTo use:")
    print(f"  from transformers import AutoModelForCausalLM, AutoTokenizer")
    print(f"  model = AutoModelForCausalLM.from_pretrained('{output_path}')")
    print(f"  tokenizer = AutoTokenizer.from_pretrained('{output_path}')")

if __name__ == "__main__":
    import sys
    input_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/stage2_final.pt"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "hf_model"
    convert_euro_moe_to_hf(input_path, output_path)