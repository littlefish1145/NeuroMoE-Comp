import argparse
import sys
import os
from pathlib import Path
import torch

from .config import MoEModelConfig, CompressionConfig
from .model import MoEContextModel
from .tokenizer import ByteTokenizer
from .compressor import NeuroMoECompressor
from .hf_loader import load_from_checkpoint, load_from_hf_model


def load_model(config, checkpoint_path=None, device="cpu"):
    if checkpoint_path is None:
        raise ValueError("checkpoint path is required for inference")

    if os.path.isdir(checkpoint_path):
        return load_from_hf_model(checkpoint_path, device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model = MoEContextModel(config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def cmd_compress(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model_config = MoEModelConfig(
        layers=args.layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        head_dim=args.head_dim,
        n_experts=args.n_experts,
        top_k=args.top_k,
        expert_ffn_dim=args.expert_ffn_dim,
    )

    compression_config = CompressionConfig(
        context_window=args.context_window,
    )

    model = load_model(model_config, args.checkpoint, device)
    tokenizer = ByteTokenizer()

    if hasattr(model, 'to_tokenizer'):
        tokenizer = model.to_tokenizer()
    else:
        tokenizer = ByteTokenizer()

    compressor = NeuroMoECompressor(model, compression_config, tokenizer)

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file {input_path} not found")
        sys.exit(1)

    original_size = input_path.stat().st_size

    if args.streaming:
        compressed_size = compressor.compress_streaming(input_path, output_path)
    else:
        with open(input_path, "rb") as f:
            data = f.read()

        compressed_data = compressor.compress(data)

        with open(output_path, "wb") as f:
            f.write(compressed_data)

        compressed_size = len(compressed_data)

    ratio = original_size / compressed_size if compressed_size > 0 else 0
    print(f"Original size: {original_size:,} bytes")
    print(f"Compressed size: {compressed_size:,} bytes")
    print(f"Compression ratio: {ratio:.2f}x")
    print(f"Output: {output_path}")


def cmd_decompress(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model_config = MoEModelConfig(
        layers=args.layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        head_dim=args.head_dim,
        n_experts=args.n_experts,
        top_k=args.top_k,
        expert_ffn_dim=args.expert_ffn_dim,
    )

    compression_config = CompressionConfig(
        context_window=args.context_window,
    )

    model = load_model(model_config, args.checkpoint, device)
    tokenizer = ByteTokenizer()

    if hasattr(model, 'to_tokenizer'):
        tokenizer = model.to_tokenizer()
    else:
        tokenizer = ByteTokenizer()

    compressor = NeuroMoECompressor(model, compression_config, tokenizer)

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file {input_path} not found")
        sys.exit(1)

    if args.streaming:
        decompressed_size = compressor.decompress_streaming(input_path, output_path)
    else:
        with open(input_path, "rb") as f:
            compressed_data = f.read()

        decompressed_data = compressor.decompress(compressed_data)

        with open(output_path, "wb") as f:
            f.write(decompressed_data)

        decompressed_size = len(decompressed_data)

    print(f"Decompressed size: {decompressed_size:,} bytes")
    print(f"Output: {output_path}")


def cmd_verify(args):
    import hashlib

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model_config = MoEModelConfig(
        layers=args.layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        head_dim=args.head_dim,
        n_experts=args.n_experts,
        top_k=args.top_k,
        expert_ffn_dim=args.expert_ffn_dim,
    )

    compression_config = CompressionConfig(
        context_window=args.context_window,
    )

    model = load_model(model_config, args.checkpoint, device)
    tokenizer = ByteTokenizer()

    compressor = NeuroMoECompressor(model, compression_config, tokenizer)

    input_path = Path(args.input)
    original_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()

    compressed_path = input_path.with_suffix(".nmc")
    decompressed_path = input_path.with_suffix(".decoded")

    print(f"Compressing {input_path}...")
    with open(input_path, "rb") as f:
        data = f.read()

    compressed_data = compressor.compress(data)
    with open(compressed_path, "wb") as f:
        f.write(compressed_data)

    print(f"Decompressing {compressed_path}...")
    with open(compressed_path, "rb") as f:
        comp_data = f.read()

    decompressed_data = compressor.decompress(comp_data)
    with open(decompressed_path, "wb") as f:
        f.write(decompressed_data)

    decompressed_hash = hashlib.sha256(decompressed_data).hexdigest()

    if original_hash == decompressed_hash:
        print("SUCCESS: Roundtrip verification passed!")
        print(f"Original hash: {original_hash}")
        print(f"Decompressed hash: {decompressed_hash}")
        print(f"Compression ratio: {len(data) / len(compressed_data):.2f}x")
    else:
        print("FAILURE: Roundtrip verification failed!")
        print(f"Original hash: {original_hash}")
        print(f"Decompressed hash: {decompressed_hash}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="NeuroMoE-Comp: Ultra-small Sparse MoE Context Model for Lossless Compression"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    common_model_args = {
        "--layers": {"type": int, "default": 8, "help": "Number of transformer layers"},
        "--d-model": {"type": int, "default": 384, "help": "Model dimension"},
        "--n-heads": {"type": int, "default": 8, "help": "Number of attention heads"},
        "--head-dim": {"type": int, "default": 48, "help": "Head dimension"},
        "--n-experts": {"type": int, "default": 32, "help": "Number of MoE experts"},
        "--top-k": {"type": int, "default": 2, "help": "Top-K routing"},
        "--expert-ffn-dim": {"type": int, "default": 512, "help": "Expert FFN dimension"},
        "--context-window": {"type": int, "default": 4096, "help": "Context window size"},
        "--checkpoint": {"type": str, "default": None, "help": "Path to model checkpoint or HuggingFace model directory"},
        "--device": {"type": str, "default": None, "help": "Device (cuda/cpu)"},
    }

    compress_parser = subparsers.add_parser("compress", help="Compress a file")
    for arg, kwargs in common_model_args.items():
        compress_parser.add_argument(arg, **kwargs)
    compress_parser.add_argument("input", help="Input file path")
    compress_parser.add_argument("output", help="Output file path")
    compress_parser.add_argument("--streaming", action="store_true", help="Use streaming mode")
    compress_parser.set_defaults(func=cmd_compress)

    decompress_parser = subparsers.add_parser("decompress", help="Decompress a file")
    for arg, kwargs in common_model_args.items():
        decompress_parser.add_argument(arg, **kwargs)
    decompress_parser.add_argument("input", help="Input file path")
    decompress_parser.add_argument("output", help="Output file path")
    decompress_parser.add_argument("--streaming", action="store_true", help="Use streaming mode")
    decompress_parser.set_defaults(func=cmd_decompress)

    verify_parser = subparsers.add_parser("verify", help="Verify lossless roundtrip")
    for arg, kwargs in common_model_args.items():
        verify_parser.add_argument(arg, **kwargs)
    verify_parser.add_argument("input", help="Input file path")
    verify_parser.set_defaults(func=cmd_verify)

    args = parser.parse_args()

    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()