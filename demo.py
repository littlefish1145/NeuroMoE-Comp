import os
import sys
import zipfile
import urllib.request
import tempfile
import hashlib
from pathlib import Path


MODEL_NAME = "NeuroMoE-Comp_v1_Experimental"
MODEL_URL = f"https://www.modelscope.cn/models/fish1024/{MODEL_NAME}/resolve/master"


def download_with_progress(url: str, output_path: str):
    def report_hook(block_num, block_size, total_size):
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        percent = min(100, downloaded * 100 // total_size)
        bar_len = 40
        filled = bar_len * percent // 100
        bar = "=" * filled + "-" * (bar_len - filled)
        sys.stdout.write(f"\rDownloading: [{bar}] {percent}% ({downloaded // 1024}KB / {total_size // 1024}KB)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, output_path, reporthook=report_hook)
    print()


def compute_file_hash(path: str) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def download_model(model_dir: str = "hf_model") -> str:
    model_path = Path(model_dir)
    model_path.mkdir(exist_ok=True)

    required_files = ["config.json", "model.safetensors", "tokenizer_config.json", "vocab.json"]
    missing_files = [f for f in required_files if not (model_path / f).exists()]

    if not missing_files:
        print(f"Model already exists in {model_dir}")
        return model_dir

    print(f"Downloading {MODEL_NAME} from Modelscope...")
    print(f"URL: {MODEL_URL}")
    print()

    for filename in missing_files:
        file_url = f"{MODEL_URL}/{filename}"
        output_file = model_path / filename

        print(f"\nDownloading {filename}...")
        download_with_progress(file_url, str(output_file))
        print(f"Saved to {output_file}")

    print(f"\nModel downloaded successfully to {model_dir}")
    return model_dir


def compress_text_file(input_file: str, output_file: str = None, checkpoint: str = "hf_model"):
    from neuro_moe import MoEContextModel, MoEModelConfig, ByteTokenizer, NeuroMoECompressor
    import torch

    if output_file is None:
        output_file = input_file + ".nmc"

    print(f"Loading model from {checkpoint}...")
    if os.path.isdir(checkpoint):
        from neuro_moe.hf_loader import load_from_hf_model
        model, tokenizer, config = load_from_hf_model(checkpoint, device="cpu")
    else:
        config = MoEModelConfig(
            layers=8,
            d_model=352,
            n_heads=8,
            head_dim=44,
            n_experts=32,
            top_k=2,
            expert_ffn_dim=512,
        )
        model = MoEContextModel(config)
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        tokenizer = ByteTokenizer()

    print(f"Compressing {input_file}...")

    compressor = NeuroMoECompressor(model, show_progress=True)

    with open(input_file, "rb") as f:
        data = f.read()

    original_size = len(data)
    compressed_data = compressor.compress(data)

    with open(output_file, "wb") as f:
        f.write(compressed_data)

    compressed_size = len(compressed_data)
    ratio = original_size / compressed_size if compressed_size > 0 else 0

    print(f"\nOriginal size: {original_size:,} bytes")
    print(f"Compressed size: {compressed_size:,} bytes")
    print(f"Compression ratio: {ratio:.2f}x")
    print(f"Output: {output_file}")

    return output_file


def decompress_file(input_file: str, output_file: str = None, checkpoint: str = "hf_model"):
    from neuro_moe import MoEContextModel, MoEModelConfig, ByteTokenizer, NeuroMoECompressor
    import torch

    if output_file is None:
        output_file = input_file.replace(".nmc", ".decoded")

    print(f"Loading model from {checkpoint}...")
    if os.path.isdir(checkpoint):
        from neuro_moe.hf_loader import load_from_hf_model
        model, tokenizer, config = load_from_hf_model(checkpoint, device="cpu")
    else:
        config = MoEModelConfig(
            layers=8,
            d_model=352,
            n_heads=8,
            head_dim=44,
            n_experts=32,
            top_k=2,
            expert_ffn_dim=512,
        )
        model = MoEContextModel(config)
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        tokenizer = ByteTokenizer()

    print(f"Decompressing {input_file}...")

    compressor = NeuroMoECompressor(model, show_progress=True)

    with open(input_file, "rb") as f:
        compressed_data = f.read()

    decompressed_data = compressor.decompress(compressed_data)

    with open(output_file, "wb") as f:
        f.write(decompressed_data)

    print(f"\nDecompressed size: {len(decompressed_data):,} bytes")
    print(f"Output: {output_file}")

    return output_file


def main():
    import argparse

    parser = argparse.ArgumentParser(description=f"{MODEL_NAME} - Lossless Compression Demo")
    parser.add_argument("action", choices=["download", "compress", "decompress"], help="Action to perform")
    parser.add_argument("input", nargs="?", help="Input file path")
    parser.add_argument("-o", "--output", help="Output file path")
    parser.add_argument("-m", "--model", default="hf_model", help="Model directory path")

    args = parser.parse_args()

    if args.action == "download":
        download_model(args.model)
        print("\nModel ready! You can now use compress/decompress commands.")

    elif args.action == "compress":
        if args.input is None:
            print("Error: input file is required for compress action")
            sys.exit(1)

        model_dir = args.model
        if not os.path.exists(model_dir):
            print(f"Model not found at {model_dir}. Downloading...")
            download_model(model_dir)

        compress_text_file(args.input, args.output, model_dir)

    elif args.action == "decompress":
        if args.input is None:
            print("Error: input file is required for decompress action")
            sys.exit(1)

        model_dir = args.model
        if not os.path.exists(model_dir):
            print(f"Model not found at {model_dir}. Downloading...")
            download_model(model_dir)

        decompress_file(args.input, args.output, model_dir)


if __name__ == "__main__":
    main()