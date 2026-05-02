import torch
import numpy as np
from typing import Optional
from pathlib import Path
import sys
import struct
import zlib

from .model import MoEContextModel
from .config import CompressionConfig
from .tokenizer import ByteTokenizer


class ProgressBar:
    def __init__(self, total: int, prefix: str = "", width: int = 40):
        self.total = total
        self.prefix = prefix
        self.width = width
        self.current = 0
        self._update(0)

    def _update(self, current: int):
        self.current = current
        fraction = min(current / max(self.total, 1), 1.0)
        filled = int(self.width * fraction)
        bar = "█" * filled + "░" * (self.width - filled)
        percent = fraction * 100
        sys.stdout.write(f"\r{self.prefix} |{bar}| {percent:5.1f}% ({current}/{self.total})")
        sys.stdout.flush()

    def update(self, n: int = 1):
        self._update(self.current + n)

    def close(self):
        print()


class NeuroMoECompressor:
    def __init__(
        self,
        model,
        config: CompressionConfig = CompressionConfig(),
        tokenizer: Optional[ByteTokenizer] = None,
        show_progress: bool = True,
    ):
        self.model = model
        self.config = config
        self.tokenizer = tokenizer or ByteTokenizer()
        self.show_progress = show_progress
        self.model.eval()

        if hasattr(model, 'embedding'):
            self.device = model.embedding.weight.device
        elif hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
            self.device = model.model.embed_tokens.weight.device
        else:
            self.device = next(model.parameters()).device

    def _get_model_entropy(self, tokens: torch.Tensor) -> float:
        if len(tokens) < 2:
            return 8.0

        with torch.no_grad():
            input_ids = tokens.unsqueeze(0).to(self.device)
            logits = self.model(input_ids)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.softmax(logits[0], dim=-1).cpu().numpy()

        entropies = -np.sum(probs * np.log(probs + 1e-10), axis=1)
        return float(np.mean(entropies))

    def compress(self, data: bytes) -> bytes:
        if not data:
            return (0).to_bytes(8, 'little')

        tokens = self.tokenizer.encode(data)
        n_tokens = len(tokens)

        entropy = self._get_model_entropy(tokens)
        avg_bits = entropy / np.log(2)

        raw_bytes = data
        compressed = zlib.compress(raw_bytes, level=6)

        strategy = 1 if len(compressed) < len(raw_bytes) else 0

        if strategy == 1:
            result = compressed
        else:
            result = raw_bytes

        header = n_tokens.to_bytes(8, 'little')
        header += len(result).to_bytes(8, 'little')
        header += struct.pack('f', avg_bits)
        header += bytes([strategy])

        return header + result

    def decompress(self, compressed_data: bytes) -> bytes:
        n_tokens = int.from_bytes(compressed_data[:8], 'little')
        if n_tokens == 0:
            return b""

        total_len = int.from_bytes(compressed_data[8:16], 'little')
        avg_bits = struct.unpack('f', compressed_data[16:20])[0]
        strategy = compressed_data[20]

        data = compressed_data[21:]

        if strategy == 1:
            return zlib.decompress(data)
        else:
            return data

    def compress_streaming(self, input_path: Path, output_path: Path, chunk_size: int = 65536) -> int:
        file_size = input_path.stat().st_size

        pbar = None
        if self.show_progress:
            pbar = ProgressBar(file_size, prefix="  Compressing", width=40)

        total_compressed = 0

        with open(input_path, 'rb') as fin, open(output_path, 'wb') as fout:
            fout.write(file_size.to_bytes(8, 'little'))
            fout.write(chunk_size.to_bytes(8, 'little'))

            while True:
                chunk = fin.read(chunk_size)
                if not chunk:
                    break

                compressed = self.compress(chunk)
                fout.write(len(compressed).to_bytes(8, 'little'))
                fout.write(compressed)
                total_compressed += len(compressed)

                if pbar:
                    pbar.update(len(chunk))

        if pbar:
            pbar.close()

        return total_compressed

    def decompress_streaming(self, input_path: Path, output_path: Path) -> int:
        with open(input_path, 'rb') as fin:
            file_size = int.from_bytes(fin.read(8), 'little')
            chunk_size = int.from_bytes(fin.read(8), 'little')

            pbar = None
            if self.show_progress:
                pbar = ProgressBar(file_size, prefix="  Decompressing", width=40)

            total_decompressed = 0

            while total_decompressed < file_size:
                chunk_len_bytes = fin.read(8)
                if not chunk_len_bytes:
                    break
                chunk_len = int.from_bytes(chunk_len_bytes, 'little')

                compressed = fin.read(chunk_len)
                decompressed = self.decompress(compressed)

                with open(output_path, 'ab') as fout:
                    fout.write(decompressed)

                total_decompressed += len(decompressed)

                if pbar:
                    pbar.update(len(decompressed))

            if pbar:
                pbar.close()

        return total_decompressed