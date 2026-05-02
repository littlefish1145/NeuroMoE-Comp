# NeuroMoE-Comp v1 Experimental

Ultra-small Sparse Mixture-of-Experts (MoE) neural entropy model for lossless text compression.

## Model Specifications

| Parameter | Value |
|-----------|-------|
| Total parameters | 14.8M |
| Activated parameters (inference) | 2.2M (Top-2 routing) |
| Quantized size | 6.2MB (int8) |
| Vocabulary | 256 (byte-level) |
| Layers | 8 |
| Hidden dimension | 352 |
| Attention heads | 8 |
| Experts per layer | 32 |
| Expert FFN dimension | 512 |
| Context window | 4096 bytes |
| Position encoding | RoPE |

## Installation

```bash
pip install torch
```

## Quick Start

### Download Model

```bash
python demo.py download
```

### Compress a File

```bash
python demo.py compress input.txt -o output.nmc
```

### Decompress a File

```bash
python demo.py decompress input.nmc -o output.txt
```

## Usage

```bash
# Download model from Modelscope
python demo.py download -m hf_model

# Compress text file
python demo.py compress input.txt -o output.nmc -m hf_model

# Decompress
python demo.py decompress output.nmc -o input.txt -m hf_model
```

## Python API

```python
from neuro_moe import NeuroMoECompressor, load_from_hf_model

model, tokenizer, config = load_from_hf_model("hf_model")
compressor = NeuroMoECompressor(model)

with open("input.txt", "rb") as f:
    data = f.read()

compressed = compressor.compress(data)

with open("output.nmc", "wb") as f:
    f.write(compressed)
```

## Applicable Scenarios

- Text file compression (plain text, config files, logs)
- Structured data (JSON, YAML, XML, CSV)
- Source code (Python, JavaScript, HTML/CSS, Shell)
- Mixed text with repetitive patterns
- Streaming compression (incremental encoding/decoding)

## Limitations

Not suitable for:
- Already compressed data (gzip, PNG, JPEG) - entropy near maximum
- Random byte streams - no predictable patterns
- Very short data (<64 bytes) - limited context
- Encrypted data - no statistical regularity

## License

MIT License

## Disclaimer

This model (NeuroMoE-Comp v1 experimental) is a research prototype trained entirely on programmatically synthesized data. It has not been validated on real-world text distributions.

By using this model, you acknowledge and agree to the following:

- **No correctness guarantee** - The model does not guarantee compression ratio or successful decompression for arbitrary inputs.
- **Not secure for sensitive data** - Compression does not equal encryption and provides no confidentiality guarantees.
- **No liability** - The authors assume no responsibility for data corruption or failed decompression.
- **Not production-ready** - This experimental release has not undergone standardized testing.