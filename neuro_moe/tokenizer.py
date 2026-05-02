import torch
from typing import Union


class ByteTokenizer:
    vocab_size = 256

    def encode(self, data: Union[bytes, str]) -> torch.Tensor:
        if isinstance(data, str):
            data = data.encode("utf-8")
        return torch.tensor(list(data), dtype=torch.long)

    def decode(self, tokens: torch.Tensor) -> bytes:
        return bytes(tokens.tolist())

    def __call__(self, data: Union[bytes, str]) -> torch.Tensor:
        return self.encode(data)
