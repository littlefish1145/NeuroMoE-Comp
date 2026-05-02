import torch
import torch.nn as nn
from typing import Optional, List, Tuple

from .config import MoEModelConfig
from .moe_layer import MoETransformerBlock


class MoEContextModel(nn.Module):
    def __init__(self, config: MoEModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([MoETransformerBlock(config) for _ in range(config.layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        self._mask_cache = {}
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        training: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        h = self.embedding(input_ids)

        if attention_mask is None:
            cache_key = (seq_len, device)
            if cache_key in self._mask_cache:
                attention_mask = self._mask_cache[cache_key]
            else:
                attention_mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
                attention_mask = torch.triu(attention_mask, diagonal=1)
                attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
                if len(self._mask_cache) < 8:
                    self._mask_cache[cache_key] = attention_mask
        else:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
            elif attention_mask.dim() == 3:
                attention_mask = attention_mask.unsqueeze(1)

        new_key_values = []
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values is not None else None
            h, present_kv = layer(h, attention_mask, past_kv=past_kv, training=training)
            new_key_values.append(present_kv)

        h = self.final_norm(h)
        logits = self.lm_head(h)

        return logits, new_key_values

    def get_logits(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits, _ = self.forward(input_ids, attention_mask, training=False)
        return logits

    def generate_step(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        with torch.no_grad():
            if past_key_values is not None:
                total_seq_len = past_key_values[0][0].shape[2] + 1
            else:
                total_seq_len = input_ids.shape[1]

            attention_mask = torch.full((total_seq_len, total_seq_len), float("-inf"), device=input_ids.device)
            attention_mask = torch.triu(attention_mask, diagonal=1)
            attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)

            logits, new_key_values = self.forward(
                input_ids[:, -1:] if past_key_values is not None else input_ids, 
                attention_mask=attention_mask, 
                past_key_values=past_key_values, 
                training=False
            )
            logits = logits[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        return next_token, new_key_values
