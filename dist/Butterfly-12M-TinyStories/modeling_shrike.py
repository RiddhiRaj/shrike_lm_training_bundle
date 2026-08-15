"""Transformers implementation of the ShrikeLM Butterfly architecture."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_shrike import ShrikeConfig


def fake_quant_weight_int4(weight, group_size=128):
    if weight.ndim < 2:
        return weight
    with torch.no_grad():
        original_shape = weight.shape
        values = weight.detach().float().reshape(-1, original_shape[-1])
        rows, cols = values.shape
        pad = (-cols) % group_size
        if pad:
            values = F.pad(values, (0, pad))
        values = values.reshape(rows, -1, group_size)
        scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        scale = scale.to(torch.float16).float()
        quantized = torch.round(values / scale).clamp_(-7, 7)
        dequantized = (quantized * scale).reshape(rows, -1)[:, :cols]
        dequantized = dequantized.reshape(original_shape).to(weight.dtype)
    return weight + (dequantized - weight).detach()


def fake_quant_int8(values):
    with torch.no_grad():
        fp32 = values.detach().float()
        scale = fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        scale = scale.to(torch.float16).float()
        quantized = torch.round(fp32 / scale).clamp_(-127, 127)
        dequantized = (quantized * scale).to(values.dtype)
    return values + (dequantized - values).detach()


class QuantLinear(nn.Module):
    def __init__(self, in_features, out_features, group_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.group_size = group_size
        self.qat_enabled = False

    def forward(self, values):
        weight = self.weight
        if self.qat_enabled:
            values = fake_quant_int8(values)
            weight = fake_quant_weight_int4(weight, self.group_size)
        return F.linear(values, weight)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, values):
        fp32 = values.float()
        normalized = fp32 * torch.rsqrt(fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(values.dtype) * self.weight


def build_rope(max_seq_len, head_dim, theta):
    inverse_frequency = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    frequencies = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inverse_frequency)
    return frequencies.cos(), frequencies.sin()


def apply_rope(values, cosine, sine):
    sequence_length = values.size(2)
    half = values.size(-1) // 2
    first, second = values[..., :half], values[..., half:]
    cosine = cosine[:sequence_length][None, None, :, :].to(values.dtype)
    sine = sine[:sequence_length][None, None, :, :].to(values.dtype)
    return torch.cat(
        (first * cosine - second * sine, second * cosine + first * sine), dim=-1
    )


class GQAAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.d_model // config.n_q_heads
        group_size = config.int4_group_size
        self.q_proj = QuantLinear(config.d_model, config.n_q_heads * self.head_dim, group_size)
        self.k_proj = QuantLinear(config.d_model, config.n_kv_heads * self.head_dim, group_size)
        self.v_proj = QuantLinear(config.d_model, config.n_kv_heads * self.head_dim, group_size)
        self.o_proj = QuantLinear(config.d_model, config.d_model, group_size)
        self.qat_enabled = False

    def forward(self, values, cosine, sine, attention_mask=None):
        batch, sequence_length, _ = values.shape
        query = self.q_proj(values).view(
            batch, sequence_length, self.config.n_q_heads, self.head_dim
        ).transpose(1, 2)
        key = self.k_proj(values).view(
            batch, sequence_length, self.config.n_kv_heads, self.head_dim
        ).transpose(1, 2)
        value = self.v_proj(values).view(
            batch, sequence_length, self.config.n_kv_heads, self.head_dim
        ).transpose(1, 2)
        query, key = apply_rope(query, cosine, sine), apply_rope(key, cosine, sine)
        if self.qat_enabled:
            key, value = fake_quant_int8(key), fake_quant_int8(value)
        repeats = self.config.n_q_heads // self.config.n_kv_heads
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)

        if attention_mask is None or bool(torch.all(attention_mask)):
            output = F.scaled_dot_product_attention(
                query, key, value, is_causal=True, dropout_p=0.0
            )
        else:
            causal = torch.ones(
                sequence_length, sequence_length, dtype=torch.bool, device=values.device
            ).tril()
            allowed = causal[None, None, :, :] & attention_mask[:, None, None, :].bool()
            additive_mask = torch.zeros_like(allowed, dtype=query.dtype)
            additive_mask.masked_fill_(~allowed, torch.finfo(query.dtype).min)
            output = F.scaled_dot_product_attention(
                query, key, value, attn_mask=additive_mask, dropout_p=0.0
            )
        output = output.transpose(1, 2).contiguous().view(
            batch, sequence_length, self.config.d_model
        )
        return self.o_proj(output)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        group_size = config.int4_group_size
        self.gate = QuantLinear(config.d_model, config.ffn_hidden, group_size)
        self.up = QuantLinear(config.d_model, config.ffn_hidden, group_size)
        self.down = QuantLinear(config.ffn_hidden, config.d_model, group_size)

    def forward(self, values):
        return self.down(F.silu(self.gate(values)) * self.up(values))


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = GQAAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLU(config)
        self.ple_gate = QuantLinear(config.d_model, config.ple_dim, config.int4_group_size)
        self.ple_proj = QuantLinear(config.ple_dim, config.d_model, config.int4_group_size)
        self.ple_norm = RMSNorm(config.d_model, config.norm_eps)

    def forward(self, values, cosine, sine, ple, attention_mask=None):
        values = values + self.attn(
            self.attn_norm(values), cosine, sine, attention_mask=attention_mask
        )
        values = values + self.ffn(self.ffn_norm(values))
        gate = F.gelu(self.ple_gate(values), approximate="tanh")
        return values + self.ple_norm(self.ple_proj(gate * ple))


class ShrikeForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = ShrikeConfig
    base_model_prefix = "shrike"
    main_input_name = "input_ids"
    supports_gradient_checkpointing = False
    _supports_cache_class = False

    def __init__(self, config):
        super().__init__(config)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.ple_table = nn.Embedding(config.vocab_size, config.n_layers * config.ple_dim)
        self.ple_model_proj = QuantLinear(
            config.d_model, config.n_layers * config.ple_dim, config.int4_group_size
        )
        self.ple_proj_norm = RMSNorm(config.ple_dim, config.norm_eps)
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.out_norm = RMSNorm(config.d_model, config.norm_eps)
        head_dim = config.d_model // config.n_q_heads
        cosine, sine = build_rope(config.max_position_embeddings, head_dim, config.rope_theta)
        # Persistent buffers are important for low-memory Hub loading, where the
        # model is first constructed on the meta device.
        self.register_buffer("rope_cos", cosine, persistent=True)
        self.register_buffer("rope_sin", sine, persistent=True)
        self.post_init()
        self.set_qat(config.qat_enabled)

    def _init_weights(self, module):
        if isinstance(module, (QuantLinear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def set_qat(self, enabled):
        self.config.qat_enabled = bool(enabled)
        for module in self.modules():
            if isinstance(module, (QuantLinear, GQAAttention)):
                module.qat_enabled = bool(enabled)

    def get_input_embeddings(self):
        return self.tok_emb

    def set_input_embeddings(self, embeddings):
        self.tok_emb = embeddings

    def get_output_embeddings(self):
        return None

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        maximum = self.config.max_position_embeddings
        if input_ids.size(1) > maximum:
            input_ids = input_ids[:, -maximum:]
            if attention_mask is not None:
                attention_mask = attention_mask[:, -maximum:]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        use_cache=False,
        return_dict=None,
        **kwargs,
    ):
        if input_ids is None or input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(1) > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds "
                f"max_position_embeddings={self.config.max_position_embeddings}"
            )
        token_weight = self.tok_emb.weight
        if self.config.qat_enabled:
            token_weight = fake_quant_weight_int4(token_weight, self.config.int4_group_size)
        values = F.embedding(input_ids, token_weight)
        batch, sequence_length = input_ids.shape
        contextual = self.ple_model_proj(values) * (self.config.d_model ** -0.5)
        contextual = contextual.view(
            batch, sequence_length, self.config.n_layers, self.config.ple_dim
        )
        contextual = self.ple_proj_norm(contextual)
        table_weight = self.ple_table.weight
        if self.config.qat_enabled:
            table_weight = fake_quant_weight_int4(table_weight, self.config.int4_group_size)
        table = F.embedding(input_ids, table_weight).view(
            batch, sequence_length, self.config.n_layers, self.config.ple_dim
        )
        ple = (contextual + table * math.sqrt(self.config.ple_dim)) * (2.0 ** -0.5)
        for layer_index, block in enumerate(self.blocks):
            values = block(
                values,
                self.rope_cos,
                self.rope_sin,
                ple[:, :, layer_index, :],
                attention_mask=attention_mask,
            )
        values = self.out_norm(values)
        if self.config.qat_enabled:
            values = fake_quant_int8(values)
        logits = F.linear(values, token_weight)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), labels.reshape(-1), ignore_index=-100
            )
        if return_dict is False:
            return ((loss, logits) if loss is not None else (logits,))
        return CausalLMOutput(loss=loss, logits=logits)
