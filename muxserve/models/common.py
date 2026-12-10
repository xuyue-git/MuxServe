"""What the family files after LLaMA share (qwen3.py, opt.py).

FlexStore cuts each column-parallel parameter into TP equal pieces along dim 0 and gives piece r to
TP rank r (flexstore/manager.py WeightStorage.__init__). fuse() builds SGLang's fused parameters
from the checkpoint so that piece r is exactly what SGLang's layer holds on rank r, the layouts
SGLang's own load_weights produces:

  q/k/v_proj (weight, bias)      -> qkv_proj      QKVParallelLinear: rank r = [q_r; k_r; v_r]
  gate/up_proj                   -> gate_up_proj  MergedColumnParallelLinear: rank r = [gate_r; up_r]
  embed_tokens, lm_head          -> padded to SGLang's vocabulary padding (64 rows)

The LLaMA family keeps the original's code (llama.py) and does not use this file.
"""
import re
from typing import Dict, List

import torch

# sglang.srt.layers.vocab_parallel_embedding.DEFAULT_VOCAB_PADDING_SIZE (on GPU).
VOCAB_PADDING = 64

_QKV = re.compile(r"\.(q|k|v)_proj\.(weight|bias)$")
_GATE_UP = re.compile(r"\.(gate|up)_proj\.weight$")
_EXPERT = re.compile(r"\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")


def kv_heads_total(hf_config) -> int:
    total = getattr(hf_config, "num_key_value_heads", None)
    return hf_config.num_attention_heads if total is None else total


def qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, num_kv_heads: int,
        tp: int) -> torch.Tensor:
    """QKVParallelLinear.weight_loader's layout: rank r holds its query heads, then its K heads,
    then its V heads."""
    if num_heads % tp:
        raise RuntimeError(f"{num_heads} query heads do not split over TP {tp}")
    if num_kv_heads % tp and tp % num_kv_heads:
        raise RuntimeError(f"{num_kv_heads} KV heads do not split over TP {tp}")
    head_dim = k.shape[0] // num_kv_heads
    # The query rows split evenly (Qwen3.5's q_proj also holds each head's output gate).
    q_rows = q.shape[0] // tp
    # Fewer KV heads than ranks (Gemma 4's full-attention layers): each rank holds a copy of
    # KV head rank // (TP // KV heads), as QKVParallelLinear does.
    kv_rows = max(num_kv_heads // tp, 1) * head_dim
    replicas = max(tp // num_kv_heads, 1)
    parts = []
    for rank in range(tp):
        kv_start = rank // replicas * kv_rows
        parts += [q[rank * q_rows:(rank + 1) * q_rows],
                  k[kv_start:kv_start + kv_rows],
                  v[kv_start:kv_start + kv_rows]]
    return torch.cat(parts, dim=0)


def merged(parts: List[torch.Tensor], tp: int) -> torch.Tensor:
    """MergedColumnParallelLinear's layout: rank r holds its rows of each part, in order."""
    rows = [part.shape[0] // tp for part in parts]
    return torch.cat([part[rank * n:(rank + 1) * n] for rank in range(tp)
                      for part, n in zip(parts, rows)], dim=0)


def experts_w13(gates: List[torch.Tensor], ups: List[torch.Tensor], tp: int) -> torch.Tensor:
    """FusedMoE.w13_weight per rank, [experts, 2 * intermediate // tp, hidden] (gate rows of the
    rank, then up rows; UnquantizedFusedMoEMethod, not interleaved), the ranks one after another
    along dim 0, so FlexStore's dim-0 cut gives each rank its own."""
    n = gates[0].shape[0] // tp
    return torch.cat([torch.stack([torch.cat([g[rank * n:(rank + 1) * n], u[rank * n:(rank + 1) * n]])
                                   for g, u in zip(gates, ups)]) for rank in range(tp)], dim=0)


def experts_w2(downs: List[torch.Tensor], tp: int) -> torch.Tensor:
    """FusedMoE.w2_weight per rank, [experts, hidden, intermediate // tp] (the rank's columns of
    each down_proj), the ranks one after another along dim 0."""
    n = downs[0].shape[1] // tp
    return torch.cat([torch.stack([d[:, rank * n:(rank + 1) * n] for d in downs])
                      for rank in range(tp)], dim=0)


def pad_vocab(weight: torch.Tensor) -> torch.Tensor:
    """VocabParallelEmbedding / ParallelLMHead pad the vocabulary to a multiple of 64 and cut the
    padded rows over the ranks; the padded rows are zeros and their logits are cut off before the
    argmax (sglang_worker.greedy_sample). OPT's 50272 becomes 50304; Qwen's 151936 needs none."""
    rows = -(-weight.shape[0] // VOCAB_PADDING) * VOCAB_PADDING
    if rows == weight.shape[0]:
        return weight
    return torch.cat([weight, weight.new_zeros((rows - weight.shape[0], *weight.shape[1:]))])


def not_a_parameter(name: str, model_config) -> bool:
    """Checkpoint tensors SGLang's load_weights skips: RoPE buffers, and lm_head.weight when the
    output projection is the embedding (tie_word_embeddings)."""
    if "rotary_emb.inv_freq" in name or "rotary_emb.cos_cached" in name \
            or "rotary_emb.sin_cached" in name:
        return True
    return bool(getattr(model_config, "tie_word_embeddings", False)) and name == "lm_head.weight"


def fuse(weights: Dict[str, torch.Tensor], job_config, model_config) -> Dict[str, torch.Tensor]:
    """The checkpoint -> SGLang's parameters, in the layouts above. Unlike the original's LLaMA
    code (which copies the whole checkpoint first) it moves the tensors out of `weights`, so the
    checkpoint is not held twice in CPU memory."""
    tp = job_config.tensor_parallel_size
    heads, kv_heads = model_config.num_attention_heads, kv_heads_total(model_config)
    out: Dict[str, torch.Tensor] = {}
    groups: Dict[str, Dict] = {}
    for name in list(weights):
        tensor = weights.pop(name)
        if not_a_parameter(name, model_config):
            continue
        match = _EXPERT.search(name)
        if match:
            prefix = name[:match.start()] + ".experts."
            groups.setdefault(prefix, {})[(match.group(2), int(match.group(1)))] = tensor
            continue
        match = _QKV.search(name)
        if match:  # e.g. model.layers.3.self_attn.k_proj.bias -> ...self_attn.qkv_proj.bias
            target = name[:match.start()] + f".qkv_proj.{match.group(2)}"
            groups.setdefault(target, {})[match.group(1)] = tensor
            continue
        match = _GATE_UP.search(name)
        if match:  # e.g. model.layers.3.mlp.up_proj.weight -> ...mlp.gate_up_proj.weight
            target = name[:match.start()] + ".gate_up_proj.weight"
            groups.setdefault(target, {})[match.group(1)] = tensor
            continue
        if name.endswith("embed_tokens.weight") or name == "lm_head.weight":
            tensor = pad_vocab(tensor)
        out[name] = tensor
    for target in list(groups):
        parts = groups.pop(target)
        if target.endswith(".experts."):
            num_experts = model_config.num_experts
            if len(parts) != 3 * num_experts:
                raise RuntimeError(f"{target}: {len(parts)} expert tensors, expected 3 x {num_experts}")
            pick = lambda kind: [parts[(kind, e)] for e in range(num_experts)]
            out[target + "w13_weight"] = experts_w13(pick("gate"), pick("up"), tp)
            out[target + "w2_weight"] = experts_w2(pick("down"), tp)
        elif ".qkv_proj." in target:
            if set(parts) != {"q", "k", "v"}:
                raise RuntimeError(f"{target}: only {sorted(parts)} of q/k/v in the checkpoint")
            out[target] = qkv(parts["q"], parts["k"], parts["v"], heads, kv_heads, tp)
        else:
            if set(parts) != {"gate", "up"}:
                raise RuntimeError(f"{target}: only {sorted(parts)} of gate/up in the checkpoint")
            out[target] = merged([parts["gate"], parts["up"]], tp)
    return out


# --- The SGLang worker: where SGLang's Qwen3 model keeps its parts, the same places as
# LlamaForCausalLM's. --------------------------------------------------------------------------

def decoder(model):
    """The decoder stack: forward(input_ids, positions, forward_batch) -> hidden states."""
    return model.model


def attention_layers(model):
    """Each decoder layer's attention (SGLang RadixAttention), in layer order."""
    return [layer.self_attn.attn for layer in model.model.layers]


def lm_head_weight(model):
    """The output projection (the embedding when tied: SGLang sets lm_head = embed_tokens)."""
    return model.lm_head.weight
