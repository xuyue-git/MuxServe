"""gpt-oss family (GptOssForCausalLM): gpt-oss-20b.

LLaMA's layout plus a bias on q/k/v/o, one attention sink per query head (self_attn.sinks), a
128-token sliding window in every second layer and, in every layer, a router (mlp.router) and 32
experts (mlp.experts). The released checkpoint keeps the experts in MXFP4 (*_blocks and *_scales,
U8; config.json quantization_config) and the rest in BF16. SGLang runs the experts in MXFP4 as
stored: each rank holds a slice of every expert's intermediate dimension, padded to its kernel's
alignment (Mxfp4MoEMethod.create_weights), and repacks it after loading (the worker runs SGLang's
postprocess_weights for a quantized model). FlexStore serves exactly those padded slices, cut the way
SGLang's GptOssForCausalLM._load_mxfp4_experts_weights cuts them, rank after rank along dim 0.
SGLang's GptOssForCausalLM keeps its other parts where LlamaForCausalLM does.
"""
import math

import torch

from muxserve.models import common

ARCHITECTURES = ("GptOssForCausalLM",)

# for tensor parallel (names of SGLang's parameters; FlexStore matches them as substrings)
COL_SPLIT = ["qkv_proj", "sinks", "experts.", "embed_tokens", "lm_head"]  # weights and biases, dim 0
ROW_SPLIT = ["o_proj.weight"]                                             # weights only, dim 1
# o_proj.bias (added on rank 0, as OPT's out_proj.bias), the router, the layer norms: replicated.

# for pipeline parallel
PRE_PROCESS_WEIGHTS = ["model.embed_tokens.weight"]
POST_PROCESS_WEIGHTS = ["model.norm.weight", "lm_head.weight"]

# sglang.srt.layers.quantization.mxfp4: the MXFP4 block, the scale of 1.0 (UE8M0) the scale
# padding holds, and the intermediate-size alignment of the triton_kernels MoE (the backend SGLang
# resolves for gpt-oss on this GPU).
MXFP4_BLOCK = 32
UE8M0_ONE = 127
TRITON_KERNELS_ALIGNMENT = 64


def mxfp4_experts(parts, model_config, tp):
    """One layer's experts -> w13_weight, w13_weight_scale, w13_weight_bias, w2_weight,
    w2_weight_scale, w2_weight_bias, each [TP x experts, ...] with rank r's tensor r-th."""
    experts = model_config.num_local_experts
    hidden = model_config.hidden_size
    inter = model_config.intermediate_size
    per_rank = math.ceil(inter // MXFP4_BLOCK / tp) * MXFP4_BLOCK
    padded = -(-(inter // tp) // TRITON_KERNELS_ALIGNMENT) * TRITON_KERNELS_ALIGNMENT
    gate_up = parts["gate_up_proj_blocks"].view(experts, 2 * inter, -1)
    down = parts["down_proj_blocks"].view(experts, -1, inter // 2)
    out = {name: [] for name in ("w13_weight", "w13_weight_scale", "w13_weight_bias",
                                 "w2_weight", "w2_weight_scale", "w2_weight_bias")}
    for rank in range(tp):
        start, end = rank * per_rank, min((rank + 1) * per_rank, inter)
        w13 = gate_up.new_zeros((experts, 2 * padded, hidden // 2))
        w13[:, :2 * (end - start)] = gate_up[:, 2 * start:2 * end]
        w13_scale = gate_up.new_full((experts, 2 * padded, hidden // MXFP4_BLOCK), UE8M0_ONE)
        w13_scale[:, :2 * (end - start)] = parts["gate_up_proj_scales"][:, 2 * start:2 * end]
        w13_bias = parts["gate_up_proj_bias"].new_zeros((experts, 2 * padded))
        w13_bias[:, :2 * (end - start)] = parts["gate_up_proj_bias"][:, 2 * start:2 * end]
        w2 = down.new_zeros((experts, hidden, padded // 2))
        w2[..., :(end - start) // 2] = down[..., start // 2:end // 2]
        w2_scale = down.new_full((experts, hidden, padded // MXFP4_BLOCK), UE8M0_ONE)
        w2_scale[..., :(end - start) // MXFP4_BLOCK] = \
            parts["down_proj_scales"][..., start // MXFP4_BLOCK:end // MXFP4_BLOCK]
        # The down projection's bias is added once, on rank 0.
        w2_bias = parts["down_proj_bias"] if rank == 0 else torch.zeros_like(parts["down_proj_bias"])
        for name, tensor in zip(out, (w13, w13_scale, w13_bias, w2, w2_scale, w2_bias)):
            out[name].append(tensor)
    return {name: torch.cat(tensors, dim=0) for name, tensors in out.items()}


def reshape_weights(weights, job_config, model_config):
    tp = job_config.tensor_parallel_size
    experts = {}
    for name in [name for name in weights if ".mlp.experts." in name]:
        prefix, kind = name.rsplit(".", 1)  # model.layers.3.mlp.experts, gate_up_proj_blocks
        experts.setdefault(prefix, {})[kind] = weights.pop(name)
    out = common.fuse(weights, job_config, model_config)
    for prefix, parts in experts.items():
        for name, tensor in mxfp4_experts(parts, model_config, tp).items():
            out[f"{prefix}.{name}"] = tensor
    return out


decoder = common.decoder
attention_layers = common.attention_layers
lm_head_weight = common.lm_head_weight
