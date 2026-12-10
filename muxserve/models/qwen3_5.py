"""Qwen3.5 family (Qwen3_5ForConditionalGeneration): Qwen3.5-9B, served as text only.

The language model (config.json text_config) has two kinds of layers: every fourth one is full
attention (q_proj also holds each head's output gate, q_norm / k_norm, head size 256), the others are
Gated DeltaNet linear attention (linear_attn: in_proj_qkv / in_proj_z / in_proj_b / in_proj_a, a
causal conv1d, A_log, dt_bias, a gated norm, out_proj), which keep a recurrent state per request
instead of KV. The state lives in FlexStore (state_shapes below, flexstore/manager.py), so the
prefill process computes it and the decode process continues it, as with the KV blocks. SGLang's
load_weights drops the vision tower (model.visual) and the speculative head (mtp); so does FlexStore.

SGLang's parameters: model.layers.<i>.qkv_proj / o_proj / q_norm / k_norm (load_weights drops
".self_attn"), model.layers.<i>.linear_attn.in_proj_qkvz (rank r = [q_r; k_r; v_r; z_r]) and
in_proj_ba ([b_r; a_r]), conv1d.weight [rank r = q_r; k_r; v_r channels], A_log / dt_bias split by
value head; the layer norms are GemmaRMSNorm (SGLang keeps weight + 1 beside the weight).
"""
import torch

from muxserve.models import common

ARCHITECTURES = ("Qwen3_5ForConditionalGeneration",)

# for tensor parallel (names of SGLang's parameters; FlexStore matches them as substrings)
COL_SPLIT = ["qkv_proj", "gate_up_proj", "in_proj_qkvz", "in_proj_ba", "conv1d", "A_log",
             "dt_bias", "embed_tokens", "lm_head"]                     # dim 0
ROW_SPLIT = ["o_proj", "down_proj", "out_proj"]                       # dim 1
# q_norm / k_norm, linear_attn.norm, the layer norms: replicated.

# for pipeline parallel
PRE_PROCESS_WEIGHTS = ["model.embed_tokens.weight"]
POST_PROCESS_WEIGHTS = ["model.norm.weight", "lm_head.weight"]

# SGLang keeps A_log in FP32.
FP32_WEIGHTS = ("A_log",)
# Built by SGLang but never loaded for text (model.visual): left out of FlexStore.
NOT_SERVED = ("visual.",)


def state_shapes(text_config, tensor_parallel_size):
    """(layers, one request's shape on one rank) and dtype of each kind of linear-attention state,
    as SGLang's MambaPool keeps them for Qwen3.5 (Mamba2StateShape, mamba2_state_dtype): the conv
    window [conv channels / TP, kernel - 1] in BF16 and the recurrent state [value heads / TP,
    value head size, key head size] in mamba_ssm_dtype (FP32)."""
    layers = sum(kind == "linear_attention" for kind in text_config.layer_types)
    key_dim = text_config.linear_num_key_heads * text_config.linear_key_head_dim
    value_dim = text_config.linear_num_value_heads * text_config.linear_value_head_dim
    tp = tensor_parallel_size
    return [((layers, (2 * key_dim + value_dim) // tp, text_config.linear_conv_kernel_dim - 1),
             torch.bfloat16),
            ((layers, text_config.linear_num_value_heads // tp, text_config.linear_value_head_dim,
              text_config.linear_key_head_dim),
             getattr(torch, getattr(text_config, "mamba_ssm_dtype", None) or "float32"))]


def reshape_weights(weights, job_config, model_config):
    tp = job_config.tensor_parallel_size
    text = model_config.get_text_config()
    key_dim = text.linear_num_key_heads * text.linear_key_head_dim
    renamed = {}
    for name in list(weights):
        tensor = weights.pop(name)
        if name.startswith("model.language_model."):
            renamed[name.replace("model.language_model.", "model.", 1)
                    .replace(".self_attn.", ".")] = tensor
        elif name == "lm_head.weight":
            renamed[name] = tensor
    for name in [name for name in renamed if name.endswith(".linear_attn.in_proj_qkv.weight")]:
        prefix = name[:-len("in_proj_qkv.weight")]
        qkv = renamed.pop(name)
        renamed[prefix + "in_proj_qkvz.weight"] = common.merged(
            [qkv[:key_dim], qkv[key_dim:2 * key_dim], qkv[2 * key_dim:],
             renamed.pop(prefix + "in_proj_z.weight")], tp)
        renamed[prefix + "in_proj_ba.weight"] = common.merged(
            [renamed.pop(prefix + "in_proj_b.weight"), renamed.pop(prefix + "in_proj_a.weight")], tp)
        conv = renamed.pop(prefix + "conv1d.weight")
        renamed[prefix + "conv1d.weight"] = common.merged(
            [conv[:key_dim], conv[key_dim:2 * key_dim], conv[2 * key_dim:]], tp)
    return common.fuse(renamed, job_config, text)


def decoder(model):
    """The text model, with SGLang's text-only multimodal RoPE positions (the token position in all
    three sections, as SGLang's mrope_positions for a text request)."""
    return lambda input_ids, positions, forward_batch: model.model(
        input_ids, positions.repeat(3, 1), forward_batch)


def attention_layers(model):
    """Per layer, by layer index: the full-attention RadixAttention or the linear-attention
    RadixLinearAttention."""
    return [layer.attn if hasattr(layer, "attn") else layer.linear_attn.attn
            for layer in model.model.layers]


lm_head_weight = common.lm_head_weight


def materialize(model):
    """What SGLang computes while loading and FlexStore does not serve: each GemmaRMSNorm's weight + 1,
    and the linear-attention op's references to the conv1d weight, A_log and dt_bias (taken when
    the model was built on the meta device)."""
    from sglang.srt.layers.layernorm import GemmaRMSNorm
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
    for module in model.modules():
        if isinstance(module, GemmaRMSNorm):
            module.register_buffer("gemma_weight", torch.add(module.weight.data, 1.0),
                                   persistent=False)
        if getattr(module, "axis_map", None) is not None and module.axis_map.device.type == "meta":
            # MRotaryEmbedding's lane -> position-axis map, built beside its cos/sin cache.
            module.register_buffer("axis_map", module._build_axis_map(), persistent=False)
        attn = getattr(module, "attn", None)
        if isinstance(attn, RadixLinearAttention):
            weight = module.conv1d.weight
            attn.conv_weights = weight.view(weight.size(0), weight.size(2))
            attn.bias = module.conv1d.bias
            attn.A_log = module.A_log
            attn.dt_bias = module.dt_bias
