"""Gemma 4 family (Gemma4ForConditionalGeneration, Gemma4UnifiedForConditionalGeneration):
gemma-4-E2B-it and gemma-4-12B-it, served as text only.

The language model (config.json text_config) mixes sliding-window layers (head size head_dim) and
full-attention layers (head size global_head_dim, num_global_key_value_heads KV heads when set; on
12B the full layers' V is their K, attention_k_eq_v, and the checkpoint has no v_proj there). E2B's
later layers share the K/V of an earlier layer (num_kv_shared_layers) and every layer adds a
per-layer input (embed_tokens_per_layer, per_layer_model_projection). The embeddings and the
per-layer projections are replicated (nn.Embedding / ReplicatedLinear), the output projection is the
embedding. SGLang's parameters are the checkpoint's names without the leading "model." (q/k/v ->
qkv_proj, gate/up -> gate_up_proj); its vision / audio parts are built but never loaded for text.
"""
import torch

from muxserve.models import common

ARCHITECTURES = ("Gemma4ForConditionalGeneration", "Gemma4UnifiedForConditionalGeneration")

# for tensor parallel (names of SGLang's parameters; FlexStore matches them as substrings)
COL_SPLIT = ["qkv_proj", "gate_up_proj"]  # dim 0
ROW_SPLIT = ["o_proj", "down_proj"]       # dim 1
# The embeddings, the per-layer projections, the norms, layer_scalar: replicated.

# for pipeline parallel
PRE_PROCESS_WEIGHTS = ["language_model.embed_tokens.weight"]
POST_PROCESS_WEIGHTS = ["language_model.norm.weight"]

# Built by SGLang but never loaded for text: left out of FlexStore.
NOT_SERVED = ("vision_tower.", "embed_vision.", "audio_tower.", "embed_audio.", "vision_embedder.")


def reshape_weights(weights, job_config, model_config):
    tp = job_config.tensor_parallel_size
    text = model_config.get_text_config()
    out = {}
    for name in list(weights):
        tensor = weights.pop(name)
        if name.startswith("model.language_model."):
            out[name[len("model."):]] = tensor
    for layer, kind in enumerate(text.layer_types):
        prefix = f"language_model.layers.{layer}.self_attn."
        q, k = out.pop(prefix + "q_proj.weight"), out.pop(prefix + "k_proj.weight")
        v = out.pop(prefix + "v_proj.weight", k)  # attention_k_eq_v: V is K
        kv_heads = text.num_key_value_heads
        if kind == "full_attention":
            kv_heads = getattr(text, "num_global_key_value_heads", None) or kv_heads
        out[prefix + "qkv_proj.weight"] = common.qkv(q, k, v, text.num_attention_heads, kv_heads, tp)
    return common.fuse(out, job_config, text)


def decoder(model):
    """The text model, at SGLang's Gemma positions (the multimodal forward adds 1)."""
    return lambda input_ids, positions, forward_batch: model.language_model(
        input_ids, positions + 1, forward_batch)


def attention_layers(model):
    return [layer.self_attn.attn for layer in model.language_model.layers]


lm_head_weight = common.lm_head_weight


def materialize(model):
    """What SGLang creates while building the model and FlexStore does not serve, here on this
    rank's GPU: the unit weight of the norms without a learned scale, E2B's per-layer input scales
    (made in the model dtype, as SGLang builds them), and 12B's suppressed-token index."""
    from sglang.srt.layers.layernorm import Gemma4RMSNorm
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = model.language_model.embed_tokens.weight.dtype
    for module in model.modules():
        if isinstance(module, Gemma4RMSNorm) and not module.with_scale:
            module.register_buffer("weight", torch.ones(module.weight.shape, dtype=module.weight.dtype,
                                                        device=device), persistent=False)
    text = model.language_model
    if getattr(text, "per_layer_input_scale", None) is not None:
        text.per_layer_input_scale = torch.rsqrt(torch.tensor(2.0, dtype=dtype, device=device))
        text.per_layer_projection_scale = torch.tensor(text.config.hidden_size ** -0.5,
                                                       dtype=dtype, device=device)
    if hasattr(model, "_suppress_idx"):
        model.register_buffer("_suppress_idx", torch.tensor(model.suppress_token_ids,
                                                            dtype=torch.long, device=device),
                              persistent=False)
