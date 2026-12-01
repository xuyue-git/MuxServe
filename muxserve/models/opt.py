"""OPT family (OPTForCausalLM): OPT 125M, 350M, 1.3B, 6.7B, 13B, 30B.

Different from LLaMA: learned position embeddings (replicated), LayerNorm with bias, a bias on
every linear layer, fc1 / fc2 (ReLU) instead of gate / up / down, multi-head attention with
q/k/v fused into qkv_proj. The output projection is the token embedding (tied), whose vocabulary
(50272) SGLang pads to 50304 (common.pad_vocab). OPT-350M also projects between a 512-wide
embedding and the 1024-wide layers (project_in / project_out, replicated) and normalises after
each block (do_layer_norm_before = false), so it has no final layer norm.

Row-parallel biases (out_proj, fc2) are not split: SGLang's RowParallelLinear keeps the whole bias
and adds it on rank 0 only. SGLang's OPTForCausalLM keeps the decoder stack in model.model.decoder.
"""
from muxserve.models import common

ARCHITECTURES = ("OPTForCausalLM",)

# for tensor parallel (names of SGLang's parameters; FlexStore matches them as substrings)
COL_SPLIT = ["qkv_proj", "fc1", "embed_tokens", "lm_head"]  # weights and biases, dim 0
ROW_SPLIT = ["out_proj.weight", "fc2.weight"]                # weights only, dim 1
# embed_positions, project_in / project_out, out_proj.bias, fc2.bias, the layer norms: replicated.

# for pipeline parallel
PRE_PROCESS_WEIGHTS = ["model.decoder.embed_tokens.weight"]
POST_PROCESS_WEIGHTS = ["model.decoder.final_layer_norm.weight",
                        "model.decoder.final_layer_norm.bias", "lm_head.weight"]


def _has_final_layer_norm(model_config) -> bool:
    """SGLang's (and transformers') OPTDecoder condition for its final layer norm."""
    return bool(model_config.do_layer_norm_before) and not getattr(
        model_config, "_remove_final_layer_norm", False)


def reshape_weights(weights, job_config, model_config):
    """OPT checkpoints name their tensors decoder.* or model.decoder.*; SGLang's load_weights
    reads both as model.decoder.*. A final layer norm SGLang does not build is dropped."""
    renamed = {}
    for name in list(weights):
        tensor = weights.pop(name)
        if name.startswith("decoder."):
            name = "model." + name
        if name.startswith("model.decoder.final_layer_norm.") and not _has_final_layer_norm(model_config):
            continue
        renamed[name] = tensor
    return common.fuse(renamed, job_config, model_config)


# --- The SGLang worker (flexserver/sglang_worker.py) -------------------------------------------

def decoder(model):
    """OPTDecoder: forward(input_ids, positions, forward_batch) -> hidden states (after the final
    layer norm and project_out, i.e. what the output projection reads)."""
    return model.model.decoder


def attention_layers(model):
    return [layer.self_attn.attn for layer in model.model.decoder.layers]


def lm_head_weight(model):
    """The token embedding (SGLang sets lm_head = embed_tokens for tied OPT checkpoints)."""
    return model.lm_head.weight
