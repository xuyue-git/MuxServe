"""Qwen3-MoE family (Qwen3MoeForCausalLM): Qwen3-30B-A3B.

Qwen3's attention (q_norm / k_norm, no bias) and, in every layer (SGLang's Qwen3MoeDecoderLayer
makes all layers sparse), a router (mlp.gate, replicated) and num_experts experts. SGLang runs the
experts as one FusedMoE per layer with stacked weights, experts.w13_weight and experts.w2_weight;
with tensor parallelism (no expert parallelism, SGLang's default) every rank holds every expert's
slice of the intermediate dimension (common.experts_w13 / experts_w2). SGLang's
Qwen3MoeForCausalLM keeps its parts where LlamaForCausalLM does.
"""
from muxserve.models import common

ARCHITECTURES = ("Qwen3MoeForCausalLM",)

# for tensor parallel (names of SGLang's parameters; FlexStore matches them as substrings). The
# stacked expert weights are laid out rank after rank along dim 0, so they are cut like a column.
COL_SPLIT = ["qkv_proj", "experts.w13_weight", "experts.w2_weight", "embed_tokens", "lm_head"]
ROW_SPLIT = ["o_proj"]
# mlp.gate (the router), q_norm / k_norm, the layer norms: replicated.

# for pipeline parallel
PRE_PROCESS_WEIGHTS = ["model.embed_tokens.weight"]
POST_PROCESS_WEIGHTS = ["model.norm.weight", "lm_head.weight"]


def reshape_weights(weights, job_config, model_config):
    return common.fuse(weights, job_config, model_config)


decoder = common.decoder
attention_layers = common.attention_layers
lm_head_weight = common.lm_head_weight
