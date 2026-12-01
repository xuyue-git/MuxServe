"""Qwen3 family (Qwen3ForCausalLM): Qwen3 0.6B, 14B.

LLaMA's layout plus a per-head RMSNorm on q and k (self_attn.q_norm / k_norm, replicated on every
rank) and a head size from config.json (head_dim 128, which is not hidden_size // heads for
Qwen3-0.6B: 1024 // 16 = 64). No q/k/v bias. Qwen3-0.6B ties the output projection to the
embedding. SGLang's Qwen3ForCausalLM keeps its parts where LlamaForCausalLM does.
"""
from muxserve.models import common

ARCHITECTURES = ("Qwen3ForCausalLM",)

# for tensor parallel (names of SGLang's parameters; FlexStore matches them as substrings)
COL_SPLIT = ["qkv_proj", "gate_up_proj", "embed_tokens", "lm_head"]  # dim 0
ROW_SPLIT = ["down_proj", "o_proj"]                                    # dim 1
# q_norm / k_norm / the layer norms: replicated.

# for pipeline parallel
PRE_PROCESS_WEIGHTS = ["model.embed_tokens.weight"]
POST_PROCESS_WEIGHTS = ["model.norm.weight", "lm_head.weight"]


def reshape_weights(weights, job_config, model_config):
    return common.fuse(weights, job_config, model_config)


decoder = common.decoder
attention_layers = common.attention_layers
lm_head_weight = common.lm_head_weight
