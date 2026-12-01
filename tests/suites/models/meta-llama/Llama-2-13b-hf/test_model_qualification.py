#!/usr/bin/env python3
# /// script
# requires-python = ">=3.8"
# dependencies = []
# ///
"""meta-llama/Llama-2-13b-hf on the baseline: every output token equal to plain SGLang's.

This model's own qualification, as CrossPool keeps one suite per model ID
(tests/suites/models/<model-id>/test_sglang_model_qualification.py): sharing a family proves
nothing. The comparison is the shared benchmark/models/check_tokens.py: 3 prompts, greedy, EOS
ignored, 128 output tokens, one request at a time; plain SGLang for this model first, then the
baseline serving this model alone (its own deployment). Family: muxserve/models/llama.py
(CPU check: tests/suites/integration/models/llama/test_adapter.py).

From the repository root, with the deployment's GPUs free:

    uv run tests/suites/models/meta-llama/Llama-2-13b-hf/test_model_qualification.py --gpus 0,1,2,3

Exit 0: every output token equal (record it in benchmark/models/README.md); 1: a difference;
2: an error. Results in log/models/llama2-13b-llama-2-13b-<time>/. Other options (--dry-run,
--reference-arg, --output-tokens): benchmark/models/check_tokens.py --help.
"""
import os
import sys
from pathlib import Path

MODEL_ID = "meta-llama/Llama-2-13b-hf"  # /storage/crosspool-models/meta-llama/Llama-2-13b-hf
DEPLOYMENT = "llama2-13b"  # benchmark/xbench/deployments/llama2-13b.yaml

REPO = Path(__file__).resolve().parents[5]

if __name__ == "__main__":
    # check_tokens.py takes this process over (exec), so Ctrl-C and SIGTERM reach it directly and
    # it stops both servers as it always does.
    os.chdir(REPO)
    os.execv(sys.executable, [sys.executable, str(REPO / "benchmark" / "models" / "check_tokens.py"),
                              "--deployment", DEPLOYMENT, "--model", MODEL_ID, *sys.argv[1:]])
