#!/usr/bin/env python3
# /// script
# requires-python = ">=3.8"
# dependencies = []
# ///
"""Qwen/Qwen3-0.6B on the baseline: every output token equal to plain SGLang's.

This model's own qualification, as CrossPool keeps one suite per model ID
(tests/suites/models/<model-id>/test_sglang_model_qualification.py): sharing a family proves
nothing. The comparison is the shared benchmark/models/check_tokens.py: 3 prompts, greedy, EOS
ignored, 128 output tokens, one request at a time; plain SGLang for this model first, then the
baseline serving this model alone (its own deployment). Family: muxserve/models/qwen3.py
(CPU check: tests/suites/integration/models/qwen3/test_adapter.py).

From the repository root, with the deployment's GPUs free:

    uv run tests/suites/models/Qwen/Qwen3-0.6B/test_model_qualification.py --gpus 0,1,2,3

Exit 0: every output token equal (record it in benchmark/models/README.md); 1: a difference;
2: an error. Results in log/models/qwen3-0.6b-qwen3-0.6b-<time>/. Other options (--dry-run,
--reference-arg, --output-tokens): benchmark/models/check_tokens.py --help.
"""
import os
import sys
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-0.6B"  # /storage/crosspool-models/Qwen/Qwen3-0.6B
DEPLOYMENT = "qwen3-0.6b"  # benchmark/xbench/deployments/qwen3-0.6b.yaml

REPO = Path(__file__).resolve().parents[5]

if __name__ == "__main__":
    # check_tokens.py takes this process over (exec), so Ctrl-C and SIGTERM reach it directly and
    # it stops both servers as it always does.
    os.chdir(REPO)
    os.execv(sys.executable, [sys.executable, str(REPO / "benchmark" / "models" / "check_tokens.py"),
                              "--deployment", DEPLOYMENT, "--model", MODEL_ID, *sys.argv[1:]])
