"""Tests, laid out as CrossPool's tests/suites (run each file by its path, from the repository root,
with PYTHONPATH=.):

  suites/integration/models/<family>/test_adapter.py   one model family's code on small fake
                                                        checkpoints, on the CPU;
  suites/integration/models/test_registry.py           picking a family, KV heads per GPU;
  suites/unit/headwise/test_decode_attention.py        the head-wise decode kernel on one GPU,
                                                        MHA and GQA shapes;
  suites/models/<model-id>/test_model_qualification.py one model on the GPUs: every output token
                                                        equal to plain SGLang's.
"""
