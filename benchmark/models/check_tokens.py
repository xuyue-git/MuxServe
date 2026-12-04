#!/usr/bin/env python3
# /// script
# requires-python = ">=3.8"
# dependencies = []
# ///
"""Check that the baseline computes a deployment's models right: the same greedy tokens as plain SGLang.

For every model of benchmark/xbench/deployments/<deployment>.yaml, on the same GPUs:
  1. plain SGLang (python -m sglang.launch_server in the same environment and SGLang fork, the
     model's TP size, everything else SGLang's default) tokenizes the prompts below and answers
     them; then it is stopped;
then
  2. the baseline (benchmark/xbench/server.py start --deployment ...) serves all the models of the
     deployment together, as in an experiment, and answers the same token ids;
one request at a time, greedy, EOS ignored, 128 output tokens (--output-tokens). The output tokens
are compared one by one.

The rule is the one the team used for MuxServe-SGLang (every output token equal to plain
SGLang's), and each model counts by itself, as CrossPool qualifies each model ID on its own
(tests/suites/models/<id>/): sharing a family proves nothing. A difference is not by itself a
bug: two near-equal candidates can swap under different kernels (FP16 / BF16 rounding), and the
text diverges from there. Its position and both tokens are recorded to look into.

    uv run benchmark/models/check_tokens.py --deployment llama2-7b-13b --gpus 0,1,2,3
    uv run benchmark/models/check_tokens.py --deployment llama2-7b-13b --gpus 0,1,2,3 --dry-run
    uv run benchmark/models/check_tokens.py --deployment llama2-7b-13b --gpus 0,1,2,3 --model meta-llama/Llama-2-7b-hf

--concurrent sends the baseline every request at once instead (all the checked models' prompts),
so its decode batches hold several sequences, as under a real load; plain SGLang still answers one
at a time. The check fails (2) unless every request had its first output token before any one
ended, i.e. they were all generating together; results.json records the times (baseline_seconds:
sent, first output, end).

--model checks one model of the deployment (plain SGLang for it alone; the baseline still serves
the whole deployment). Each model's own suite, tests/suites/models/<model-id>/
test_model_qualification.py, runs this with the model's own single-model deployment and its
--model, as CrossPool keeps one qualification suite per model ID.

Results in log/models/<deployment>[-<model>]-<time>/: summary.txt, results.json, the servers' logs.
Standard library only; the servers run in the environment of benchmark/xbench/.env. The GPUs
must be free; both servers are stopped as server.py stops them (SIGINT, TERM, HUP; no SIGKILL).
"""
from __future__ import annotations

import argparse
import datetime
import http.client
import importlib.util
import json
import re
import signal
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
SERVER_PY = HERE.parent / "xbench" / "server.py"


def _load_server():
    """benchmark/xbench/server.py: its environment, GPU and stop helpers are reused as they are."""
    spec = importlib.util.spec_from_file_location("xbench_server", SERVER_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


server = _load_server()
REPO = server.REPO

PROMPTS = (
    # CrossPool's serving qualification prompt (xtest/harness/sglang/serving/server.py).
    "The quick brown fox jumps over the lazy dog. " * 8,
    # A long prefill with a predictable continuation (about 350 to 550 tokens).
    "Count from 1 to 150: " + ", ".join(str(i) for i in range(1, 121)) + ",",
    # A short, open one.
    "A small town library opens at nine in the morning and closes at six. On Mondays the "
    "children's room has a reading hour at four. Write a short notice for the library's website "
    "about the opening hours and the reading hour.\n\nNotice:",
)


def say(message: str) -> None:
    print(f"[check_tokens.py {datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def die(message: str) -> None:
    say(message)
    raise SystemExit(2)


def deployment_models(yaml: str) -> list:
    """The yaml's models in order: name, checkpoint path, ID (<organisation>/<model>, the last two
    parts of the path, as xbench and the HTTP entry name it), TP size, placement (GPU positions)."""
    text = Path(REPO, yaml).read_text()
    names = re.findall(r'^\s*name\s*=\s*"([^"]+)"\s*$', text, re.M)
    paths = re.findall(r'^\s*model\s*=\s*"([^"]+)"\s*$', text, re.M)
    tps = re.findall(r"^\s*tensor_parallel_size\s*=\s*(\d+)\s*$", text, re.M)
    places = re.findall(r"^\s*placement\s*=\s*\[\[([\d,\s]+)\]\]\s*$", text, re.M)
    if not names or not len(names) == len(paths) == len(tps) == len(places):
        die(f"{yaml}: expected name, model, tensor_parallel_size and placement for every model")
    return [dict(name=name, path=path, id="/".join(PurePosixPath(path).parts[-2:]), tp=int(tp),
                 placement=[int(g) for g in place.split(",")])
            for name, path, tp, place in zip(names, paths, tps, places)]


def http_json(port: int, method: str, path: str, body=None, timeout: float = 600):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"{method} {path}: HTTP {response.status}: {data[:300]!r}")
        return json.loads(data)
    finally:
        conn.close()


def http_stream_ids(port: int, path: str, body: dict, timeout: float = 600) -> tuple:
    """The baseline's /models/<model>/generate: SSE frames with the cumulative output_ids. Returns
    the last frame's output_ids and when the first frame with output came."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"POST {path}: HTTP {response.status}: {response.read()[:300]!r}")
        last, first, done = None, None, False
        for raw in response:
            line = raw.strip()
            if not line.startswith(b"data: "):
                continue
            if line[6:] == b"[DONE]":
                done = True
                break
            last = json.loads(line[6:])["output_ids"]
            if first is None and last:
                first = time.time()
        if not done or last is None:
            raise RuntimeError(f"POST {path}: the stream ended without its last frame")
        return last, first
    finally:
        conn.close()


def wait_ready(port: int, proc: subprocess.Popen, what: str, timeout: float, check) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"{what} exited (code {proc.returncode}) before it was ready; see its log")
        try:
            if check(http_json(port, "GET", "/v1/models", timeout=10)):
                return
        except (OSError, RuntimeError, ValueError, http.client.HTTPException):
            pass
        time.sleep(5)
    raise RuntimeError(f"{what} not ready after {timeout:.0f} s; see its log")


def _interrupted(signum, frame):
    raise KeyboardInterrupt


def first_difference(reference: list, baseline: list):
    for position, (a, b) in enumerate(zip(reference, baseline)):
        if a != b:
            return position
    return None if len(reference) == len(baseline) else min(len(reference), len(baseline))


def engine_environment(settings: dict) -> dict:
    """The environment server.py starts the baseline in, without its MPS variables."""
    env = server.clean_env(settings["MUXSERVE_ENV"])
    server.engine_env(env, settings["MUXSERVE_ENV"], settings["CUDA_HOME"])
    server.fork_first(env, settings)
    return env


def reference_command(settings: dict, model: dict, port: int, extra: list) -> list:
    return [f"{settings['MUXSERVE_ENV']}/bin/python", "-m", "sglang.launch_server",
            "--model-path", model["path"], "--tp-size", str(model["tp"]),
            "--host", "127.0.0.1", "--port", str(port), *extra]


def baseline_command(args: argparse.Namespace) -> list:
    command = [sys.executable, str(SERVER_PY), "start", "--deployment", args.deployment,
               "--alpha", "0.7", "--rate-scale", "1.0", "--gpus", args.gpus]
    if args.python_env:
        command += ["--python-env", args.python_env]
    if args.cuda_home:
        command += ["--cuda-home", args.cuda_home]
    return command


def stop(proc: subprocess.Popen, what: str) -> None:
    """A server in its own process group: SIGINT, TERM, HUP, as server.py stops one."""
    if proc.poll() is None or server.group_alive(proc.pid):
        say(f"stopping {what}")
        if not server.stop_group(proc.pid, proc.poll, []):
            say(f"{what} did not stop; check: ps -o pid,cmd -g {proc.pid}")


def stop_baseline(proc: subprocess.Popen) -> None:
    """server.py stops the baseline and its MPS daemon on SIGINT (Ctrl-C)."""
    if proc.poll() is None:
        say("stopping the baseline (SIGINT to server.py)")
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            say("server.py has not exited after 180 s; running server.py stop")
            subprocess.run([sys.executable, str(SERVER_PY), "stop"], cwd=REPO)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                say(f"server.py (pid {proc.pid}) still running; check by hand")


def run_reference(args, settings, model, gpus, logdir) -> list:
    """Plain SGLang for one model: [{prompt, input_ids, output_ids}] for PROMPTS."""
    env = engine_environment(settings)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus[i] for i in model["placement"])
    command = reference_command(settings, model, args.reference_port, args.reference_arg)
    say(f"plain SGLang for {model['name']}: {' '.join(command)}")
    log = open(logdir / f"reference-{model['name']}.log", "wb")
    proc = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    try:
        wait_ready(args.reference_port, proc, f"plain SGLang ({model['name']})", args.startup_timeout,
                   lambda data: bool(data.get("data")))
        answers = []
        for text in PROMPTS:
            ids = http_json(args.reference_port, "POST", "/tokenize",
                            {"prompt": text, "add_special_tokens": True})["tokens"]
            out = http_json(args.reference_port, "POST", "/generate",
                            {"input_ids": ids, "sampling_params": {
                                "temperature": 0, "max_new_tokens": args.output_tokens, "ignore_eos": True}})
            answers.append({"prompt": text, "input_ids": ids, "output_ids": out["output_ids"]})
            say(f"  plain SGLang {model['name']}: {len(ids)} prompt tokens -> {len(out['output_ids'])} tokens")
        return answers
    finally:
        stop(proc, f"plain SGLang ({model['name']})")
        log.close()


def run_baseline(args, models, reference, logdir) -> tuple:
    """The baseline with the whole deployment: {model name: [output_ids per prompt]} and
    {model name: [(sent, first output, end) per prompt]}, one request at a time or (--concurrent)
    all at once."""
    command = baseline_command(args)
    say(f"baseline: {' '.join(command)}")
    served = sorted(server.served_models(server.deployment_yaml(args.deployment)))
    log = open(logdir / "baseline.log", "wb")
    proc = subprocess.Popen(command, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_ready(server.MANUAL_HTTP_PORT, proc, "the baseline", args.startup_timeout,
                   lambda data: sorted(m["id"] for m in data.get("data", [])) == served)
        jobs = [(model["name"], index, item) for model in models
                for index, item in enumerate(reference[model["name"]])]

        def ask(job):
            name, index, item = job
            start = time.time()
            ids, first = http_stream_ids(server.MANUAL_HTTP_PORT, f"/models/{name}/generate", {
                "rid": f"check-{name}-{index}", "input_ids": item["input_ids"], "stream": True,
                "sampling_params": {"max_new_tokens": args.output_tokens, "temperature": 0,
                                    "ignore_eos": True}})
            say(f"  baseline {name}: prompt {index + 1} -> {len(ids)} tokens")
            return ids, (start, first, time.time())

        if args.concurrent:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                done = list(pool.map(ask, jobs))
        else:
            done = [ask(job) for job in jobs]
        answers = {model["name"]: [] for model in models}
        times = {model["name"]: [] for model in models}
        for (name, _, _), (ids, span) in zip(jobs, done):
            answers[name].append(ids)
            times[name].append(span)
        return answers, times
    finally:
        stop_baseline(proc)
        log.close()


def compare(models, reference, baseline) -> tuple:
    lines, results, all_equal = [], {}, True
    for model in models:
        name, rows = model["name"], []
        for index, item in enumerate(reference[name]):
            ours = baseline[name][index]
            position = first_difference(item["output_ids"], ours)
            row = {"prompt": index + 1, "prompt_tokens": len(item["input_ids"]),
                   "equal": position is None, "first_difference": position,
                   "reference_output_ids": item["output_ids"], "baseline_output_ids": ours}
            rows.append(row)
        equal = [r["prompt"] for r in rows if r["equal"]]
        line = f"{name} ({model['path']}): {len(equal)}/{len(rows)} prompts with every output token equal"
        for r in rows:
            if not r["equal"]:
                all_equal = False
                p = r["first_difference"]
                ref = r["reference_output_ids"][p] if p < len(r["reference_output_ids"]) else "(end)"
                got = r["baseline_output_ids"][p] if p < len(r["baseline_output_ids"]) else "(end)"
                line += (f"\n    prompt {r['prompt']}: first difference at output token {p} "
                         f"(plain SGLang {ref}, baseline {got})")
        lines.append(line)
        results[name] = {"model": model["path"], "prompts": rows}
    return lines, results, all_equal


def main() -> int:
    parser = argparse.ArgumentParser(prog="uv run benchmark/models/check_tokens.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deployment", required=True, help="a yaml name in benchmark/xbench/deployments/")
    parser.add_argument("--gpus", required=True, help="GPU indices as nvidia-smi shows them, e.g. 0,1,2,3")
    parser.add_argument("--model", help="check only this model of the deployment, by its ID "
                        "(<organisation>/<model>, e.g. meta-llama/Llama-2-7b-hf); the baseline still "
                        "serves the whole deployment")
    parser.add_argument("--concurrent", action="store_true",
                        help="send the baseline all the requests at once (plain SGLang: one at a time)")
    parser.add_argument("--output-tokens", type=int, default=128, help="output tokens per prompt (128)")
    parser.add_argument("--reference-port", type=int, default=18090, help="plain SGLang's HTTP port (18090)")
    parser.add_argument("--reference-arg", action="append", default=[], metavar="ARG",
                        help="one more argument for plain SGLang, e.g. --reference-arg=--mem-fraction-static "
                             "--reference-arg=0.9 when it says the memory is not enough (repeatable)")
    parser.add_argument("--startup-timeout", type=float, default=3600, help="seconds per server start (3600)")
    parser.add_argument("--python-env", help="overrides MUXSERVE_ENV from benchmark/xbench/.env")
    parser.add_argument("--cuda-home", help="overrides CUDA_HOME from benchmark/xbench/.env")
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = parser.parse_args()

    yaml = server.deployment_yaml(args.deployment)
    models = deployment_models(yaml)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    need = server.gpus_needed(yaml)
    if len(gpus) != need or not all(g.isdigit() for g in gpus):
        die(f"--gpus needs {need} GPU indices ({yaml}: num_gpus {need}); got {args.gpus}")
    if any(i >= len(gpus) for model in models for i in model["placement"]):
        die(f"{yaml}: a placement names a GPU beyond num_gpus {need}")
    if args.output_tokens < 1:
        die("--output-tokens must be positive")
    # The models compared: all of the deployment's, or the one --model names.
    checked = [model for model in models if args.model is None or model["id"] == args.model]
    if not checked:
        die(f"{yaml} has no model {args.model}; its models: {', '.join(m['id'] for m in models)}")
    settings = server.read_settings(args)

    if args.dry_run:
        for model in checked:
            visible = ",".join(gpus[i] for i in model["placement"])
            print(f"CUDA_VISIBLE_DEVICES={visible} "
                  + " ".join(reference_command(settings, model, args.reference_port, args.reference_arg)))
        print(" ".join(baseline_command(args)))
        say(f"dry run: nothing started; {len(checked)} models x {len(PROMPTS)} prompts, "
            f"{args.output_tokens} output tokens each, "
            f"{'all at once' if args.concurrent else 'one at a time'} on the baseline")
        return 0
    if not Path("/proc").is_dir():
        die("the check runs on the Linux server")
    for port in (args.reference_port, server.MANUAL_HTTP_PORT):
        if server.port_busy(port):
            die(f"port {port} is in use: stop the server on it first (uv run {server.SCRIPT} stop)")
    for index, uuid, used in server.gpu_rows(gpus):
        note = "" if not used.isdigit() or int(used) <= 100 else "  <- already in use; coordinate first"
        say(f"GPU {index} {uuid} {used} MiB used{note}")

    label = args.deployment if args.model is None else f"{args.deployment}-{checked[0]['name']}"
    label += "-concurrent" if args.concurrent else ""
    logdir = Path(REPO, "log", "models", f"{label}-{datetime.datetime.now():%Y%m%d-%H%M%S}")
    logdir.mkdir(parents=True)
    (logdir / "versions.txt").write_text(server.versions_text())
    # A SIGTERM stops the servers too (the finally blocks), as Ctrl-C does.
    signal.signal(signal.SIGTERM, _interrupted)

    reference = {}
    for model in checked:
        reference[model["name"]] = run_reference(args, settings, model, gpus, logdir)
        (logdir / "reference.json").write_text(json.dumps(reference))
    baseline, times = run_baseline(args, checked, reference, logdir)
    lines, results, all_equal = compare(checked, reference, baseline)
    spans = [span for name in times for span in times[name]]
    t0 = min(sent for sent, _, _ in spans)
    for name in times:
        for row, span in zip(results[name]["prompts"], times[name]):
            # When the request was sent, its first output came and it ended (seconds from the first send).
            row["baseline_seconds"] = [None if t is None else round(t - t0, 3) for t in span]
    together = None
    if args.concurrent:
        # Every request already generating before any one ended: they were decoded together.
        firsts = [first for _, first, _ in spans]
        last_first = None if None in firsts else max(firsts)
        first_end = min(end for _, _, end in spans)
        together = last_first is not None and first_end > last_first
        lines.append(f"baseline: {len(spans)} requests sent at once; "
                     + (f"all generating together from {last_first - t0:.2f} s to {first_end - t0:.2f} s"
                        if together else "one ended before another had its first output, so they were "
                                         "NOT all generating together: the check did not test batching"))
    header = (f"deployment {args.deployment}{'' if args.model is None else ', model ' + args.model}, "
              f"GPUs {args.gpus}, {len(PROMPTS)} prompts, greedy, "
              f"EOS ignored, {args.output_tokens} output tokens; plain SGLang (one request at a time) "
              f"vs the baseline ({'all requests at once' if args.concurrent else 'one request at a time'})")
    (logdir / "results.json").write_text(json.dumps({
        "deployment": args.deployment, "model": args.model, "gpus": args.gpus,
        "output_tokens": args.output_tokens, "concurrent": args.concurrent, "generating_together": together,
        "prompts": list(PROMPTS), "models": results, "all_equal": all_equal}, indent=1))
    (logdir / "summary.txt").write_text(header + "\n" + "\n".join(lines) + "\n")
    print("\n" + header + "\n" + "\n".join(lines))
    say(f"results in {logdir.relative_to(REPO)}")
    if together is False:
        return 2
    return 0 if all_equal else 1


if __name__ == "__main__":
    try:
        code = main()
    except Exception:  # e.g. a server that did not start: 2, apart from a difference (1)
        traceback.print_exc()
        code = 2
    raise SystemExit(code)
