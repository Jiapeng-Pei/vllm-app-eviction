"""Run the GPU benchmark: vLLM's unmodified multi-turn load generator against a fresh server per run.

    python bench/run.py --vllm-repo ~/vllm --stage 1 2 3 4 5

Finished runs are skipped, so an interrupted benchmark continues where it stopped.
docs/experiment-plan.md describes the stages.
"""
import argparse
import gzip
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from importlib.metadata import version

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BYTES_PER_TOKEN = 114688    # both models: 28 layers x 2 x 8 heads x 128 dims x 2 bytes
GPU_KV_BYTES = 24576 * BYTES_PER_TOKEN
MIN_FREE_MIB = 8000    # above what GPU_FRACTION asks for
GPU_FRACTION = "0.62"
MODELS = {"1.7b": "Qwen/Qwen3-1.7B", "0.6b": "Qwen/Qwen3-0.6B"}
WORKLOADS = {"default24": ("default24", []), "conv72": ("conv72", []), "random72": ("conv72", ["--conversation-sampling", "random"])}
POLICIES = {"lru": ("lru", None), "arc": ("arc", None), "app": ("APPCachePolicy", "kv_eviction.app"),
            "lhd": ("LHDCachePolicy", "kv_eviction.lhd"), "rr": ("RREvictCachePolicy", "kv_eviction.rr_evict")}
STAGES = {    # model, workload, CPU pool in tokens, policies
    "0": [("0.6b", "default24", 32768, ["lru", "app"])],
    "1": [("1.7b", "default24", 32768, ["none", "lru", "arc", "app", "lhd", "rr"])],
    "2": [("1.7b", "conv72", 32768, ["none", "lru", "arc", "app", "lhd", "rr"])],
    "3": [("1.7b", "conv72", 49152, ["lru", "arc", "app", "lhd"])],
    "4": [("1.7b", "random72", 32768, ["lru", "arc", "app"]), ("1.7b", "random72", 49152, ["lru", "arc", "app"])],
    "5": [("0.6b", "conv72", 32768, ["lru", "arc", "app"])],
}


def http(url, body=None, timeout=60):
    request = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return r.read().decode()


def gpu():
    """(used MiB, free MiB, utilization %)"""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return tuple(int(x) for x in out.stdout.split(","))


def wait_for_idle_gpu(log, deadline):
    """Other programs on the GPU would distort latencies. Waits for them, never stops them. None if time runs out."""
    waited = 0
    while True:
        samples = []
        for _ in range(5):
            samples.append(gpu())
            time.sleep(1)
        free, busy = min(s[1] for s in samples), sum(s[2] for s in samples) / len(samples)
        if free >= MIN_FREE_MIB and busy <= 50:
            return dict(used_mib=samples[-1][0], free_mib=free, utilization=busy, waited_s=waited)
        if time.time() > deadline:
            return None
        log(f"GPU is in use ({free} MiB free, {busy:.0f}% busy), waiting")
        time.sleep(55)
        waited += 60


def stop(server, before_mib):
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGINT)
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
    for _ in range(60):
        group_gone = subprocess.run(["pgrep", "-g", str(server.pid)], capture_output=True).returncode != 0
        if group_gone and gpu()[0] < before_mib + 500:
            return True
        time.sleep(1)
    return False


def save(path, text):
    """Without the home directory, which names the user."""
    text = text.replace(os.path.expanduser("~"), "~")
    with (gzip.open if path.endswith(".gz") else open)(path, "wt") as f:
        f.write(text)


def run(args, model, workload, cpu_tokens, policy, seed, log, deadline):
    name = f"{model}/{workload}/{cpu_tokens}/{policy}-{seed}"
    out = os.path.join(args.out, name)
    if os.path.exists(os.path.join(out, "meta.json")):
        return "skipped"
    os.makedirs(out, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    server_cmd = ["vllm", "serve", MODELS[model], "--served-model-name", "bench", "--host", "127.0.0.1", "--port", str(args.port),
                  "--block-size", "64", "--max-model-len", "10240", "--max-num-seqs", "16", "--kv-cache-memory-bytes", str(GPU_KV_BYTES),
                  # Only for the check at startup, which fails at the default if a desktop uses the GPU. The KV cache size is fixed above.
                  "--gpu-memory-utilization", GPU_FRACTION]
    if policy != "none":
        eviction_policy, module = POLICIES[policy]
        extra = {"cpu_bytes_to_use": cpu_tokens * BYTES_PER_TOKEN, "eviction_policy": eviction_policy}
        if module:
            extra["cache_policy_module_path"] = module
        server_cmd += ["--kv-transfer-config", json.dumps({"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": extra})]
    config, options = WORKLOADS[workload]
    client_cmd = ["python", "benchmark_serving_multi_turn.py", "--model", MODELS[model], "--served-model-name", "bench", "--url", url,
                  "--input-file", os.path.join(ROOT, "bench", "workloads", config + ".json"), "--num-clients", "4",
                  "--max-active-conversations", "24", "--seed", str(seed), *options]
    bin_dir = os.path.dirname(os.path.abspath(sys.executable))
    env = dict(os.environ, PYTHONPATH=ROOT, HF_HUB_OFFLINE="1", PATH=bin_dir + os.pathsep + os.environ["PATH"])
    tmp = os.path.join(args.out, ".tmp")
    os.makedirs(tmp, exist_ok=True)
    server_log, client_log, stats = (os.path.join(tmp, x) for x in ("server.log", "client.log", "stats.json"))
    for path in (server_log, client_log, stats):    # of the previous run
        if os.path.exists(path):
            os.remove(path)

    idle = wait_for_idle_gpu(log, deadline)
    if idle is None:
        return "out of time"
    started, server, ok, before, after, loaded = time.time(), None, False, "", "", None
    try:
        with open(server_log, "w") as f:
            server = subprocess.Popen(server_cmd, stdout=f, stderr=f, env=env, start_new_session=True)
        for _ in range(420):
            if server.poll() is not None:
                raise RuntimeError("the server did not start")
            try:
                http(url + "/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("the server is not ready after 7 minutes")
        for text in ("Name a color.", "What is two plus two?", "Say hello."):
            http(url + "/v1/completions", dict(model="bench", prompt=text, max_tokens=16))
        before = http(url + "/metrics")
        start = time.time()
        with open(client_log, "w") as f:
            code = subprocess.run([*client_cmd, "--stats-json-output", stats], cwd=os.path.join(args.vllm_repo, "benchmarks", "multi_turn"),
                                  stdout=f, stderr=f, env=env, timeout=1200).returncode
        seconds = time.time() - start
        after = http(url + "/metrics")
        loaded = gpu()    # little free memory would mean that WSL may have paged to the host
        if code or not os.path.exists(stats):
            raise RuntimeError(f"the load generator failed with code {code}")
        ok = True
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        log(f"{name}: {e}")
    finally:
        released = stop(server, idle["used_mib"]) if server else True
    for path, text in (("server.log.gz", open(server_log).read()), ("client.log.gz", open(client_log).read() if os.path.exists(client_log) else ""),
                       ("metrics_before.txt.gz", before), ("metrics_after.txt.gz", after)):
        save(os.path.join(out, path if ok else "failed_" + path), text)
    if not ok:
        return "failed"
    save(os.path.join(out, "stats.json.gz"), open(stats).read())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    save(os.path.join(out, "meta.json"), json.dumps(dict(    # last: it marks the run as finished
        model=MODELS[model], workload=workload, cpu_tokens=cpu_tokens, policy=policy, seed=seed, server=shlex.join(server_cmd),
        client=shlex.join(client_cmd), vllm=version("vllm"), torch=version("torch"), commit=commit, gpu_before=idle, gpu_after=dict(used_mib=loaded[0], free_mib=loaded[1]), memory_released=released,
        started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)), client_seconds=round(seconds, 1), total_seconds=round(time.time() - started, 1)), indent=1) + "\n")
    return "done"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vllm-repo", required=True, type=lambda x: os.path.abspath(os.path.expanduser(x)))
    p.add_argument("--stage", nargs="+", default=list("12345"), choices=list(STAGES))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--port", type=int, default=8200)
    p.add_argument("--hours", type=float, default=6, help="start no new run after this long")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "gpu"))
    args = p.parse_args()
    deadline = time.time() + args.hours * 3600

    def log(text):
        print(time.strftime("%H:%M:%S"), text, flush=True)

    for stage in args.stage:
        for seed in args.seeds:
            for model, workload, cpu_tokens, policies in STAGES[stage]:
                k = seed % len(policies)
                for policy in policies[k:] + policies[:k]:    # rotated, so that drift does not favor one policy
                    if time.time() > deadline:
                        log("out of time")
                        return
                    for _ in range(2):
                        start = time.time()
                        result = run(args, model, workload, cpu_tokens, policy, seed, log, deadline)
                        log(f"stage {stage}: {model}/{workload}/{cpu_tokens}/{policy}-{seed} {result} ({time.time() - start:.0f} s)")
                        if result != "failed":
                            break
    log("all stages finished")


if __name__ == "__main__":
    main()
