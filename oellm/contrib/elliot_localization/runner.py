"""Inference: the evaluator's own ``run.py`` loop, driven from elliot-cli.

Nothing here generates or parses text itself. ``run_inference`` writes the
records and the adapter config to disk and calls the vendored
``run.run()`` exactly as ``orchestration/run_shard.sh`` does, so prompts,
batching, token-cap retries, per-sample error records, resume and the
prediction schema are the evaluator's. vLLM and transformers come from the
venv passed with ``--venv-path``; this suite does not install them.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# The defaults of orchestration/vllm_benchmark.sbatch and run_shard.sh, which
# produced the published numbers: BATCH_SIZE=64, MAX_NEW_TOKENS=4096 and no
# token-cap retry (run_shard.sh never passes --retry-max-new-tokens).
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_NEW_TOKENS = 4096
DEFAULT_RETRY_MAX_NEW_TOKENS = 0


def _positive_int(env: dict[str, str], name: str, default: int, minimum: int = 1) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def read_settings(env: dict[str, str]) -> dict:
    """Generation settings, overridable per job through environment variables."""
    return {
        "batch_size": _positive_int(env, "ELLIOT_LOC_BATCH_SIZE", DEFAULT_BATCH_SIZE),
        "max_new_tokens": _positive_int(
            env, "ELLIOT_LOC_MAX_NEW_TOKENS", DEFAULT_MAX_NEW_TOKENS
        ),
        "retry_max_new_tokens": _positive_int(
            env, "ELLIOT_LOC_RETRY_MAX_NEW_TOKENS", DEFAULT_RETRY_MAX_NEW_TOKENS, 0
        ),
        # elliot-cli's --limit; 0 means every sample, as in run.py.
        "limit": _positive_int(env, "LIMIT", 0, 0),
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def visible_gpus(env: dict[str, str]) -> list[str]:
    """GPU ids this job may use: CUDA_VISIBLE_DEVICES, else GPUS_PER_NODE of them."""
    devices = [d for d in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if devices:
        return [d.strip() for d in devices]
    return [str(i) for i in range(_positive_int(env, "GPUS_PER_NODE", 1))]


def engines_per_gpu(env: dict[str, str]) -> int:
    """vLLM engines sharing each GPU group (``ELLIOT_LOC_ENGINES_PER_GPU``)."""
    return _positive_int(env, "ELLIOT_LOC_ENGINES_PER_GPU", 1)


# Queries per engine below which a benchmark gets no extra engines per GPU: a
# second engine on a GPU costs about a minute of startup.
MIN_QUERIES_PER_ENGINE = 500


def shard_plan(
    env: dict[str, str], adapter_config: dict, num_queries: int | None = None
) -> list[list[str]]:
    """One GPU group per shard: each vLLM engine gets ``tensor_parallel_size`` GPUs.
    With ``ELLIOT_LOC_ENGINES_PER_GPU`` = k, each group runs up to k engines
    (shards), each with 1/k of the recipe's GPU memory (``recipe_config``); a
    benchmark of *num_queries* gets fewer when an engine would have fewer than
    ``MIN_QUERIES_PER_ENGINE``. Shards are listed one per group, then the next
    one per group, and so on."""
    gpus = visible_gpus(env)
    per_model = int(adapter_config.get("tensor_parallel_size", 1))
    if per_model < 1 or len(gpus) < per_model:
        raise ValueError(
            f"tensor_parallel_size={per_model} needs at least that many GPUs; "
            f"this job sees {len(gpus)} ({','.join(gpus) or 'none'})"
        )
    shards = len(gpus) // per_model
    groups = [gpus[i * per_model : (i + 1) * per_model] for i in range(shards)]
    per_group = engines_per_gpu(env)
    if num_queries is not None:
        per_group = min(
            per_group, max(1, num_queries // (MIN_QUERIES_PER_ENGINE * len(groups)))
        )
    return [group for _ in range(per_group) for group in groups]


def run_inference(
    *,
    records: list[dict],
    adapter: str,
    adapter_config: dict,
    prompt_family: str,
    settings: dict,
    workdir: Path,
    env: dict[str, str] | None = None,
) -> list[dict]:
    """Run the evaluator over *records*; return predictions in record order.

    With one GPU group the evaluator runs in this process. With several, the
    records are split as ``orchestration/run_shard.sh`` splits them (shard
    *i* takes ``records[i::N]``) and each shard runs ``run.py`` in its own
    process on its own GPUs; the shards are then merged with exact coverage.

    *workdir* keeps the frozen inputs and the predictions. Rerunning with the
    same inputs and settings resumes from the predictions already written;
    different settings are refused by run.py's metadata check.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    manifest = workdir / "manifest.jsonl"
    config = workdir / "adapter_config.json"
    _write_jsonl(manifest, records)
    config.write_text(json.dumps(adapter_config, indent=2) + "\n", encoding="utf-8")
    expected = records[: settings["limit"]] if settings["limit"] else records

    groups = shard_plan(env or {}, adapter_config, len(records))

    def shard_args(index: int, output: Path) -> dict:
        return {
            "manifest": str(manifest),
            "output": str(output),
            "adapter": adapter,
            "adapter_config": str(config),
            "prompt_family": prompt_family,
            "batch_size": settings["batch_size"],
            "max_new_tokens": settings["max_new_tokens"],
            "retry_max_new_tokens": settings["retry_max_new_tokens"],
            "shard_index": index,
            "num_shards": len(groups),
            "limit": settings["limit"],
        }

    if len(groups) == 1:
        from oellm.contrib.elliot_localization import shard_worker

        predictions = workdir / "predictions.jsonl"
        summary = shard_worker.run_shard(shard_args(0, predictions))
        logger.info("Inference summary: %s", summary)
        return merge(expected, [predictions])

    logger.info(
        "Splitting %d queries over %d GPU groups: %s", len(expected), len(groups), groups
    )
    outputs, workers = [], []
    for index, gpu_ids in enumerate(groups):
        # Engines sharing a GPU start one after another: vLLM sizes its cache
        # from the memory free while it starts, and a neighbour starting at the
        # same time looks like its own use (no memory left for the cache).
        for _, earlier_output, earlier_ids, earlier in workers:
            if earlier_ids == gpu_ids:
                wait_until_started(earlier, earlier_output)
        output = workdir / f"shard_{index}.jsonl"
        args_path = workdir / f"shard_{index}.args.json"
        args_path.write_text(json.dumps(shard_args(index, output), indent=2) + "\n")
        log = workdir / f"shard_{index}.log"
        proc = start_worker(args_path, gpu_ids, log, env or {})
        workers.append((index, output, gpu_ids, proc))
        outputs.append(output)
    workers = [
        (index, workdir / f"shard_{index}.log", proc) for index, _, _, proc in workers
    ]
    failed = [(index, log) for index, log, proc in workers if proc.wait() != 0]
    if failed:
        details = "\n".join(f"shard {i}: see {log}\n{_tail(log)}" for i, log in failed)
        raise RuntimeError(f"{len(failed)} of {len(groups)} shards failed:\n{details}")
    rows = merge(expected, outputs)
    _write_jsonl(workdir / "predictions.jsonl", rows)
    return rows


def wait_until_started(proc, output: Path, poll_seconds: float = 2.0) -> None:
    """Return once the shard's engine is up (``run.py`` writes the output's
    ``.meta.json`` after loading the adapter) or the shard has exited."""
    import time

    meta = output.with_name(output.name + ".meta.json")
    while not meta.exists() and proc.poll() is None:
        time.sleep(poll_seconds)


def start_worker(args_path: Path, gpu_ids: list[str], log: Path, env: dict[str, str]):
    """Start one shard process pinned to *gpu_ids*; returns a ``Popen``."""
    import subprocess
    import sys

    worker_env = dict(env)
    worker_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    handle = open(log, "a")  # noqa: SIM115 - owned by the child process
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "oellm.contrib.elliot_localization.shard_worker",
            str(args_path),
        ],
        env=worker_env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )


def _tail(path: Path, lines: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def merge(expected_records: list[dict], shards: list[Path]) -> list[dict]:
    """``evaluator/merge.py``: exact coverage across shards, manifest order."""
    expected = [row["sample_id"] for row in expected_records]
    by_id: dict[str, dict] = {}
    for shard in shards:
        for row in _read_jsonl(shard):
            sample_id = row["sample_id"]
            if sample_id in by_id:
                raise ValueError(f"duplicate sample ID across shards: {sample_id}")
            by_id[sample_id] = row
    missing = [sample_id for sample_id in expected if sample_id not in by_id]
    extra = sorted(set(by_id) - set(expected))
    if missing or extra:
        raise ValueError(f"coverage mismatch: {len(missing)} missing, {len(extra)} extra")
    adapters = {row["adapter"] for row in by_id.values()}
    if len(adapters) != 1:
        raise ValueError(f"predictions use different adapters: {sorted(adapters)}")
    return [by_id[sample_id] for sample_id in expected]
