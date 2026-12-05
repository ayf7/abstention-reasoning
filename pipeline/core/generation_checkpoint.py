"""Atomic, validated generation chunks shared by generation and evaluation."""

import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from pipeline.core.io import json_exists, load_json, save_json


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot checkpoint {type(value).__name__}")


def _digest(value):
    text = json.dumps(value, sort_keys=True, default=_json_default, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _atomic_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        save_json(temporary, value)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class GenerationCheckpoint:
    def __init__(
        self,
        output_path,
        command,
        prompts,
        config,
        options,
        every,
        stage="main",
    ):
        if every < 0:
            raise ValueError(
                "checkpoint_every must be nonnegative (0 disables checkpoints)"
            )
        self.enabled = every > 0
        self.every = every
        self.calls = 0
        self.initial_records = []
        if not self.enabled:
            return
        indices = [p["index"] for p in prompts]
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate prompt indices cannot be checkpointed")
        output_path = Path(output_path)
        self.path = (
            output_path.parent / f".{output_path.name}.partial" / command / stage
        )
        identity = _digest(
            {
                "version": 1,
                "prompts": prompts,
                "config": asdict(config),
                "options": options,
                "every": every,
            }
        )
        manifest_path = self.path / "run.json"
        if manifest_path.exists():
            manifest = load_json(manifest_path)
            if manifest["identity"] != identity:
                raise ValueError(
                    f"{self.path} contains a different checkpoint configuration or prompts; "
                    "use a new --output or explicitly remove that checkpoint directory"
                )
            self.initial_records = manifest["initial_records"]
        else:
            if command == "generate" and json_exists(output_path):
                self.initial_records = load_json(output_path)
            existing_indices = [r["index"] for r in self.initial_records]
            if len(set(existing_indices)) != len(existing_indices) or not set(
                existing_indices
            ) <= set(indices):
                raise ValueError(
                    "Existing output contains duplicate or unknown prompt indices"
                )
            _atomic_save(
                manifest_path,
                {
                    "identity": identity,
                    "initial_records": self.initial_records,
                    "initial_digest": _digest(self.initial_records),
                },
            )
        if _digest(self.initial_records) != load_json(manifest_path)["initial_digest"]:
            raise ValueError(f"{manifest_path}: corrupted initial records")

    def wrap(self, generator, config):
        return (
            _CheckpointedGenerator(self, generator, config)
            if self.enabled
            else generator
        )

    def _chunks(self, name, config, prompts, args, kwargs):
        callback = kwargs.get("callback")
        options = {k: v for k, v in kwargs.items() if k != "callback"}
        request = _digest([name, asdict(config), prompts, args, options])
        directory = self.path / f"call-{self.calls:06d}"
        self.calls += 1
        plan = directory / "request.json"
        if plan.exists():
            if load_json(plan)["request"] != request:
                raise ValueError(f"{plan}: checkpoint request mismatch")
        else:
            _atomic_save(plan, {"request": request})
        for values in args:
            if len(values) != len(prompts):
                raise ValueError("Ground truths must align with checkpointed prompts")
        for key in ("force_hints", "force_order"):
            if isinstance(options.get(key), list) and len(options[key]) != len(prompts):
                raise ValueError(f"{key} must align with checkpointed prompts")
        if name.endswith("_batched"):
            size = max(
                config.batch_size, self.every // config.batch_size * config.batch_size
            )
        elif name.endswith("_async"):
            size = self.every
        else:
            # Synchronous generation already has an outer batch/retry loop.
            size = max(len(prompts), 1)
        expected_samples = (
            1
            if "with_hints" in name
            else options.get("num_samples", config.num_samples)
        )
        forcing = options.get("force_hints", 0)
        force_text = any(forcing) if isinstance(forcing, list) else bool(forcing)
        for start in range(0, len(prompts), size):
            end = min(start + size, len(prompts))
            key = _digest([request, start, end])
            path = directory / f"{start:08d}-{end:08d}.json"
            chunk_options = dict(options)
            for field in ("force_hints", "force_order"):
                if isinstance(chunk_options.get(field), list):
                    chunk_options[field] = chunk_options[field][start:end]
            if callback is not None:

                def chunk_callback(index, rows, start=start):
                    callback(start // config.batch_size + index, rows)

                chunk_options["callback"] = chunk_callback
            yield (
                path,
                key,
                end - start,
                expected_samples,
                start,
                force_text,
                prompts[start:end],
                [a[start:end] for a in args],
                chunk_options,
            )

    @staticmethod
    def _validate(rows, count, samples):
        if (
            not isinstance(rows, list)
            or len(rows) != count
            or any(
                not isinstance(row, list)
                or len(row) != samples
                or any(
                    not isinstance(s, dict) or not isinstance(s.get("text"), str)
                    for s in row
                )
                for row in rows
            )
        ):
            raise ValueError("Incomplete or malformed generation checkpoint")

    def _cached(self, path, key, count, samples):
        if not path.exists():
            return None
        cached = load_json(path)
        if cached["request"] != key or _digest(cached["results"]) != cached["digest"]:
            raise ValueError(f"{path}: corrupted generation checkpoint")
        self._validate(cached["results"], count, samples)
        print(f"Loaded generation checkpoint {path}")
        return cached["results"]

    def _save(self, path, key, rows, count, samples):
        self._validate(rows, count, samples)
        _atomic_save(path, {"request": key, "results": rows, "digest": _digest(rows)})

    def sync(self, name, fn, config, prompts, args, kwargs):
        rows = []
        for path, key, count, samples, _, _, chunk, gts, options in self._chunks(
            name,
            config,
            prompts,
            args,
            kwargs,
        ):
            result = self._cached(path, key, count, samples)
            if result is None:
                result = fn(chunk, *gts, **options)
                self._save(path, key, result, count, samples)
            rows.extend(result)
        return rows

    async def async_call(self, name, fn, config, prompts, args, kwargs):
        rows = []
        offset, force_text = config.request_offset, config.force_text_based_hints
        try:
            for (
                path,
                key,
                count,
                samples,
                start,
                forcing,
                chunk,
                gts,
                options,
            ) in self._chunks(
                name,
                config,
                prompts,
                args,
                kwargs,
            ):
                result = self._cached(path, key, count, samples)
                if result is None:
                    config.request_offset = offset + start
                    config.force_text_based_hints = force_text or forcing
                    try:
                        result = await fn(chunk, *gts, **options)
                    finally:
                        config.request_offset = offset
                        config.force_text_based_hints = force_text
                    self._save(path, key, result, count, samples)
                rows.extend(result)
        finally:
            config.request_offset = offset
            config.force_text_based_hints = force_text
        return rows


class _CheckpointedGenerator:
    def __init__(self, checkpoint, generator, config):
        self.checkpoint, self.generator, self.config = checkpoint, generator, config

    def __getattr__(self, name):
        fn = getattr(self.generator, name)
        if name in ("generate_async", "generate_with_hints_async"):

            async def async_call(prompts, *args, **kwargs):
                return await self.checkpoint.async_call(
                    name, fn, self.config, prompts, args, kwargs
                )

            return async_call
        if name in (
            "generate",
            "generate_with_hints",
            "generate_batched",
            "generate_with_hints_batched",
        ):

            def sync_call(prompts, *args, **kwargs):
                return self.checkpoint.sync(
                    name, fn, self.config, prompts, args, kwargs
                )

            return sync_call
        return fn
