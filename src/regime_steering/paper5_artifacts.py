from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def _jsonable(x: Any) -> Any:
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    return x


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_run_metadata(out_dir: str | Path, script: str, args: dict, **extra: Any) -> Path:
    out = ensure_dir(out_dir)
    payload = {
        'script': script,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'args': _jsonable(args),
    }
    payload.update({k: _jsonable(v) for k, v in extra.items()})
    path = out / 'run_metadata.json'
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    return path


def write_artifact_manifest(out_dir: str | Path, outputs: Iterable[str], primary_table: str, schema_version: str = 'paper5.v1') -> Path:
    out = ensure_dir(out_dir)
    payload = {
        'schema_version': schema_version,
        'outputs': list(outputs),
        'primary_table': primary_table,
    }
    path = out / 'artifact_manifest.json'
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    return path
