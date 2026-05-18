from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    config_path = Path(path)
    raw = config_path.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"Config {config_path} is not JSON-compatible YAML and PyYAML is unavailable."
            ) from exc
        return yaml.safe_load(raw)


def resolve_output_dir(path_value: Optional[str]) -> Path:
    if not path_value:
        return PROJECT_ROOT / "runs" / "default"
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def ensure_dir(path: Union[str, Path]) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_json(path: Union[str, Path], payload: Dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def save_pickle(path: Union[str, Path], payload: Dict[str, Any]) -> None:
    with Path(path).open("wb") as handle:
        pickle.dump(payload, handle)


def load_pickle(path: Union[str, Path]) -> Dict[str, Any]:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)
