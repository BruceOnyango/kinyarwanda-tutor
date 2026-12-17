"""Run accountability: stamp every run with git commit + config + metrics.

Principles:
  FORGE-O  log every run (config + metrics + exact code via git hash)
  SAFE-S   scrub secrets from the config before writing it to disk
"""

from __future__ import annotations
import json, subprocess, time
from pathlib import Path


def _git(args: list[str]) -> str:
    try:
        return (
            subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return ""


def git_commit() -> str:
    return _git(["rev-parse", "HEAD"]) or "unknown"


def git_dirty() -> bool:
    return bool(_git(["status", "--porcelain"]))  # True = uncommitted changes present


def _scrub(cfg: dict) -> dict:
    c = dict(cfg)
    c.pop("hf_token", None)  # SAFE-S: never log secrets
    return c


def log_run(cfg: dict, metrics: dict, out_dir: str = "runs", note: str = "") -> str:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    record = {
        "timestamp": ts,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "config": _scrub(cfg),
        "metrics": metrics,
        "note": note,
    }
    path = Path(out_dir) / f"{ts}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[tracking] run -> {path} (commit {record['git_commit'][:8]}, dirty={record['git_dirty']})"
    )
    return str(path)
