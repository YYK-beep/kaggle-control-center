"""Isolated Kaggle CLI runner using per-call credentials (no global state pollution)."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    cmd: list[str]

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def combined_output(self) -> str:
        parts = [p.strip() for p in (self.stdout, self.stderr) if p and p.strip()]
        return "\n".join(parts)


class KaggleRunner:
    """Runs the official `kaggle` CLI in an isolated credential environment."""

    def __init__(self, executable: str | None = None, timeout_sec: int = 300) -> None:
        self.executable = executable
        self.timeout_sec = timeout_sec

    def _base_cmd(self) -> list[str]:
        if self.executable:
            return [self.executable]
        found = shutil.which("kaggle")
        if found:
            return [found]
        return [sys.executable, "-m", "kaggle.cli"]

    def run(
        self,
        args: list[str],
        *,
        username: str,
        api_key: str,
        auth_type: str = "legacy",
        cwd: Path | None = None,
        timeout_sec: int | None = None,
    ) -> CommandResult:
        cmd = self._base_cmd() + args
        env = os.environ.copy()
        for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
            env.pop(k, None)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        with tempfile.TemporaryDirectory(prefix="kctl_cfg_") as tmp_cfg:
            env["KAGGLE_CONFIG_DIR"] = tmp_cfg
            if auth_type == "token":
                env["KAGGLE_API_TOKEN"] = api_key
                if username:
                    env["KAGGLE_USERNAME"] = username
            else:
                env["KAGGLE_USERNAME"] = username
                env["KAGGLE_KEY"] = api_key
                cfg_file = Path(tmp_cfg) / "kaggle.json"
                cfg_file.write_text(
                    json.dumps({"username": username, "key": api_key}),
                    encoding="utf-8",
                )
                try:
                    os.chmod(cfg_file, 0o600)
                except OSError:
                    pass

            proc = subprocess.run(
                cmd,
                cwd=str(cwd) if cwd else None,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec or self.timeout_sec,
            )

        return CommandResult(
            returncode=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            cmd=cmd,
        )

    def resolve_token_username(self, api_token: str, timeout_sec: int = 30) -> str:
        """Resolve Kaggle username from a KGAT_ API token in an isolated env."""
        env = os.environ.copy()
        for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
            env.pop(k, None)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["KAGGLE_API_TOKEN"] = api_token

        code = (
            "from kaggle.api.kaggle_api_extended import KaggleApi; "
            "api = KaggleApi(); api.authenticate(); "
            "print(api.get_config_value('username') or '')"
        )
        with tempfile.TemporaryDirectory(prefix="kctl_cfg_") as tmp_cfg:
            env["KAGGLE_CONFIG_DIR"] = tmp_cfg
            proc = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"Failed to resolve username from API token: {err}")
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        username = lines[-1] if lines else ""
        if not username:
            raise RuntimeError("Kaggle API authenticated but returned empty username.")
        return username


def parse_csv_output(stdout: str) -> list[dict[str, str]]:
    """Parse Kaggle CLI `--csv` output, ignoring any leading warning/info lines."""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return []
    # Skip leading warning lines that don't look like CSV headers (no comma)
    start_idx = 0
    for idx, ln in enumerate(lines):
        if "," in ln and not ln.lower().startswith("warning:"):
            start_idx = idx
            break
    else:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines[start_idx:])))
    return [dict(row) for row in reader if any(v for v in row.values())]


def parse_kernel_status(output: str) -> tuple[str, str]:
    """Parse `kaggle kernels status` output into (normalized_status, failure_message)."""
    text = output.strip()
    status = "unknown"
    failure_msg = ""

    # Example outputs:
    # 'user/slug has status "KernelWorkerStatus.COMPLETE"'
    # 'user/slug has status "complete"'
    # 'user/slug has status "error"\nFailure message: ...'
    m = re.search(r'has status\s+"?([A-Za-z0-9_.-]+)"?', text, re.IGNORECASE)
    if m:
        raw = m.group(1).split(".")[-1].strip().lower()
        mapping = {
            "queued": "queued",
            "running": "running",
            "complete": "complete",
            "completed": "complete",
            "error": "error",
            "failed": "error",
            "cancel_requested": "cancelled",
            "cancel_acknowledged": "cancelled",
            "cancelacknowledged": "cancelled",
            "cancelled": "cancelled",
            "canceled": "cancelled",
        }
        status = mapping.get(raw, raw)

    fm = re.search(r'failure\s*message[:\s]+(.+)', text, re.IGNORECASE)
    if fm:
        failure_msg = fm.group(1).strip().strip('"')

    return status, failure_msg


def slugify(value: str) -> str:
    """Convert an arbitrary string into a Kaggle-safe slug."""
    s = value.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = s.strip("-")
    return s or "untitled"
