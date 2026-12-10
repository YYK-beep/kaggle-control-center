"""Core operations for multi-account Kaggle management, quota tracking, datasets, and kernels."""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runner import KaggleRunner, parse_csv_output, parse_kernel_status, slugify
from .store import Store, utc_now_iso

TERMINAL_STATUSES = {"complete", "error", "cancelled"}
MAX_SINGLE_SESSION_HOURS = 12.0


class KctlError(RuntimeError):
    """Domain error with optional structured details."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


def _require_account(store: Store, name: str, include_secret: bool = True) -> dict[str, Any]:
    acc = store.get_account(name, include_secret=include_secret)
    if not acc:
        raise KctlError(f"Account '{name}' not found.")
    return acc


def _elapsed_hours(started_iso: str, finished_iso: str) -> float:
    try:
        t0 = datetime.fromisoformat(started_iso)
        t1 = datetime.fromisoformat(finished_iso)
        if t0.tzinfo is None:
            t0 = t0.replace(tzinfo=timezone.utc)
        if t1.tzinfo is None:
            t1 = t1.replace(tzinfo=timezone.utc)
        hours = max(0.01, (t1 - t0).total_seconds() / 3600.0)
        return round(min(hours, MAX_SINGLE_SESSION_HOURS), 4)
    except ValueError:
        return 0.0


# ---- Account Operations ----


def add_account(
    store: Store,
    *,
    name: str,
    username: str | None = None,
    api_key: str | None = None,
    from_json: str | None = None,
    auth_type: str = "legacy",
    gpu_limit: float = 30.0,
    gpu_used: float = 0.0,
    tags: list[str] | None = None,
    note: str = "",
    runner: KaggleRunner | None = None,
) -> dict[str, Any]:
    if from_json:
        p = Path(from_json).expanduser().resolve()
        if not p.is_file():
            raise KctlError(f"kaggle.json not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        username = username or data.get("username")
        api_key = api_key or data.get("key") or data.get("token")
        if data.get("token") and not data.get("key"):
            auth_type = "token"

    if api_key and api_key.strip().startswith("KGAT_"):
        auth_type = "token"

    if not api_key:
        raise KctlError(
            "An API key/token is required (--token, --key, or --from-json path/to/kaggle.json)."
        )

    if not username:
        if auth_type == "token":
            rn = runner or KaggleRunner()
            try:
                username = rn.resolve_token_username(api_key.strip())
            except Exception as exc:
                raise KctlError(str(exc)) from exc
        else:
            raise KctlError(
                "Both username and api_key are required for legacy auth (or pass --from-json / --token)."
            )

    return store.upsert_account(
        name=name,
        username=username.strip(),
        api_key=api_key.strip(),
        auth_type=auth_type,
        gpu_limit_hours=gpu_limit,
        gpu_used_hours=gpu_used,
        tags=tags or [],
        note=note,
    )


def test_account(store: Store, runner: KaggleRunner, name: str) -> dict[str, Any]:
    acc = _require_account(store, name, include_secret=True)
    res = runner.run(
        ["datasets", "list", "-m", "--csv", "--page", "1"],
        username=acc["username"],
        api_key=acc["api_key"],
        auth_type=acc["auth_type"],
        timeout_sec=30,
    )
    if not res.ok:
        raise KctlError(
            f"Auth test failed for account '{name}' ({acc['username']}).",
            details={"stderr": res.stderr.strip(), "stdout": res.stdout.strip()},
        )
    rows = parse_csv_output(res.stdout)
    return {
        "account": name,
        "username": acc["username"],
        "auth_ok": True,
        "sample_datasets_count": len(rows),
    }


def pick_account(
    store: Store, *, min_gpu: float = 0.0, tag: str | None = None
) -> dict[str, Any]:
    accounts = store.list_accounts(include_secret=False, tag=tag, only_enabled=True)
    eligible = [a for a in accounts if a["gpu_remaining_hours"] >= min_gpu]
    if not eligible:
        raise KctlError(
            f"No enabled account matches min_gpu>={min_gpu}h"
            + (f" and tag='{tag}'" if tag else ""),
            details={"total_enabled": len(accounts)},
        )
    # Prefer fewest active runs, then highest remaining GPU hours, then name
    eligible.sort(
        key=lambda a: (a.get("active_runs", 0), -a["gpu_remaining_hours"], a["name"])
    )
    chosen = eligible[0]
    return {
        "selected": chosen,
        "candidates_count": len(eligible),
    }


# ---- Quota Operations ----


def quota_status(store: Store, tag: str | None = None) -> dict[str, Any]:
    accounts = store.list_accounts(include_secret=False, tag=tag)
    enabled = [a for a in accounts if a["enabled"]]
    return {
        "summary": {
            "total_accounts": len(accounts),
            "enabled_accounts": len(enabled),
            "total_limit_hours": round(sum(a["gpu_limit_hours"] for a in enabled), 3),
            "total_used_hours": round(sum(a["gpu_used_hours"] for a in enabled), 3),
            "total_remaining_hours": round(
                sum(a["gpu_remaining_hours"] for a in enabled), 3
            ),
        },
        "accounts": [
            {
                "name": a["name"],
                "username": a["username"],
                "enabled": a["enabled"],
                "gpu_remaining_hours": a["gpu_remaining_hours"],
                "gpu_used_hours": a["gpu_used_hours"],
                "gpu_limit_hours": a["gpu_limit_hours"],
                "active_runs": a.get("active_runs", 0),
                "quota_reset_at": a["quota_reset_at"],
                "tags": a["tags"],
            }
            for a in accounts
        ],
    }


# ---- Dataset Operations ----


def dataset_list(
    store: Store,
    runner: KaggleRunner,
    *,
    account: str | None = None,
    mine: bool = True,
    search: str | None = None,
    page: int = 1,
) -> dict[str, Any]:
    targets = (
        [_require_account(store, account, include_secret=True)]
        if account
        else store.list_accounts(include_secret=True, only_enabled=True)
    )
    if not targets:
        raise KctlError("No enabled accounts available.")

    items: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for acc in targets:
        args = ["datasets", "list", "--csv", "--page", str(page)]
        if mine:
            args.append("-m")
        if search:
            args.extend(["-s", search])
        res = runner.run(
            args,
            username=acc["username"],
            api_key=acc["api_key"],
            auth_type=acc["auth_type"],
        )
        if not res.ok:
            errors.append({"account": acc["name"], "error": res.combined_output()})
            continue
        for row in parse_csv_output(res.stdout):
            row["account"] = acc["name"]
            items.append(row)

    if errors and not items and account:
        raise KctlError(
            f"Failed to list datasets for '{account}': {errors[0]['error']}"
        )
    return {"datasets": items, "errors": errors}


def dataset_push(
    store: Store,
    runner: KaggleRunner,
    *,
    path: str,
    account: str,
    slug: str | None = None,
    title: str | None = None,
    message: str = "Update via kctl",
    public: bool = False,
    dir_mode: str = "zip",
    keep_tabular: bool = False,
    mode: str = "auto",
) -> dict[str, Any]:
    acc = _require_account(store, account, include_secret=True)
    src_dir = Path(path).expanduser().resolve()
    if not src_dir.is_dir():
        raise KctlError(f"Dataset directory not found: {src_dir}")

    meta_path = src_dir / "dataset-metadata.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if slug:
        ds_slug = slug.split("/")[-1]
        ds_id = f"{acc['username']}/{slugify(ds_slug)}"
    elif meta.get("id"):
        # Ensure owner matches selected account
        ds_slug = str(meta["id"]).split("/")[-1]
        ds_id = f"{acc['username']}/{ds_slug}"
    else:
        ds_id = f"{acc['username']}/{slugify(src_dir.name)}"

    meta["id"] = ds_id
    meta["title"] = title or meta.get("title") or src_dir.name
    meta.setdefault("licenses", [{"name": "CC0-1.0"}])
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    action = mode
    if action == "auto":
        check = runner.run(
            ["datasets", "status", ds_id],
            username=acc["username"],
            api_key=acc["api_key"],
            auth_type=acc["auth_type"],
            timeout_sec=30,
        )
        action = "version" if check.ok else "create"

    if action == "version":
        args = ["datasets", "version", "-p", str(src_dir), "-m", message, "-r", dir_mode]
        if keep_tabular:
            args.append("-t")
    elif action == "create":
        args = ["datasets", "create", "-p", str(src_dir), "-r", dir_mode]
        if public:
            args.append("-u")
        if keep_tabular:
            args.append("-t")
    else:
        raise KctlError(f"Unsupported dataset push mode: {mode}")

    res = runner.run(
        args,
        username=acc["username"],
        api_key=acc["api_key"],
        auth_type=acc["auth_type"],
    )
    if not res.ok:
        raise KctlError(
            f"Dataset {action} failed for '{ds_id}' on account '{account}'.",
            details={"output": res.combined_output()},
        )
    return {
        "account": account,
        "dataset_ref": ds_id,
        "action": action,
        "path": str(src_dir),
        "output": res.combined_output(),
    }


def dataset_pull(
    store: Store,
    runner: KaggleRunner,
    *,
    dataset_ref: str,
    account: str,
    dest: str,
    unzip: bool = True,
) -> dict[str, Any]:
    acc = _require_account(store, account, include_secret=True)
    dest_dir = Path(dest).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    args = ["datasets", "download", "-d", dataset_ref, "-p", str(dest_dir)]
    if unzip:
        args.append("--unzip")
    res = runner.run(
        args,
        username=acc["username"],
        api_key=acc["api_key"],
        auth_type=acc["auth_type"],
    )
    if not res.ok:
        raise KctlError(
            f"Dataset pull failed for '{dataset_ref}'.",
            details={"output": res.combined_output()},
        )
    return {
        "account": account,
        "dataset_ref": dataset_ref,
        "dest": str(dest_dir),
        "output": res.combined_output(),
    }


def dataset_sync(
    store: Store,
    runner: KaggleRunner,
    *,
    dataset_ref: str,
    from_account: str,
    to_account: str,
    slug: str | None = None,
    title: str | None = None,
    public: bool = False,
    message: str = "Synced via kctl",
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="kctl_sync_") as tmp_dir:
        dataset_pull(
            store,
            runner,
            dataset_ref=dataset_ref,
            account=from_account,
            dest=tmp_dir,
            unzip=True,
        )
        default_slug = slug or dataset_ref.split("/")[-1]
        push_res = dataset_push(
            store,
            runner,
            path=tmp_dir,
            account=to_account,
            slug=default_slug,
            title=title or default_slug,
            message=message,
            public=public,
        )
    return {
        "from_account": from_account,
        "to_account": to_account,
        "source_ref": dataset_ref,
        "target_ref": push_res["dataset_ref"],
        "action": push_res["action"],
    }


# ---- Kernel / Notebook Operations ----


def kernel_list(
    store: Store,
    runner: KaggleRunner,
    *,
    account: str | None = None,
    mine: bool = True,
    search: str | None = None,
    page: int = 1,
) -> dict[str, Any]:
    targets = (
        [_require_account(store, account, include_secret=True)]
        if account
        else store.list_accounts(include_secret=True, only_enabled=True)
    )
    if not targets:
        raise KctlError("No enabled accounts available.")

    items: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for acc in targets:
        args = ["kernels", "list", "--csv", "--page", str(page)]
        if mine:
            args.append("-m")
        if search:
            args.extend(["-s", search])
        res = runner.run(
            args,
            username=acc["username"],
            api_key=acc["api_key"],
            auth_type=acc["auth_type"],
        )
        if not res.ok:
            errors.append({"account": acc["name"], "error": res.combined_output()})
            continue
        for row in parse_csv_output(res.stdout):
            row["account"] = acc["name"]
            items.append(row)

    if errors and not items and account:
        raise KctlError(
            f"Failed to list kernels for '{account}': {errors[0]['error']}"
        )
    return {"kernels": items, "errors": errors}


def _prepare_kernel_staging(
    source_path: Path,
    staging_dir: Path,
    *,
    username: str,
    slug: str | None,
    title: str | None,
    gpu: bool,
    tpu: bool,
    internet: bool,
    private: bool,
    datasets: list[str] | None,
    competitions: list[str] | None,
    kernels: list[str] | None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    code_file: str | None = None

    if source_path.is_file():
        shutil.copy2(source_path, staging_dir / source_path.name)
        code_file = source_path.name
        default_name = source_path.stem
    elif source_path.is_dir():
        for item in source_path.iterdir():
            if item.name in {".git", "__pycache__", ".venv", "venv"}:
                continue
            dst = staging_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dst)
            else:
                shutil.copy2(item, dst)
        existing_meta = staging_dir / "kernel-metadata.json"
        if existing_meta.is_file():
            meta = json.loads(existing_meta.read_text(encoding="utf-8"))
            code_file = meta.get("code_file")
        if not code_file:
            candidates = sorted(staging_dir.glob("*.ipynb")) + sorted(
                staging_dir.glob("*.py")
            )
            if not candidates:
                raise KctlError(
                    f"No .ipynb or .py file found in directory: {source_path}"
                )
            code_file = candidates[0].name
        default_name = source_path.name
    else:
        raise KctlError(f"Kernel source not found: {source_path}")

    ext = Path(code_file).suffix.lower()
    inferred_type = "notebook" if ext == ".ipynb" else "script"
    inferred_lang = "r" if ext == ".r" else "python"

    raw_slug = slug or (str(meta["id"]).split("/")[-1] if meta.get("id") else default_name)
    kernel_id = f"{username}/{slugify(raw_slug)}"
    kernel_title = title or meta.get("title") or default_name

    meta["id"] = kernel_id
    meta["title"] = kernel_title
    meta["code_file"] = code_file
    meta["language"] = meta.get("language", inferred_lang)
    meta["kernel_type"] = meta.get("kernel_type", inferred_type)
    meta["is_private"] = str(private).lower()
    meta["enable_gpu"] = str(gpu).lower()
    meta["enable_tpu"] = str(tpu).lower()
    meta["enable_internet"] = str(internet).lower()
    meta["dataset_sources"] = (
        datasets if datasets is not None else meta.get("dataset_sources", [])
    )
    meta["competition_sources"] = (
        competitions
        if competitions is not None
        else meta.get("competition_sources", [])
    )
    meta["kernel_sources"] = (
        kernels if kernels is not None else meta.get("kernel_sources", [])
    )

    (staging_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def kernel_run(
    store: Store,
    runner: KaggleRunner,
    *,
    source: str,
    account: str | None = None,
    min_gpu: float = 0.5,
    tag: str | None = None,
    slug: str | None = None,
    title: str | None = None,
    gpu: bool = False,
    tpu: bool = False,
    internet: bool = True,
    private: bool = True,
    datasets: list[str] | None = None,
    competitions: list[str] | None = None,
    kernels: list[str] | None = None,
    accelerator: str | None = None,
    timeout: int | None = None,
    no_run: bool = False,
    note: str = "",
) -> dict[str, Any]:
    if account:
        acc = _require_account(store, account, include_secret=True)
    else:
        picked = pick_account(store, min_gpu=min_gpu if gpu else 0.0, tag=tag)
        acc = _require_account(store, picked["selected"]["name"], include_secret=True)

    src_path = Path(source).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="kctl_kernel_") as tmp_dir:
        meta = _prepare_kernel_staging(
            src_path,
            Path(tmp_dir),
            username=acc["username"],
            slug=slug,
            title=title,
            gpu=gpu,
            tpu=tpu,
            internet=internet,
            private=private,
            datasets=datasets,
            competitions=competitions,
            kernels=kernels,
        )
        args = ["kernels", "push", "-p", tmp_dir]
        if accelerator:
            args.extend(["--accelerator", accelerator])
        if timeout is not None:
            args.extend(["-t", str(timeout)])
        if no_run:
            args.append("--no-run")

        res = runner.run(
            args,
            username=acc["username"],
            api_key=acc["api_key"],
            auth_type=acc["auth_type"],
        )

    if not res.ok:
        raise KctlError(
            f"Kernel push failed for '{meta['id']}' on account '{acc['name']}'.",
            details={"output": res.combined_output()},
        )

    run_record = store.create_run(
        account_name=acc["name"],
        kernel_ref=meta["id"],
        source_path=str(src_path),
        use_gpu=bool(gpu and not no_run),
        accelerator=accelerator or "",
        status="saved" if no_run else "submitted",
        note=note,
    )
    return {
        "run": run_record,
        "account": acc["name"],
        "kernel_ref": meta["id"],
        "output": res.combined_output(),
    }


def _resolve_target(
    store: Store, target: str, account: str | None
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    run = store.get_run(target)
    if run:
        acc = _require_account(store, run["account_name"], include_secret=True)
        return run, run["kernel_ref"], acc

    # Otherwise treat target as kernel_ref
    latest = store.get_latest_run_by_kernel(target, account_name=account)
    if account:
        acc = _require_account(store, account, include_secret=True)
        return latest, target, acc
    if latest:
        acc = _require_account(store, latest["account_name"], include_secret=True)
        return latest, target, acc

    # Match by username prefix
    owner = target.split("/")[0] if "/" in target else ""
    for a in store.list_accounts(include_secret=True):
        if a["username"] == owner:
            return None, target, a
    raise KctlError(
        f"Cannot resolve account for '{target}'. Pass --account <name> or use a run_id."
    )


def kernel_status(
    store: Store,
    runner: KaggleRunner,
    *,
    target: str,
    account: str | None = None,
    auto_deduct: bool = True,
) -> dict[str, Any]:
    """Single-shot status check (no polling). Auto-deducts estimated GPU hours on completion."""
    run, kernel_ref, acc = _resolve_target(store, target, account)
    res = runner.run(
        ["kernels", "status", kernel_ref],
        username=acc["username"],
        api_key=acc["api_key"],
        auth_type=acc["auth_type"],
        timeout_sec=30,
    )
    if not res.ok:
        raise KctlError(
            f"Failed to get status for '{kernel_ref}'.",
            details={"output": res.combined_output()},
        )

    status, failure_msg = parse_kernel_status(res.combined_output())
    deducted_hours = 0.0
    updated_run = run

    if run:
        finished_at = run["finished_at"]
        est_hours = run["estimated_gpu_hours"]
        quota_deducted = run["quota_deducted"]

        if status in TERMINAL_STATUSES:
            if not finished_at:
                finished_at = utc_now_iso()
            if run["use_gpu"] and not quota_deducted and auto_deduct:
                est_hours = _elapsed_hours(run["started_at"], finished_at)
                store.deduct_quota(
                    acc["name"],
                    est_hours,
                    reason=f"kernel {kernel_ref} ({status})",
                    run_id=run["id"],
                )
                quota_deducted = True
                deducted_hours = est_hours

        updated_run = store.update_run_status(
            run["id"],
            status=status,
            failure_message=failure_msg,
            finished_at=finished_at,
            estimated_gpu_hours=est_hours,
            quota_deducted=quota_deducted,
        )

    return {
        "account": acc["name"],
        "kernel_ref": kernel_ref,
        "status": status,
        "failure_message": failure_msg,
        "raw": res.combined_output(),
        "deducted_gpu_hours": deducted_hours,
        "run": updated_run,
    }


def kernel_output(
    store: Store,
    runner: KaggleRunner,
    *,
    target: str,
    dest: str,
    account: str | None = None,
) -> dict[str, Any]:
    run, kernel_ref, acc = _resolve_target(store, target, account)
    dest_dir = Path(dest).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    res = runner.run(
        ["kernels", "output", kernel_ref, "-p", str(dest_dir)],
        username=acc["username"],
        api_key=acc["api_key"],
        auth_type=acc["auth_type"],
    )
    if not res.ok:
        raise KctlError(
            f"Failed to download output for '{kernel_ref}'.",
            details={"output": res.combined_output()},
        )
    files = sorted(str(p.relative_to(dest_dir)) for p in dest_dir.rglob("*") if p.is_file())
    return {
        "account": acc["name"],
        "kernel_ref": kernel_ref,
        "run_id": run["id"] if run else None,
        "dest": str(dest_dir),
        "files": files,
        "output": res.combined_output(),
    }


def kernel_pull(
    store: Store,
    runner: KaggleRunner,
    *,
    kernel_ref: str,
    dest: str,
    account: str,
    metadata: bool = True,
) -> dict[str, Any]:
    acc = _require_account(store, account, include_secret=True)
    dest_dir = Path(dest).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    args = ["kernels", "pull", kernel_ref, "-p", str(dest_dir)]
    if metadata:
        args.append("-m")
    res = runner.run(
        args,
        username=acc["username"],
        api_key=acc["api_key"],
        auth_type=acc["auth_type"],
    )
    if not res.ok:
        raise KctlError(
            f"Failed to pull kernel '{kernel_ref}'.",
            details={"output": res.combined_output()},
        )
    return {
        "account": account,
        "kernel_ref": kernel_ref,
        "dest": str(dest_dir),
        "output": res.combined_output(),
    }
