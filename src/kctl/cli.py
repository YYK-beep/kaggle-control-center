"""Ultra-lightweight, agent-friendly CLI for multi-account Kaggle management."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import __version__, ops
from .runner import KaggleRunner
from .store import Store


def _print_table(headers: list[str], rows: list[list[Any]]) -> None:
    if not rows:
        print("(empty)")
        return
    str_rows = [[str(c) for c in r] for r in rows]
    widths = [
        max(len(h), *(len(r[i]) for r in str_rows)) for i, h in enumerate(headers)
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for r in str_rows:
        print(fmt.format(*r))


def _emit(as_json: bool, data: Any, human_fn: Any = None) -> int:
    if as_json:
        print(json.dumps({"ok": True, "data": data}, ensure_ascii=False, indent=2))
    elif human_fn:
        human_fn(data)
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def _emit_error(as_json: bool, message: str, details: dict[str, Any] | None = None) -> int:
    if as_json:
        payload: dict[str, Any] = {"ok": False, "error": message}
        if details:
            payload["details"] = details
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"ERROR: {message}", file=sys.stderr)
        if details:
            for k, v in details.items():
                if v:
                    print(f"  {k}: {v}", file=sys.stderr)
    return 1


def _add_json_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Output machine-readable JSON",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kctl",
        description="Ultra-lightweight local multi-account Kaggle CLI control center.",
    )
    parser.add_argument("--version", action="version", version=f"kctl {__version__}")
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="Output machine-readable JSON",
    )

    sub = parser.add_subparsers(dest="group", required=True)

    # ---- top-level `status` (fleet overview) ----
    p_overview = sub.add_parser(
        "status", help="Quick fleet overview (accounts, GPU quota, recent runs)"
    )
    _add_json_flag(p_overview)

    # ---- `account` ----
    p_acc = sub.add_parser("account", aliases=["acc"], help="Manage Kaggle accounts")
    acc_sub = p_acc.add_subparsers(dest="cmd", required=True)

    p = acc_sub.add_parser("add", help="Add or update a Kaggle account")
    p.add_argument("name", help="Local account alias (e.g. acc1, main)")
    p.add_argument("--username", "-u", help="Kaggle username (auto-detected for KGAT_ tokens)")
    p.add_argument("--key", "-k", "--token", "-t", dest="key", help="Kaggle API key or KGAT_ API token")
    p.add_argument("--from-json", help="Import username & key from kaggle.json")
    p.add_argument(
        "--auth-type",
        choices=["legacy", "token"],
        default="legacy",
        help="Credential type (legacy=username+key, token=KAGGLE_API_TOKEN)",
    )
    p.add_argument("--gpu-limit", type=float, default=30.0, help="Weekly GPU hours limit")
    p.add_argument("--gpu-used", type=float, default=0.0, help="Already used GPU hours")
    p.add_argument("--tag", action="append", default=[], help="Tag (repeatable)")
    p.add_argument("--note", default="", help="Optional note")
    _add_json_flag(p)

    p = acc_sub.add_parser("list", aliases=["ls"], help="List accounts")
    p.add_argument("--tag", help="Filter by tag")
    p.add_argument("--enabled-only", action="store_true", help="Show only enabled accounts")
    _add_json_flag(p)

    p = acc_sub.add_parser("remove", aliases=["rm"], help="Remove an account")
    p.add_argument("name", help="Account alias")
    _add_json_flag(p)

    p = acc_sub.add_parser("enable", help="Enable an account")
    p.add_argument("name", help="Account alias")
    _add_json_flag(p)

    p = acc_sub.add_parser("disable", help="Disable an account")
    p.add_argument("name", help="Account alias")
    _add_json_flag(p)

    p = acc_sub.add_parser("test", help="Verify account credentials against Kaggle API")
    p.add_argument("name", help="Account alias")
    _add_json_flag(p)

    p = acc_sub.add_parser(
        "pick", help="Select the best available account by GPU quota & load"
    )
    p.add_argument("--min-gpu", type=float, default=0.0, help="Minimum remaining GPU hours")
    p.add_argument("--tag", help="Require account tag")
    _add_json_flag(p)

    # ---- `quota` ----
    p_q = sub.add_parser("quota", help="Manage local GPU quota tracking")
    q_sub = p_q.add_subparsers(dest="cmd", required=True)

    p = q_sub.add_parser("status", help="Show GPU quota across all accounts")
    p.add_argument("--tag", help="Filter by tag")
    _add_json_flag(p)

    p = q_sub.add_parser("set", help="Calibrate an account's GPU quota")
    p.add_argument("name", help="Account alias")
    p.add_argument("--remaining", type=float, help="Set remaining GPU hours")
    p.add_argument("--used", type=float, help="Set used GPU hours")
    p.add_argument("--limit", type=float, help="Set weekly GPU limit hours")
    p.add_argument("--reason", default="manual calibration", help="Log reason")
    _add_json_flag(p)

    p = q_sub.add_parser("deduct", help="Deduct GPU hours from an account")
    p.add_argument("name", help="Account alias")
    p.add_argument("hours", type=float, help="Hours to deduct")
    p.add_argument("--reason", default="manual deduct", help="Log reason")
    _add_json_flag(p)

    p = q_sub.add_parser("reset", help="Reset weekly GPU usage to 0")
    p.add_argument("name", nargs="?", help="Account alias (omit with --all)")
    p.add_argument("--all", action="store_true", help="Reset all accounts")
    _add_json_flag(p)

    p = q_sub.add_parser("logs", help="Show recent quota change logs")
    p.add_argument("--account", "-a", help="Filter by account")
    p.add_argument("--limit", type=int, default=20, help="Max entries")
    _add_json_flag(p)

    # ---- `dataset` ----
    p_ds = sub.add_parser("dataset", aliases=["ds"], help="Manage Kaggle datasets")
    ds_sub = p_ds.add_subparsers(dest="cmd", required=True)

    p = ds_sub.add_parser("list", aliases=["ls"], help="List datasets")
    p.add_argument("--account", "-a", help="Account alias (omit to list across all enabled)")
    p.add_argument("--all", dest="mine", action="store_false", default=True, help="Search public datasets instead of --mine")
    p.add_argument("--search", "-s", help="Search query")
    p.add_argument("--page", type=int, default=1, help="Page number")
    _add_json_flag(p)

    p = ds_sub.add_parser("push", help="Create or update a dataset on an account")
    p.add_argument("path", help="Local folder containing dataset files")
    p.add_argument("--account", "-a", required=True, help="Target account alias")
    p.add_argument("--slug", help="Dataset slug (defaults to folder name)")
    p.add_argument("--title", help="Dataset title")
    p.add_argument("--message", "-m", default="Update via kctl", help="Version message")
    p.add_argument("--public", action="store_true", help="Create as public dataset")
    p.add_argument("--dir-mode", choices=["skip", "zip", "tar"], default="zip")
    p.add_argument("--keep-tabular", action="store_true")
    p.add_argument("--mode", choices=["auto", "create", "version"], default="auto")
    _add_json_flag(p)

    p = ds_sub.add_parser("pull", help="Download a dataset")
    p.add_argument("dataset_ref", help="Dataset ref (owner/slug)")
    p.add_argument("--account", "-a", required=True, help="Account alias")
    p.add_argument("--out", "-o", required=True, help="Destination directory")
    p.add_argument("--no-unzip", action="store_true", help="Keep downloaded zip archive")
    _add_json_flag(p)

    p = ds_sub.add_parser("sync", help="Copy a dataset from one account to another")
    p.add_argument("dataset_ref", help="Source dataset ref (owner/slug)")
    p.add_argument("--from", dest="from_account", required=True, help="Source account alias")
    p.add_argument("--to", dest="to_account", required=True, help="Target account alias")
    p.add_argument("--slug", help="Target dataset slug")
    p.add_argument("--title", help="Target dataset title")
    p.add_argument("--public", action="store_true")
    p.add_argument("--message", "-m", default="Synced via kctl")
    _add_json_flag(p)

    # ---- `kernel` ----
    p_kn = sub.add_parser("kernel", aliases=["nb", "run"], help="Manage & dispatch notebooks/kernels")
    kn_sub = p_kn.add_subparsers(dest="cmd", required=True)

    p = kn_sub.add_parser("list", aliases=["ls"], help="List kernels on Kaggle")
    p.add_argument("--account", "-a", help="Account alias (omit to list across all enabled)")
    p.add_argument("--all", dest="mine", action="store_false", default=True)
    p.add_argument("--search", "-s", help="Search query")
    p.add_argument("--page", type=int, default=1)
    _add_json_flag(p)

    p = kn_sub.add_parser("push", aliases=["run"], help="Push & run a script/notebook (auto-picks account if omitted)")
    p.add_argument("source", help="Path to .py/.ipynb file or kernel directory")
    p.add_argument("--account", "-a", help="Account alias (omit to auto-pick best GPU account)")
    p.add_argument("--min-gpu", type=float, default=0.5, help="Min remaining GPU hours when auto-picking")
    p.add_argument("--tag", help="Account tag filter when auto-picking")
    p.add_argument("--slug", help="Kernel slug")
    p.add_argument("--title", help="Kernel title")
    p.add_argument("--gpu", action="store_true", help="Enable GPU")
    p.add_argument("--tpu", action="store_true", help="Enable TPU")
    p.add_argument("--no-internet", action="store_true", help="Disable internet")
    p.add_argument("--public", action="store_true", help="Make kernel public")
    p.add_argument("--dataset", action="append", dest="datasets", help="Attach dataset ref (repeatable)")
    p.add_argument("--competition", action="append", dest="competitions", help="Attach competition slug (repeatable)")
    p.add_argument("--kernel-source", action="append", dest="kernels", help="Attach kernel ref (repeatable)")
    p.add_argument("--accelerator", help="Accelerator type (e.g. NvidiaTeslaT4, TpuV5E8)")
    p.add_argument("--timeout", type=int, help="Run timeout in seconds")
    p.add_argument("--no-run", action="store_true", help="Quick Save without executing")
    p.add_argument("--note", default="", help="Optional run note")
    _add_json_flag(p)

    p = kn_sub.add_parser("status", help="Single-shot status check (no polling)")
    p.add_argument("target", help="Local run_id (r_xxxx) or kernel_ref (owner/slug)")
    p.add_argument("--account", "-a", help="Account alias (optional if run_id or owner matches)")
    p.add_argument("--no-deduct", action="store_true", help="Do not auto-deduct GPU quota on completion")
    _add_json_flag(p)

    p = kn_sub.add_parser("output", help="Download kernel output files & logs")
    p.add_argument("target", help="Local run_id (r_xxxx) or kernel_ref (owner/slug)")
    p.add_argument("--out", "-o", required=True, help="Destination directory")
    p.add_argument("--account", "-a", help="Account alias")
    _add_json_flag(p)

    p = kn_sub.add_parser("pull", help="Pull kernel source code")
    p.add_argument("kernel_ref", help="Kernel ref (owner/slug)")
    p.add_argument("--account", "-a", required=True, help="Account alias")
    p.add_argument("--out", "-o", required=True, help="Destination directory")
    p.add_argument("--no-metadata", action="store_true")
    _add_json_flag(p)

    p = kn_sub.add_parser("runs", help="List locally tracked kernel runs")
    p.add_argument("--account", "-a", help="Filter by account")
    p.add_argument("--status", help="Filter by status")
    p.add_argument("--limit", type=int, default=30)
    _add_json_flag(p)

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    store: Store | None = None,
    runner: KaggleRunner | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "as_json", False))
    st = store or Store()
    rn = runner or KaggleRunner()

    try:
        group = args.group

        if group == "status":
            q = ops.quota_status(st)
            runs = st.list_runs(limit=10)
            data = {"quota": q, "recent_runs": runs}

            def _show(d: dict[str, Any]) -> None:
                s = d["quota"]["summary"]
                print(
                    f"Accounts: {s['enabled_accounts']}/{s['total_accounts']} enabled | "
                    f"GPU Remaining: {s['total_remaining_hours']}h / {s['total_limit_hours']}h"
                )
                _print_table(
                    ["ACCOUNT", "USER", "ENABLED", "GPU_REM(h)", "GPU_USED(h)", "ACTIVE", "TAGS"],
                    [
                        [
                            a["name"],
                            a["username"],
                            "yes" if a["enabled"] else "no",
                            a["gpu_remaining_hours"],
                            a["gpu_used_hours"],
                            a["active_runs"],
                            ",".join(a["tags"]),
                        ]
                        for a in d["quota"]["accounts"]
                    ],
                )
                if d["recent_runs"]:
                    print("\nRecent runs:")
                    _print_table(
                        ["RUN_ID", "ACCOUNT", "KERNEL", "GPU", "STATUS", "STARTED"],
                        [
                            [
                                r["id"],
                                r["account_name"],
                                r["kernel_ref"],
                                "yes" if r["use_gpu"] else "no",
                                r["status"],
                                r["started_at"],
                            ]
                            for r in d["recent_runs"]
                        ],
                    )

            return _emit(as_json, data, _show)

        # ---- account ----
        if group in ("account", "acc"):
            cmd = args.cmd
            if cmd == "add":
                acc = ops.add_account(
                    st,
                    name=args.name,
                    username=args.username,
                    api_key=args.key,
                    from_json=args.from_json,
                    auth_type=args.auth_type,
                    gpu_limit=args.gpu_limit,
                    gpu_used=args.gpu_used,
                    tags=args.tag,
                    note=args.note,
                    runner=rn,
                )
                return _emit(
                    as_json,
                    acc,
                    lambda a: print(
                        f"Saved account '{a['name']}' (user={a['username']}, gpu={a['gpu_remaining_hours']}/{a['gpu_limit_hours']}h)"
                    ),
                )
            if cmd in ("list", "ls"):
                accs = st.list_accounts(tag=args.tag, only_enabled=args.enabled_only)
                return _emit(
                    as_json,
                    accs,
                    lambda rows: _print_table(
                        ["NAME", "USERNAME", "AUTH", "ENABLED", "GPU_REM(h)", "ACTIVE", "TAGS", "KEY"],
                        [
                            [
                                a["name"],
                                a["username"],
                                a["auth_type"],
                                "yes" if a["enabled"] else "no",
                                f"{a['gpu_remaining_hours']}/{a['gpu_limit_hours']}",
                                a["active_runs"],
                                ",".join(a["tags"]),
                                a["api_key_masked"],
                            ]
                            for a in rows
                        ],
                    ),
                )
            if cmd in ("remove", "rm"):
                removed = st.remove_account(args.name)
                if not removed:
                    raise ops.KctlError(f"Account '{args.name}' not found.")
                return _emit(
                    as_json,
                    {"removed": args.name},
                    lambda d: print(f"Removed account '{d['removed']}'."),
                )
            if cmd in ("enable", "disable"):
                acc = st.set_account_enabled(args.name, cmd == "enable")
                if not acc:
                    raise ops.KctlError(f"Account '{args.name}' not found.")
                return _emit(
                    as_json,
                    acc,
                    lambda a: print(f"Account '{a['name']}' enabled={a['enabled']}."),
                )
            if cmd == "test":
                res = ops.test_account(st, rn, args.name)
                return _emit(
                    as_json,
                    res,
                    lambda d: print(
                        f"OK: '{d['account']}' ({d['username']}) authenticated."
                    ),
                )
            if cmd == "pick":
                res = ops.pick_account(st, min_gpu=args.min_gpu, tag=args.tag)
                return _emit(
                    as_json,
                    res,
                    lambda d: print(
                        f"{d['selected']['name']} (user={d['selected']['username']}, "
                        f"gpu_rem={d['selected']['gpu_remaining_hours']}h, "
                        f"active={d['selected']['active_runs']})"
                    ),
                )

        # ---- quota ----
        if group == "quota":
            cmd = args.cmd
            if cmd == "status":
                q = ops.quota_status(st, tag=args.tag)
                return _emit(
                    as_json,
                    q,
                    lambda d: (
                        print(
                            f"Total GPU Remaining: {d['summary']['total_remaining_hours']}h / {d['summary']['total_limit_hours']}h"
                        ),
                        _print_table(
                            ["ACCOUNT", "ENABLED", "REMAINING(h)", "USED(h)", "LIMIT(h)", "ACTIVE", "RESET_AT"],
                            [
                                [
                                    a["name"],
                                    "yes" if a["enabled"] else "no",
                                    a["gpu_remaining_hours"],
                                    a["gpu_used_hours"],
                                    a["gpu_limit_hours"],
                                    a["active_runs"],
                                    a["quota_reset_at"],
                                ]
                                for a in d["accounts"]
                            ],
                        ),
                    ),
                )
            if cmd == "set":
                acc = st.set_quota(
                    args.name,
                    remaining=args.remaining,
                    used=args.used,
                    limit=args.limit,
                    reason=args.reason,
                )
                return _emit(
                    as_json,
                    acc,
                    lambda a: print(
                        f"Quota updated for '{a['name']}': {a['gpu_remaining_hours']}h remaining / {a['gpu_limit_hours']}h limit"
                    ),
                )
            if cmd == "deduct":
                acc = st.deduct_quota(args.name, args.hours, reason=args.reason)
                return _emit(
                    as_json,
                    acc,
                    lambda a: print(
                        f"Deducted {args.hours}h from '{a['name']}': {a['gpu_remaining_hours']}h remaining"
                    ),
                )
            if cmd == "reset":
                if not args.name and not args.all:
                    raise ops.KctlError("Specify an account name or pass --all.")
                res = st.reset_quota(None if args.all else args.name)
                return _emit(
                    as_json,
                    res,
                    lambda rows: print(f"Reset GPU quota for {len(rows)} account(s)."),
                )
            if cmd == "logs":
                logs = st.list_quota_logs(account_name=args.account, limit=args.limit)
                return _emit(
                    as_json,
                    logs,
                    lambda rows: _print_table(
                        ["ID", "ACCOUNT", "DELTA(h)", "RUN_ID", "REASON", "TIME"],
                        [
                            [
                                r["id"],
                                r["account_name"],
                                f"{r['delta_hours']:+.3f}",
                                r["run_id"],
                                r["reason"],
                                r["created_at"],
                            ]
                            for r in rows
                        ],
                    ),
                )

        # ---- dataset ----
        if group in ("dataset", "ds"):
            cmd = args.cmd
            if cmd in ("list", "ls"):
                res = ops.dataset_list(
                    st, rn, account=args.account, mine=args.mine, search=args.search, page=args.page
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: _print_table(
                        ["ACCOUNT", "REF", "TITLE", "SIZE", "LAST_UPDATED"],
                        [
                            [
                                r.get("account", ""),
                                r.get("ref", ""),
                                r.get("title", ""),
                                r.get("size", ""),
                                r.get("lastUpdated", ""),
                            ]
                            for r in d["datasets"]
                        ],
                    ),
                )
            if cmd == "push":
                res = ops.dataset_push(
                    st,
                    rn,
                    path=args.path,
                    account=args.account,
                    slug=args.slug,
                    title=args.title,
                    message=args.message,
                    public=args.public,
                    dir_mode=args.dir_mode,
                    keep_tabular=args.keep_tabular,
                    mode=args.mode,
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: print(
                        f"Dataset {d['action']} OK: {d['dataset_ref']} (account={d['account']})"
                    ),
                )
            if cmd == "pull":
                res = ops.dataset_pull(
                    st,
                    rn,
                    dataset_ref=args.dataset_ref,
                    account=args.account,
                    dest=args.out,
                    unzip=not args.no_unzip,
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: print(f"Downloaded {d['dataset_ref']} -> {d['dest']}"),
                )
            if cmd == "sync":
                res = ops.dataset_sync(
                    st,
                    rn,
                    dataset_ref=args.dataset_ref,
                    from_account=args.from_account,
                    to_account=args.to_account,
                    slug=args.slug,
                    title=args.title,
                    public=args.public,
                    message=args.message,
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: print(
                        f"Synced {d['source_ref']} ({d['from_account']}) -> {d['target_ref']} ({d['to_account']})"
                    ),
                )

        # ---- kernel ----
        if group in ("kernel", "nb", "run"):
            cmd = args.cmd
            if cmd in ("list", "ls"):
                res = ops.kernel_list(
                    st, rn, account=args.account, mine=args.mine, search=args.search, page=args.page
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: _print_table(
                        ["ACCOUNT", "REF", "TITLE", "AUTHOR", "LAST_RUN"],
                        [
                            [
                                r.get("account", ""),
                                r.get("ref", ""),
                                r.get("title", ""),
                                r.get("author", ""),
                                r.get("lastRunTime", ""),
                            ]
                            for r in d["kernels"]
                        ],
                    ),
                )
            if cmd in ("push", "run"):
                res = ops.kernel_run(
                    st,
                    rn,
                    source=args.source,
                    account=args.account,
                    min_gpu=args.min_gpu,
                    tag=args.tag,
                    slug=args.slug,
                    title=args.title,
                    gpu=args.gpu,
                    tpu=args.tpu,
                    internet=not args.no_internet,
                    private=not args.public,
                    datasets=args.datasets,
                    competitions=args.competitions,
                    kernels=args.kernels,
                    accelerator=args.accelerator,
                    timeout=args.timeout,
                    no_run=args.no_run,
                    note=args.note,
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: print(
                        f"Submitted {d['kernel_ref']} on '{d['account']}' (run_id={d['run']['id']}, gpu={d['run']['use_gpu']})"
                    ),
                )
            if cmd == "status":
                res = ops.kernel_status(
                    st,
                    rn,
                    target=args.target,
                    account=args.account,
                    auto_deduct=not args.no_deduct,
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: print(
                        f"{d['kernel_ref']} [{d['account']}]: {d['status']}"
                        + (
                            f" (deducted {d['deducted_gpu_hours']}h GPU)"
                            if d["deducted_gpu_hours"]
                            else ""
                        )
                        + (f" | error: {d['failure_message']}" if d["failure_message"] else "")
                    ),
                )
            if cmd == "output":
                res = ops.kernel_output(
                    st, rn, target=args.target, dest=args.out, account=args.account
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: print(
                        f"Downloaded {len(d['files'])} file(s) from {d['kernel_ref']} -> {d['dest']}"
                    ),
                )
            if cmd == "pull":
                res = ops.kernel_pull(
                    st,
                    rn,
                    kernel_ref=args.kernel_ref,
                    dest=args.out,
                    account=args.account,
                    metadata=not args.no_metadata,
                )
                return _emit(
                    as_json,
                    res,
                    lambda d: print(f"Pulled {d['kernel_ref']} -> {d['dest']}"),
                )
            if cmd == "runs":
                rows = st.list_runs(
                    account_name=args.account, status=args.status, limit=args.limit
                )
                return _emit(
                    as_json,
                    rows,
                    lambda items: _print_table(
                        ["RUN_ID", "ACCOUNT", "KERNEL", "GPU", "STATUS", "EST_GPU(h)", "STARTED"],
                        [
                            [
                                r["id"],
                                r["account_name"],
                                r["kernel_ref"],
                                "yes" if r["use_gpu"] else "no",
                                r["status"],
                                r["estimated_gpu_hours"],
                                r["started_at"],
                            ]
                            for r in items
                        ],
                    ),
                )

        raise ops.KctlError(f"Unknown command: {group}")
    except (ops.KctlError, KeyError, ValueError) as exc:
        details = exc.details if isinstance(exc, ops.KctlError) else None
        return _emit_error(as_json, str(exc), details)


if __name__ == "__main__":
    raise SystemExit(main())
