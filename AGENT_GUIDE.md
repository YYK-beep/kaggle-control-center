# kctl Agent Guide

Use `kctl` to manage multiple Kaggle accounts, track GPU quota, upload/sync datasets, and dispatch/monitor notebooks.

## Contract
- Always pass `--json` (before or after subcommands).
- Success (exit code `0`): `{"ok": true, "data": ...}`
- Failure (exit code `1`): `{"ok": false, "error": "...", "details": {...}}`
- Every command is **single-shot and stateless** (no background daemon, no polling loop).

## Core Commands

### 1. Fleet Overview & Account Selection
```bash
kctl status --json
kctl account list --json
kctl account pick --min-gpu 1.0 --json
kctl account test <name> --json
```

### 2. Quota Management
```bash
kctl quota status --json
kctl quota set <name> --remaining <hours> --json
kctl quota deduct <name> <hours> --reason "..." --json
kctl quota reset --all --json
```

### 3. Datasets
```bash
kctl dataset list --json
kctl dataset list -a <account> --json
kctl dataset push <local_dir> -a <account> [--slug <slug>] [-m "<msg>"] --json
kctl dataset pull <owner/slug> -a <account> -o <dest_dir> --json
kctl dataset sync <owner/slug> --from <acc_a> --to <acc_b> --json
```

### 4. Notebooks / Kernels
```bash
# Push & run a single .py/.ipynb file or a directory.
# Omit -a to auto-pick the enabled account with fewest active runs & most GPU quota.
kctl kernel run <file_or_dir> --gpu [--min-gpu 1.0] [--dataset <owner/slug>] [--accelerator NvidiaTeslaT4] --json

# Single-shot status check (auto-deducts estimated GPU hours once upon completion)
kctl kernel status <run_id_or_kernel_ref> --json

# Download outputs & logs
kctl kernel output <run_id_or_kernel_ref> -o <dest_dir> --json

# List local tracked runs
kctl kernel runs --json
```

## Recommended Agent Loop
1. `kctl status --json` -> check remaining GPU quota and active runs.
2. `kctl account pick --min-gpu <h> --json` -> pick target account (or omit `-a` in `kernel run`).
3. If needed, `kctl dataset push <dir> -a <acc> --json` to upload training data.
4. `kctl kernel run <script_or_nb> -a <acc> --gpu --dataset <ref> --json` -> capture `data.run.id`.
5. Later, call `kctl kernel status <run_id> --json` once to check state (`queued` | `running` | `complete` | `error` | `cancelled`).
6. When `status == "complete"`, call `kctl kernel output <run_id> -o <dir> --json`.
