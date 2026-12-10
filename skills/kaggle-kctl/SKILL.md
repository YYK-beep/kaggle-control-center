---
name: kaggle-kctl
description: >-
  Manage multiple local Kaggle accounts, weekly GPU quota, datasets, and
  notebooks/kernels via the ultra-lightweight `kctl` CLI. Use whenever the user
  mentions Kaggle, kctl, Kaggle GPU quota, uploading/syncing Kaggle datasets,
  pushing/running Kaggle notebooks or training scripts, checking Kaggle run
  status, or downloading Kaggle outputs.
---

# Kaggle Multi-Account Control Center (`kctl`)

Use the locally installed `kctl` CLI for **all** Kaggle operations instead of calling the raw `kaggle` CLI directly or editing `~/.kaggle/kaggle.json`.

## Hard Rules
1. **Always pass `--json`** so output is deterministic (`{"ok": true, "data": ...}` or `{"ok": false, "error": ...}`).
2. **Never modify `~/.kaggle/kaggle.json`** and never print or commit `~/.kctl/state.db` or API tokens.
3. **Never poll in a loop**: `kctl kernel status` is intentionally single-shot. Check once when needed; it automatically deducts estimated GPU hours once upon completion.
4. **Auto-pick accounts for GPU jobs**: omit `-a` in `kctl kernel run` (or run `kctl account pick --min-gpu <h> --json`) to automatically select the enabled account with the fewest active runs and most remaining GPU quota.

## Core Commands

### Fleet Status & Account Management
```bash
kctl status --json
kctl account list --json
kctl account pick --min-gpu 1.0 --json
kctl account add <alias> --token <KGAT_token> --tag gpu --json
kctl account test <alias> --json
```

### GPU Quota Tracking
```bash
kctl quota status --json
kctl quota set <alias> --remaining <hours> --json
kctl quota deduct <alias> <hours> --reason "<reason>" --json
kctl quota reset --all --json
```

### Datasets
```bash
kctl dataset list --json
kctl dataset push <local_dir> -a <alias> [--slug <slug>] [-m "<msg>"] [--public] --json
kctl dataset pull <owner/slug> -a <alias> -o <dest_dir> --json
kctl dataset sync <owner/slug> --from <acc_a> --to <acc_b> --json
```

### Notebooks / Training Runs
```bash
kctl kernel run <file_or_dir> --gpu [--min-gpu 1.0] [--dataset <owner/slug>] [--accelerator NvidiaTeslaT4] --json
kctl kernel status <run_id_or_kernel_ref> --json
kctl kernel output <run_id_or_kernel_ref> -o <dest_dir> --json
kctl kernel runs --json
```

## Standard Agent Workflow
1. Run `kctl status --json` to inspect remaining GPU quota and active runs.
2. Upload data with `kctl dataset push` if needed (for large private datasets shared across accounts, prefer adding the other account as a Kaggle Collaborator for zero local bandwidth).
3. Submit training with `kctl kernel run <script_or_nb> --gpu ... --json` and record `data.run.id`.
4. Check progress on demand with `kctl kernel status <run_id> --json`.
5. Once `status == "complete"`, fetch artifacts with `kctl kernel output <run_id> -o <dest_dir> --json`.
