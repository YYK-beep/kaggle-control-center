"""Unit tests for kctl (using temporary SQLite store and mocked KaggleRunner)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from kctl.cli import main as cli_main
from kctl.runner import CommandResult, parse_csv_output, parse_kernel_status
from kctl.store import Store


class FakeRunner:
    """In-memory mock for KaggleRunner that records invocations."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.handlers: list[Any] = []
        self.existing_datasets: set[str] = set()
        self.kernel_statuses: dict[str, str] = {}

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
        self.calls.append(
            {
                "args": list(args),
                "username": username,
                "api_key": api_key,
                "auth_type": auth_type,
            }
        )

        # datasets list
        if args[:2] == ["datasets", "list"]:
            csv_out = (
                "ref,title,size,lastUpdated\n"
                f"{username}/sample-ds,Sample DS,10MB,2026-12-01\n"
            )
            return CommandResult(0, csv_out, "", ["kaggle", *args])

        # datasets status
        if args[:2] == ["datasets", "status"]:
            ds_id = args[2]
            if ds_id in self.existing_datasets:
                return CommandResult(0, "ready", "", ["kaggle", *args])
            return CommandResult(1, "", "404 Not Found", ["kaggle", *args])

        # datasets create / version
        if args[:2] == ["datasets", "create"]:
            p_idx = args.index("-p") + 1
            meta = json.loads(
                (Path(args[p_idx]) / "dataset-metadata.json").read_text(encoding="utf-8")
            )
            self.existing_datasets.add(meta["id"])
            return CommandResult(
                0, f"Dataset created: {meta['id']}", "", ["kaggle", *args]
            )
        if args[:2] == ["datasets", "version"]:
            return CommandResult(0, "Dataset version created", "", ["kaggle", *args])

        # datasets download
        if args[:2] == ["datasets", "download"]:
            p_idx = args.index("-p") + 1
            dest = Path(args[p_idx])
            (dest / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            return CommandResult(0, "Downloaded", "", ["kaggle", *args])

        # kernels list
        if args[:2] == ["kernels", "list"]:
            csv_out = (
                "ref,title,author,lastRunTime\n"
                f"{username}/train-nb,Train NB,{username},2026-12-09\n"
            )
            return CommandResult(0, csv_out, "", ["kaggle", *args])

        # kernels push
        if args[:2] == ["kernels", "push"]:
            p_idx = args.index("-p") + 1
            meta = json.loads(
                (Path(args[p_idx]) / "kernel-metadata.json").read_text(encoding="utf-8")
            )
            self.kernel_statuses[meta["id"]] = 'has status "KernelWorkerStatus.RUNNING"'
            return CommandResult(
                0,
                f"Kernel version 1 successfully pushed. {meta['id']}",
                "",
                ["kaggle", *args],
            )

        # kernels status
        if args[:2] == ["kernels", "status"]:
            ref = args[2]
            status_str = self.kernel_statuses.get(
                ref, 'has status "KernelWorkerStatus.COMPLETE"'
            )
            return CommandResult(0, f"{ref} {status_str}", "", ["kaggle", *args])

        # kernels output
        if args[:2] == ["kernels", "output"]:
            p_idx = args.index("-p") + 1
            dest = Path(args[p_idx])
            (dest / "metrics.json").write_text('{"acc": 0.95}', encoding="utf-8")
            return CommandResult(0, "Output files downloaded", "", ["kaggle", *args])

        return CommandResult(0, "OK", "", ["kaggle", *args])


class KctlTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="kctl_test_")
        self.tmp_path = Path(self._tmp.name)
        self.store = Store(home_dir=self.tmp_path / "home")
        self.runner = FakeRunner()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_json(self, argv: list[str]) -> tuple[int, dict[str, Any]]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(argv, store=self.store, runner=self.runner)
        return code, json.loads(buf.getvalue())

    def test_parsers(self) -> None:
        rows = parse_csv_output("Warning: something\nref,title\nu/a,Title A\n")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ref"], "u/a")

        st, err = parse_kernel_status(
            'alice/demo has status "KernelWorkerStatus.ERROR"\nFailure message: OOM'
        )
        self.assertEqual(st, "error")
        self.assertEqual(err, "OOM")

    def test_account_and_pick_and_quota(self) -> None:
        # Import from kaggle.json
        kj = self.tmp_path / "kaggle.json"
        kj.write_text(json.dumps({"username": "alice", "key": "secret_alice_12345"}), encoding="utf-8")

        code, res = self.run_json(
            ["account", "add", "acc1", "--from-json", str(kj), "--gpu-used", "10", "--tag", "gpu", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["gpu_remaining_hours"], 20.0)
        self.assertNotIn("api_key", res["data"])

        code, res = self.run_json(
            ["--json", "account", "add", "acc2", "-u", "bob", "-k", "secret_bob_67890", "--gpu-used", "2", "--tag", "gpu"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(res["data"]["gpu_remaining_hours"], 28.0)

        # Smart pick should choose acc2 (more GPU remaining)
        code, res = self.run_json(["account", "pick", "--min-gpu", "5", "--tag", "gpu", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(res["data"]["selected"]["name"], "acc2")

        # Quota calibration & reset
        code, res = self.run_json(["quota", "set", "acc2", "--remaining", "5", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(res["data"]["gpu_used_hours"], 25.0)

        # Now acc1 has 20h > acc2's 5h
        code, res = self.run_json(["account", "pick", "--min-gpu", "5", "--json"])
        self.assertEqual(res["data"]["selected"]["name"], "acc1")

        # Reset all
        code, res = self.run_json(["quota", "reset", "--all", "--json"])
        self.assertEqual(code, 0)
        code, q = self.run_json(["quota", "status", "--json"])
        self.assertEqual(q["data"]["summary"]["total_remaining_hours"], 60.0)

    def test_dataset_push_list_sync(self) -> None:
        self.run_json(["account", "add", "a1", "-u", "user1", "-k", "key111111111", "--json"])
        self.run_json(["account", "add", "a2", "-u", "user2", "-k", "key222222222", "--json"])

        ds_dir = self.tmp_path / "my_data"
        ds_dir.mkdir()
        (ds_dir / "train.csv").write_text("x,y\n1,2\n", encoding="utf-8")

        # First push -> auto create
        code, res = self.run_json(["dataset", "push", str(ds_dir), "-a", "a1", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(res["data"]["action"], "create")
        self.assertEqual(res["data"]["dataset_ref"], "user1/my-data")

        # Second push -> auto version
        code, res = self.run_json(["dataset", "push", str(ds_dir), "-a", "a1", "-m", "v2", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(res["data"]["action"], "version")

        # Cross-account sync
        code, res = self.run_json(
            ["dataset", "sync", "user1/my-data", "--from", "a1", "--to", "a2", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(res["data"]["target_ref"], "user2/my-data")

        # Aggregated dataset list across all accounts
        code, res = self.run_json(["dataset", "list", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(len(res["data"]["datasets"]), 2)

    def test_kernel_run_status_deduct_and_output(self) -> None:
        self.run_json(["account", "add", "a1", "-u", "user1", "-k", "key111111111", "--gpu-used", "5", "--json"])
        self.run_json(["account", "add", "a2", "-u", "user2", "-k", "key222222222", "--gpu-used", "1", "--json"])

        script = self.tmp_path / "train.py"
        script.write_text("print('training...')\n", encoding="utf-8")

        # Auto-pick should choose a2 (29h remaining vs 25h)
        code, res = self.run_json(
            ["kernel", "run", str(script), "--gpu", "--dataset", "user2/my-data", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(res["data"]["account"], "a2")
        run_id = res["data"]["run"]["id"]
        kernel_ref = res["data"]["kernel_ref"]
        self.assertEqual(kernel_ref, "user2/train")

        # Running status -> no deduction yet
        code, st1 = self.run_json(["kernel", "status", run_id, "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(st1["data"]["status"], "running")
        self.assertEqual(st1["data"]["deducted_gpu_hours"], 0.0)

        # Transition to complete -> auto-deducts once
        self.runner.kernel_statuses[kernel_ref] = 'has status "KernelWorkerStatus.COMPLETE"'
        code, st2 = self.run_json(["kernel", "status", run_id, "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(st2["data"]["status"], "complete")
        self.assertGreater(st2["data"]["deducted_gpu_hours"], 0.0)

        # Calling status again should NOT double-deduct
        code, st3 = self.run_json(["kernel", "status", run_id, "--json"])
        self.assertEqual(st3["data"]["deducted_gpu_hours"], 0.0)

        # Download output by run_id
        out_dir = self.tmp_path / "outputs"
        code, out = self.run_json(["kernel", "output", run_id, "-o", str(out_dir), "--json"])
        self.assertEqual(code, 0)
        self.assertIn("metrics.json", out["data"]["files"])


if __name__ == "__main__":
    unittest.main()
