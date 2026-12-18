from __future__ import annotations

import shutil
import json
import tempfile
import unittest
import importlib.util
import plistlib
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

from agent_completion.health import (
    capture_paths,
    compare_paths,
    exact_symlink_target_findings,
    managed_binary_findings,
    managed_binary_identity,
)


ROOT = Path(__file__).resolve().parents[1]


def build_managed_binary(root: Path, release: str) -> tuple[Path, Path]:
    """Create a vendor-style launcher -> current -> versioned release chain."""
    managed_root = root / "packages/standalone"
    binary = managed_root / "releases" / release / "bin/codex"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text(release, encoding="utf-8")
    current = managed_root / "current"
    if current.is_symlink():
        current.unlink()
    current.symlink_to(managed_root / "releases" / release)
    launcher = root / "bin/codex"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    if launcher.is_symlink():
        launcher.unlink()
    launcher.symlink_to(current / "bin/codex")
    return launcher, managed_root


def load_monitor():
    spec = importlib.util.spec_from_file_location("completion_health_monitor", ROOT / "scripts/health-monitor.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# These tests read the live Codex hook files of a machine where the runtime is
# installed (scripts/install-health-runtime). On a clean CI runner they skip.
CODEX_HOOKS_INSTALLED = (Path.home() / ".codex" / "hooks" / "tool_route_prompt.py").exists()
needs_installed_host = unittest.skipUnless(
    CODEX_HOOKS_INSTALLED, "host integration: needs installed Codex hooks"
)


class HealthTests(unittest.TestCase):
    def test_launchagent_schedule_stays_inside_readiness_freshness_budget(self) -> None:
        plist_path = ROOT / "runtime" / "com.drew.agent-completion-health.plist"
        with plist_path.open("rb") as handle:
            payload = plistlib.load(handle)
        interval = payload.get("StartInterval")
        self.assertIsInstance(interval, int)
        self.assertLessEqual(interval, 600)

    def test_codex_binary_identity_records_stable_and_version_scoped_parts(self) -> None:
        monitor = load_monitor()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            managed_root = root / "packages/standalone"
            release = managed_root / "releases/1.0.0/bin/codex"
            release.parent.mkdir(parents=True)
            release.write_text("binary", encoding="utf-8")
            current = managed_root / "current"
            current.symlink_to(managed_root / "releases/1.0.0")
            live = root / "codex"
            live.symlink_to(current / "bin/codex")
            with patch.object(monitor, "_version", return_value="codex-cli 1.0.0"):
                identity = monitor._binary_identity([str(live), "--version"], managed_root=managed_root)
            self.assertEqual(identity["link_target"], str(current / "bin/codex"))
            self.assertEqual(identity["path"], str(release.resolve()))
            self.assertEqual(identity["version"], "codex-cli 1.0.0")
            self.assertTrue(identity["within_managed_root"])
            self.assertTrue(identity["exists"])

    def test_monitor_detects_codex_binary_path_drift(self) -> None:
        monitor = load_monitor()
        baseline = {
            "files": {}, "symlinks": {},
            "versions": {"codex": "v", "aside": "v", "hermes": "v"},
            "binary_identities": {
                "codex": {
                    "path": "/managed/releases/0.147.0/bin/codex",
                    "version": "v",
                    "link_target": "/managed/current/bin/codex",
                    "within_managed_root": True,
                    "exists": True,
                },
            },
            "contract_queue": {"active_baseline": 0, "active_growth_alert": 10, "needs_repair_baseline": 0},
        }
        report = self.run_monitor_with_stubs(
            monitor,
            baseline=baseline,
            identities={
                "codex": {
                    "path": "/tmp/impostor/codex",
                    "version": "v",
                    "link_target": "/tmp/impostor/codex",
                    "within_managed_root": False,
                    "exists": True,
                },
            },
        )
        codes = {item["code"] for item in report["findings"]}
        self.assertIn("binary_path_drift", codes)
        self.assertIn("binary_escaped_managed_root", codes)

    def test_vendor_release_upgrade_is_recorded_not_reported_as_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher, managed_root = build_managed_binary(root, "0.144.6")
            baseline = managed_binary_identity(
                launcher, managed_root=managed_root, version="codex-cli 0.144.6"
            )
            launcher, managed_root = build_managed_binary(root, "0.147.0")
            upgraded = managed_binary_identity(
                launcher, managed_root=managed_root, version="codex-cli 0.147.0"
            )
            self.assertNotEqual(upgraded["path"], baseline["path"])
            self.assertEqual(upgraded["link_target"], baseline["link_target"])
            self.assertEqual(managed_binary_findings("codex", baseline, upgraded), [])

    def test_relinked_launcher_and_escaped_release_root_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher, managed_root = build_managed_binary(root, "0.147.0")
            baseline = managed_binary_identity(
                launcher, managed_root=managed_root, version="codex-cli 0.147.0"
            )
            impostor = root / "elsewhere/codex"
            impostor.parent.mkdir(parents=True)
            impostor.write_text("impostor", encoding="utf-8")
            launcher.unlink()
            launcher.symlink_to(impostor)
            actual = managed_binary_identity(
                launcher, managed_root=managed_root, version="codex-cli 0.147.0"
            )
            codes = {item["code"] for item in managed_binary_findings("codex", baseline, actual)}
            self.assertEqual(codes, {"binary_path_drift", "binary_escaped_managed_root"})

    def test_missing_launcher_and_unreadable_version_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher, managed_root = build_managed_binary(root, "0.147.0")
            baseline = managed_binary_identity(
                launcher, managed_root=managed_root, version="codex-cli 0.147.0"
            )
            silent = managed_binary_identity(launcher, managed_root=managed_root, version=None)
            self.assertEqual(
                managed_binary_findings("codex", baseline, silent),
                [{"code": "binary_version_unreadable", "path": "codex"}],
            )
            launcher.unlink()
            gone = managed_binary_identity(
                launcher, managed_root=managed_root, version=None
            )
            self.assertEqual(
                managed_binary_findings("codex", baseline, gone),
                [{"code": "binary_missing", "path": "codex"}],
            )

    def test_legacy_baseline_identity_still_enforces_release_root_containment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher, managed_root = build_managed_binary(root, "0.147.0")
            legacy = {"path": str(root / "packages/standalone/releases/0.144.6/bin/codex"), "version": "v"}
            inside = managed_binary_identity(
                launcher, managed_root=managed_root, version="codex-cli 0.147.0"
            )
            self.assertEqual(managed_binary_findings("codex", legacy, inside), [])
            outside = root / "elsewhere/codex"
            outside.parent.mkdir(parents=True)
            outside.write_text("impostor", encoding="utf-8")
            launcher.unlink()
            launcher.symlink_to(outside)
            escaped = managed_binary_identity(
                launcher, managed_root=managed_root, version="codex-cli 0.147.0"
            )
            codes = {item["code"] for item in managed_binary_findings("codex", legacy, escaped)}
            self.assertEqual(codes, {"binary_path_drift", "binary_escaped_managed_root"})

    def test_baseline_cannot_retire_a_managed_binary_contract(self) -> None:
        monitor = load_monitor()
        report = self.run_monitor_with_stubs(
            monitor,
            baseline={
                "files": {}, "symlinks": {},
                "versions": {},
                "contract_queue": {"active_baseline": 0, "active_growth_alert": 10, "needs_repair_baseline": 0},
            },
            identities={"codex": {"exists": True, "within_managed_root": True, "version": "v", "link_target": "x"}},
        )
        self.assertIn(
            {"code": "binary_identity_missing_baseline", "path": "codex"}, report["findings"]
        )

    @needs_installed_host
    def test_monitor_records_managed_version_change_without_failing(self) -> None:
        monitor = load_monitor()
        identity = {
            "exists": True,
            "within_managed_root": True,
            "link_target": "/managed/current/bin/codex",
            "path": "/managed/releases/0.147.0/bin/codex",
            "version": "codex-cli 0.147.0",
        }
        report = self.run_monitor_with_stubs(
            monitor,
            baseline={
                "files": {}, "symlinks": {},
                "versions": {"codex": "codex-cli 0.144.6"},
                "binary_identities": {
                    "codex": {**identity, "path": "/managed/releases/0.144.6/bin/codex",
                              "version": "codex-cli 0.144.6"},
                },
                "contract_queue": {"active_baseline": 0, "active_growth_alert": 10, "needs_repair_baseline": 0},
            },
            identities={"codex": identity},
        )
        self.assertEqual(report["findings"], [])
        self.assertTrue(report["ok"])
        self.assertEqual(
            report["version_changes"],
            [{"name": "codex", "baseline": "codex-cli 0.144.6", "current": "codex-cli 0.147.0"}],
        )

    def test_unmanaged_version_drift_is_still_a_finding(self) -> None:
        monitor = load_monitor()
        identity = {
            "exists": True,
            "within_managed_root": True,
            "link_target": "/managed/current/bin/codex",
            "path": "/managed/releases/0.147.0/bin/codex",
            "version": "codex-cli 0.147.0",
        }
        report = self.run_monitor_with_stubs(
            monitor,
            baseline={
                "files": {}, "symlinks": {},
                "versions": {"codex": "codex-cli 0.147.0", "hermes": "hermes 1"},
                "binary_identities": {"codex": identity},
                "contract_queue": {"active_baseline": 0, "active_growth_alert": 10, "needs_repair_baseline": 0},
            },
            identities={"codex": identity},
            version="hermes 2",
        )
        self.assertIn({"code": "version_drift", "path": "hermes"}, report["findings"])

    def run_monitor_with_stubs(
        self, monitor, *, baseline, identities, version="v", audit=None, inactive=None
    ):
        audit = audit or {"active_contracts": 0, "dispositions": {}}
        inactive = inactive if inactive is not None else {"candidate_count": 0}

        class FakeKernel:
            def __init__(self, mode: str) -> None:
                self.mode = mode

            def doctor(self):
                return {"ok": True}

            def contract_audit(self):
                return audit

            def reconcile_inactive_contracts(self, *, stale_after_hours: float, apply: bool):
                return inactive

        with (
            patch.object(monitor, "CompletionKernel", FakeKernel),
            patch.object(monitor, "_managed_binary_identities", return_value=identities),
            patch.object(monitor, "exact_symlink_target_findings", return_value=[]),
            patch.object(monitor, "_version", return_value=version),
            patch.object(monitor, "_command_evidence", return_value={"name": "ok", "ok": True, "returncode": 0}),
            patch.object(monitor, "_run", return_value=(0, "{}", "")),
            patch.object(
                monitor,
                "run_control_plane_doctor",
                return_value={"source_ok": True, "unclassified_count": 0},
            ),
        ):
            return monitor.run_monitor(baseline, quick=True)

    def queue_gate_codes(self, monitor, *, active=0, active_baseline=0, needs_repair=0,
                         needs_repair_baseline=0, candidate_count=0, max_age=None):
        identity = {
            "exists": True,
            "within_managed_root": True,
            "link_target": "/managed/current/bin/codex",
            "path": "/managed/releases/0.147.0/bin/codex",
            "version": "codex-cli 0.147.0",
        }
        dispositions = {"open": active - needs_repair} if active - needs_repair else {}
        if needs_repair:
            dispositions["needs_repair"] = needs_repair
        report = self.run_monitor_with_stubs(
            monitor,
            baseline={
                "files": {}, "symlinks": {},
                "versions": {"codex": "codex-cli 0.147.0"},
                "binary_identities": {"codex": identity},
                "contract_queue": {
                    "active_baseline": active_baseline,
                    "active_growth_alert": 10,
                    "needs_repair_baseline": needs_repair_baseline,
                },
            },
            identities={"codex": identity},
            audit={"active_contracts": active, "dispositions": dispositions},
            inactive={"candidate_count": candidate_count, "max_candidate_age_hours": max_age},
        )
        return {item["code"] for item in report["findings"]}, report

    @needs_installed_host
    def test_six_hour_backlog_alone_is_telemetry_and_not_a_failure(self) -> None:
        monitor = load_monitor()
        codes, report = self.queue_gate_codes(monitor, candidate_count=1, max_age=6.0)
        self.assertEqual(codes, set())
        self.assertTrue(report["ok"])
        self.assertEqual(
            report["kernel"]["backlog"],
            {
                "eligible_count": 1,
                "eligible_max_age_hours": 6.0,
                "stale_after_hours": 6.0,
                "count_limit": 10,
                "max_age_limit_hours": 24.0,
            },
        )

    def test_backlog_count_boundary_passes_at_ten_and_fails_at_eleven(self) -> None:
        monitor = load_monitor()
        at_limit, _ = self.queue_gate_codes(monitor, candidate_count=10, max_age=8.0)
        self.assertNotIn("stale_contract_backlog", at_limit)
        over_limit, _ = self.queue_gate_codes(monitor, candidate_count=11, max_age=8.0)
        self.assertIn("stale_contract_backlog", over_limit)

    def test_backlog_age_boundary_passes_at_twenty_four_hours_and_fails_just_over(self) -> None:
        monitor = load_monitor()
        at_limit, _ = self.queue_gate_codes(monitor, candidate_count=1, max_age=24.0)
        self.assertNotIn("stale_contract_age", at_limit)
        just_under, _ = self.queue_gate_codes(monitor, candidate_count=1, max_age=23.9999)
        self.assertNotIn("stale_contract_age", just_under)
        just_over, _ = self.queue_gate_codes(monitor, candidate_count=1, max_age=24.0001)
        self.assertIn("stale_contract_age", just_over)

    @needs_installed_host
    def test_a_single_ancient_contract_fails_the_gate_on_age_alone(self) -> None:
        monitor = load_monitor()
        codes, _ = self.queue_gate_codes(monitor, candidate_count=1, max_age=400.0)
        self.assertEqual(codes, {"stale_contract_age"})

    @needs_installed_host
    def test_backlog_gate_reads_only_reconciler_eligibility(self) -> None:
        """Protected pending-external work never reaches the gate.

        The reconciler excludes it before candidate selection, so a null max age
        with a zero count is the shape the gate sees no matter how old the
        protected work is. The exclusion itself is proven in test_kernel.py.
        """
        monitor = load_monitor()
        codes, report = self.queue_gate_codes(monitor, candidate_count=0, max_age=None)
        self.assertEqual(codes, set())
        self.assertIsNone(report["kernel"]["backlog"]["eligible_max_age_hours"])

    def test_active_growth_allowance_is_the_greater_of_ten_or_a_quarter_baseline(self) -> None:
        monitor = load_monitor()
        for baseline_size, passing, failing in ((15, 25, 26), (100, 125, 126), (0, 10, 11)):
            with self.subTest(baseline=baseline_size):
                codes, _ = self.queue_gate_codes(
                    monitor, active=passing, active_baseline=baseline_size
                )
                self.assertNotIn("active_contract_growth", codes)
                codes, _ = self.queue_gate_codes(
                    monitor, active=failing, active_baseline=baseline_size
                )
                self.assertIn("active_contract_growth", codes)

    def test_needs_repair_growth_is_not_gauged_and_fails_on_a_single_increase(self) -> None:
        monitor = load_monitor()
        codes, _ = self.queue_gate_codes(
            monitor, active=3, needs_repair=3, needs_repair_baseline=3
        )
        self.assertNotIn("needs_repair_growth", codes)
        codes, _ = self.queue_gate_codes(
            monitor, active=4, needs_repair=4, needs_repair_baseline=3
        )
        self.assertIn("needs_repair_growth", codes)

    def test_health_output_carries_no_contract_identity(self) -> None:
        monitor = load_monitor()
        _codes, report = self.queue_gate_codes(monitor, candidate_count=11, max_age=99.5)
        backlog = report["kernel"]["backlog"]
        self.assertEqual(
            set(backlog),
            {"eligible_count", "eligible_max_age_hours", "stale_after_hours",
             "count_limit", "max_age_limit_hours"},
        )
        self.assertTrue(all(isinstance(value, (int, float)) for value in backlog.values()))

    def test_launchagent_activation_installs_starts_and_reads_back(self) -> None:
        script = ROOT / "scripts" / "activate-health-launchagent"
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            runtime = Path(directory) / "runtime"
            (runtime / "runtime").mkdir(parents=True)
            (runtime / "scripts").mkdir()
            (runtime / "scripts" / "health-monitor.py").write_text("# deployed\n", encoding="utf-8")
            plist = {
                "Label": "com.drew.agent-completion-health",
                "ProgramArguments": [
                    "/usr/bin/python3",
                    str(runtime / "scripts" / "health-monitor.py"),
                ],
                "StartInterval": 600,
            }
            with (runtime / "runtime" / "com.drew.agent-completion-health.plist").open("wb") as handle:
                plistlib.dump(plist, handle)
            launchctl = Path(directory) / "launchctl"
            state = Path(directory) / "loaded"
            log = Path(directory) / "launchctl.log"
            launchctl.write_text(
                "#!/bin/sh\n"
                f"echo \"$*\" >> {log}\n"
                f"if test \"$1\" = print; then test -f {state}; exit $?; fi\n"
                f"if test \"$1\" = bootstrap; then touch {state}; fi\n"
                f"if test \"$1\" = bootout; then rm -f {state}; fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            launchctl.chmod(0o700)
            environment = {
                **os.environ,
                "HOME": str(home),
                "AGENT_COMPLETION_HEALTH_RUNTIME": str(runtime),
                "AGENT_COMPLETION_LAUNCHCTL": str(launchctl),
                "AGENT_COMPLETION_LAUNCHD_DOMAIN": "gui/test",
            }
            result = subprocess.run([str(script)], env=environment, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            installed = home / "Library/LaunchAgents/com.drew.agent-completion-health.plist"
            self.assertTrue(installed.is_file())
            calls = log.read_text(encoding="utf-8")
            self.assertIn("bootstrap gui/test", calls)
            self.assertIn("kickstart -k gui/test/com.drew.agent-completion-health", calls)
            self.assertGreaterEqual(calls.count("print gui/test/com.drew.agent-completion-health"), 2)

    def test_runtime_install_is_staged_and_retains_immediate_rollback_tree(self) -> None:
        installer = ROOT / "scripts" / "install-health-runtime"
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            target = home / ".agent-completion/runtime"
            target.mkdir(parents=True)
            (target / "prior-release-marker").write_text("previous", encoding="utf-8")
            hooks = home / ".codex/hooks"
            hooks.mkdir(parents=True)
            required_runtime = 'COMPLETION_SRC = HOME / ".agent-completion" / "runtime" / "src"\n'
            (hooks / "tool_route_prompt.py").write_text(
                required_runtime
                + "# completion_prompt_configuration\n"
                + "# AGENT_COMPLETION_ACTIVATION_ID\n",
                encoding="utf-8",
            )
            (hooks / "tool_route_stop.py").write_text(
                required_runtime
                + "# completion_stop_configuration\n"
                + "# AGENT_COMPLETION_ACTIVATION_ID\n",
                encoding="utf-8",
            )
            environment = {
                **os.environ,
                "HOME": str(home),
                "AGENT_COMPLETION_HEALTH_RUNTIME": str(target),
            }
            result = subprocess.run([str(installer)], env=environment, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((target / "scripts/health-monitor.py").is_file())
            self.assertTrue((target / "scripts/activate-health-launchagent").is_file())
            self.assertEqual(
                (home / ".agent-completion/runtime.previous/prior-release-marker").read_text(encoding="utf-8"),
                "previous",
            )
            self.assertTrue((home / ".local/bin/aside").is_symlink())

    def test_runtime_only_install_repairs_runtime_and_hooks_without_relinking_vendor_commands(self) -> None:
        installer = ROOT / "scripts" / "install-health-runtime"
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            target = home / ".agent-completion/runtime"
            target.mkdir(parents=True)
            (target / "stale-runtime-marker").write_text("stale", encoding="utf-8")
            hooks = home / ".codex/hooks"
            hooks.mkdir(parents=True)
            required_runtime = 'COMPLETION_SRC = HOME / ".agent-completion" / "runtime" / "src"\n'
            (hooks / "tool_route_prompt.py").write_text(
                required_runtime
                + "# completion_prompt_configuration\n"
                + "# AGENT_COMPLETION_ACTIVATION_ID\n",
                encoding="utf-8",
            )
            (hooks / "tool_route_stop.py").write_text(
                required_runtime
                + "# completion_stop_configuration\n"
                + "# AGENT_COMPLETION_ACTIVATION_ID\n",
                encoding="utf-8",
            )
            command_names = (
                "aside",
                "aside-raw",
                "aside-verified",
                "hermes",
                "hermes-raw",
                "hermes-verified",
            )
            vendor = home / ".vendor/bin"
            vendor.mkdir(parents=True)
            local_bin = home / ".local/bin"
            local_bin.mkdir(parents=True)
            before_links = {}
            for name in command_names:
                executable = vendor / name
                executable.write_text(f"#!/bin/sh\n# vendor {name}\n", encoding="utf-8")
                executable.chmod(0o700)
                link = local_bin / name
                link.symlink_to(executable)
                before_links[name] = os.readlink(link)
            for relative in (
                ".codex/hooks/agent_completion_hook.py",
                ".claude/hooks/agent-completion-hook.py",
                ".hermes/agent-hooks/completion-kernel.py",
            ):
                path = home / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# stale hook\n", encoding="utf-8")

            environment = {
                **os.environ,
                "HOME": str(home),
                "AGENT_COMPLETION_HEALTH_RUNTIME": str(target),
            }
            result = subprocess.run(
                [str(installer), "--runtime-only"],
                env=environment,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = Path(result.stdout.splitlines()[-2])
            self.assertTrue(receipt.is_file())
            self.assertFalse((target / "stale-runtime-marker").exists())
            for deployed in (
                "scripts/health-monitor.py",
                "src/agent_completion/health.py",
                "schemas/completion-contract.schema.json",
                "task-packs/agent_runtime.json",
                "runtime/agent-completion-cli.py",
            ):
                self.assertTrue((target / deployed).is_file(), deployed)
            self.assertEqual(
                {name: os.readlink(local_bin / name) for name in command_names}, before_links
            )
            hook_pairs = (
                ("runtime/codex-completion-hook.py", ".codex/hooks/agent_completion_hook.py"),
                ("runtime/claude-completion-hook.py", ".claude/hooks/agent-completion-hook.py"),
                ("runtime/hermes-completion-hook.py", ".hermes/agent-hooks/completion-kernel.py"),
            )
            for deployed, installed in hook_pairs:
                self.assertEqual((target / deployed).read_bytes(), (home / installed).read_bytes())

            scoped = subprocess.run(
                [str(installer), "--check", "--runtime-only"],
                env=environment,
                text=True,
                capture_output=True,
            )
            self.assertEqual(scoped.returncode, 0, scoped.stdout + scoped.stderr)
            self.assertEqual(
                json.loads(scoped.stdout.splitlines()[-1]),
                {"mode": "check", "mutated": False, "ok": True, "scope": "runtime-only"},
            )

            full = subprocess.run(
                [str(installer), "--check"], env=environment, text=True, capture_output=True
            )
            self.assertNotEqual(full.returncode, 0)
            self.assertIn("symlink_target_drift:aside", full.stdout)
            self.assertIn("symlink_target_drift:hermes", full.stdout)

    def test_fault_injection_detects_hash_and_symlink_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target_a = root / "a"
            target_b = root / "b"
            target_a.write_text("a", encoding="utf-8")
            target_b.write_text("b", encoding="utf-8")
            link = root / "link"
            link.symlink_to(target_a)
            baseline = capture_paths([target_a], [link])
            self.assertEqual(compare_paths(baseline), [])
            target_a.write_text("changed", encoding="utf-8")
            link.unlink()
            link.symlink_to(target_b)
            codes = {item["code"] for item in compare_paths(baseline)}
            self.assertIn("file_hash_drift", codes)
            self.assertIn("symlink_target_drift", codes)

    def test_fault_injection_detects_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file"
            path.write_text("x", encoding="utf-8")
            baseline = capture_paths([path], [])
            path.unlink()
            self.assertEqual(compare_paths(baseline)[0]["code"], "missing_file")

    def test_symlink_resolved_target_content_drift_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "route"
            target.write_text("original", encoding="utf-8")
            link = root / "live-route"
            link.symlink_to(target)
            baseline = capture_paths([], [link])
            self.assertEqual(compare_paths(baseline), [])
            target.write_text("changed", encoding="utf-8")
            self.assertEqual(compare_paths(baseline)[0]["code"], "symlink_resolved_hash_drift")

    def test_exact_runtime_symlink_identity_cannot_be_weakened_by_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = root / "runtime/scripts/hermes-route"
            unexpected = root / "vendor/bin/hermes"
            expected.parent.mkdir(parents=True)
            unexpected.parent.mkdir(parents=True)
            expected.write_text("runtime", encoding="utf-8")
            unexpected.write_text("vendor", encoding="utf-8")
            link = root / "bin/hermes"
            link.parent.mkdir()
            link.symlink_to(unexpected)
            self.assertEqual(
                exact_symlink_target_findings({link: expected}),
                [{"code": "symlink_target_drift", "path": str(link)}],
            )

    def test_monitor_inventory_covers_owned_runtime_and_excludes_foreign_policy(self) -> None:
        monitor = load_monitor()
        paths = {str(path) for path in monitor.FILES}
        self.assertTrue(any("src/agent_completion/task_packs/general.json" in path for path in paths))
        self.assertTrue(any(path.endswith("scripts/health-monitor.py") for path in paths))
        self.assertTrue(any(path.endswith("scripts/aside-raw") for path in paths))
        self.assertTrue(any(path.endswith("scripts/hermes-raw") for path in paths))
        symlinks = {str(path) for path in monitor.SYMLINKS}
        self.assertTrue(any(path.endswith("aside-verified") for path in symlinks))
        self.assertTrue(any(path.endswith("hermes-verified") for path in symlinks))
        self.assertFalse(any(path.endswith(".codex/config.toml") for path in paths))
        self.assertFalse(any(path.endswith(".hermes/config.yaml") for path in paths))

    def test_monitor_fault_injection_detects_doctor_and_command_failure(self) -> None:
        monitor = load_monitor()

        class FakeKernel:
            def __init__(self, mode: str) -> None:
                self.mode = mode

            def doctor(self):
                return {"ok": False}

            def contract_audit(self):
                return {"active_contracts": 0, "dispositions": {}}

            def reconcile_inactive_contracts(self, *, stale_after_hours: float, apply: bool):
                return {"candidate_count": 0}

        baseline = {
            "files": {}, "symlinks": {},
            "versions": {"codex": "v", "aside": "v", "hermes": "v"},
            "contract_queue": {"active_baseline": 0, "active_growth_alert": 10, "needs_repair_baseline": 0},
        }
        with (
            patch.object(monitor, "CompletionKernel", FakeKernel),
            patch.object(
                monitor,
                "_managed_binary_identities",
                return_value={"codex": {"exists": True, "within_managed_root": True, "version": "v"}},
            ),
            patch.object(monitor, "_version", return_value="v"),
            patch.object(monitor, "_command_evidence", return_value={"name": "fault", "ok": False, "returncode": 1}),
            patch.object(monitor, "_run", return_value=(0, "{}", "")),
            patch.object(
                monitor,
                "run_control_plane_doctor",
                return_value={"source_ok": True, "unclassified_count": 0},
            ),
        ):
            report = monitor.run_monitor(baseline, quick=True)
        codes = {item["code"] for item in report["findings"]}
        self.assertIn("kernel_doctor_failed", codes)
        self.assertIn("command_failed", codes)

    def test_runtime_install_accepts_pinned_launcher_and_impl_split(self) -> None:
        installer = ROOT / "scripts" / "install-health-runtime"
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            target = home / ".agent-completion/runtime"
            target.mkdir(parents=True)
            hooks = home / ".codex/hooks"
            hooks.mkdir(parents=True)
            required_runtime = 'COMPLETION_SRC = HOME / ".agent-completion" / "runtime" / "src"\n'
            for kind in ("prompt", "stop"):
                (hooks / f"tool_route_{kind}.py").write_text(
                    f'from pathlib import Path\nIMPLEMENTATION = Path(__file__).with_name("tool_route_{kind}_impl.py")\n',
                    encoding="utf-8",
                )
                configuration = f"completion_{kind}_configuration"
                (hooks / f"tool_route_{kind}_impl.py").write_text(
                    required_runtime + f"# {configuration}\n# AGENT_COMPLETION_ACTIVATION_ID\n",
                    encoding="utf-8",
                )
            environment = {
                **os.environ,
                "HOME": str(home),
                "AGENT_COMPLETION_HEALTH_RUNTIME": str(target),
            }
            result = subprocess.run([str(installer)], env=environment, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((target / "src/agent_completion/browser_policy.py").is_file())

            check = subprocess.run(
                [str(installer), "--check"], env=environment, text=True, capture_output=True
            )
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertIn('"ok":true', check.stdout)

            deployed_file = target / "src/agent_completion/health.py"
            deployed_file.write_text("drift\n", encoding="utf-8")
            hermes_link = home / ".local/bin/hermes"
            hermes_link.unlink()
            hermes_link.symlink_to(home / ".hermes/vendor/bin/hermes")
            before = deployed_file.read_bytes()
            check = subprocess.run(
                [str(installer), "--check"], env=environment, text=True, capture_output=True
            )
            self.assertNotEqual(check.returncode, 0)
            self.assertIn("runtime_tree_drift:src", check.stdout)
            self.assertIn("symlink_target_drift:hermes", check.stdout)
            self.assertEqual(deployed_file.read_bytes(), before)
            self.assertEqual(os.readlink(hermes_link), str(home / ".hermes/vendor/bin/hermes"))

    def test_install_never_deploys_local_build_artifacts(self) -> None:
        """A pip-installed source checkout must not seed permanent --check drift.

        The deployed runtime carried an `agent_completion_system.egg-info` copied
        from an installing checkout. Once that checkout was cleaned, `--check`
        reported `runtime_tree_drift:src` forever against an otherwise identical
        tree.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            for subtree in ("scripts", "src", "schemas", "task-packs", "runtime"):
                shutil.copytree(ROOT / subtree, source / subtree, symlinks=True)
            artifact = source / "src/agent_completion_system.egg-info"
            # `exist_ok`, because the `copytree` above may have brought a real egg-info
            # in with it. The test asserting that a pip-installed checkout must not seed
            # drift was the one test that could not run inside one: its own fixture
            # raised `FileExistsError` before the installer was ever called, while the
            # `__pycache__` line below had always been written this way.
            artifact.mkdir(exist_ok=True)
            (artifact / "PKG-INFO").write_text("stale metadata\n", encoding="utf-8")
            (source / "src/agent_completion/__pycache__").mkdir(exist_ok=True)
            (source / "src/agent_completion/__pycache__/kernel.pyc").write_bytes(b"stale bytecode")

            home = root / "home"
            target = home / ".agent-completion/runtime"
            target.mkdir(parents=True)
            hooks = home / ".codex/hooks"
            hooks.mkdir(parents=True)
            required_runtime = 'COMPLETION_SRC = HOME / ".agent-completion" / "runtime" / "src"\n'
            for kind in ("prompt", "stop"):
                (hooks / f"tool_route_{kind}.py").write_text(
                    required_runtime
                    + f"# completion_{kind}_configuration\n# AGENT_COMPLETION_ACTIVATION_ID\n",
                    encoding="utf-8",
                )
            environment = {
                **os.environ,
                "HOME": str(home),
                "AGENT_COMPLETION_HEALTH_RUNTIME": str(target),
            }
            installer = source / "scripts/install-health-runtime"
            result = subprocess.run([str(installer)], env=environment, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((target / "src/agent_completion_system.egg-info").exists())
            self.assertFalse((target / "src/agent_completion/__pycache__/kernel.pyc").exists())
            self.assertTrue((target / "src/agent_completion/health.py").is_file())

            check = subprocess.run(
                [str(installer), "--check"], env=environment, text=True, capture_output=True
            )
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)

            # A build artifact already sitting in the deployed tree is inert and
            # must not be reported as runtime drift, but a real code change must.
            stale = target / "src/agent_completion_system.egg-info"
            stale.mkdir()
            (stale / "PKG-INFO").write_text("stale metadata\n", encoding="utf-8")
            check = subprocess.run(
                [str(installer), "--check"], env=environment, text=True, capture_output=True
            )
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
            (target / "src/agent_completion/health.py").write_text("drift\n", encoding="utf-8")
            check = subprocess.run(
                [str(installer), "--check"], env=environment, text=True, capture_output=True
            )
            self.assertNotEqual(check.returncode, 0)
            self.assertIn("runtime_tree_drift:src", check.stdout)

    def test_composite_hooks_must_import_the_installed_runtime(self) -> None:
        monitor = load_monitor()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            correct = root / "correct.py"
            source_checkout = root / "source.py"
            correct.write_text(
                'COMPLETION_SRC = HOME / ".agent-completion" / "runtime" / "src"\n',
                encoding="utf-8",
            )
            source_checkout.write_text(
                'COMPLETION_SRC = HOME / "Documents" / "Codex" / "agent-completion-system" / "src"\n',
                encoding="utf-8",
            )
            launcher = root / "tool_route_prompt.py"
            implementation = root / "tool_route_prompt_impl.py"
            launcher.write_text(
                'from pathlib import Path\nIMPLEMENTATION = Path(__file__).with_name("tool_route_prompt_impl.py")\n',
                encoding="utf-8",
            )
            implementation.write_text(correct.read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(monitor.composite_hook_runtime_findings([correct, launcher]), [])
            findings = monitor.composite_hook_runtime_findings([source_checkout, root / "missing.py"])
            self.assertEqual(
                {item["code"] for item in findings},
                {"codex_composite_hook_wrong_runtime", "codex_composite_hook_missing"},
            )


if __name__ == "__main__":
    unittest.main()
