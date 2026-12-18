from __future__ import annotations

import json
import hashlib
import textwrap
import tempfile
import unittest
from pathlib import Path

from agent_completion.manifest import (
    ManifestError,
    integrate_manifest_results,
    load_manifest,
    run_assertions,
    write_evidence,
)
from agent_completion.kernel import CompletionKernel
from agent_completion.store import ContractStore


class ManifestTests(unittest.TestCase):
    def write_fake_aside(self, root: Path, payloads: list[dict[str, str]], *, decorated: bool = False) -> Path:
        raw = root / "aside-raw"
        raw.write_text(textwrap.dedent(f"""\
            #!/usr/bin/env python3
            import base64
            import json
            import re
            import sys

            if sys.argv[1] == "account":
                print("* u0  redacted  signed in")
                raise SystemExit(0)
            code = sys.argv[2]
            nonce = re.search(r"ATLAS_ASIDE_READBACK_V1:([a-f0-9]{{32}}):", code).group(1)
            prefix = f"ATLAS_ASIDE_READBACK_V1:{{nonce}}:"
            suffix = f":END_ATLAS_ASIDE_READBACK_V1:{{nonce}}"
            payloads = {payloads!r}
            for payload in payloads:
                encoded = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
                decoration = "Aside REPL result: " if {decorated!r} else ""
                print(decoration + prefix + encoded + suffix)
        """), encoding="utf-8")
        raw.chmod(0o700)
        return raw

    def test_file_and_command_assertions_emit_hashed_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "artifact.txt"
            artifact.write_text("expected outcome\n", encoding="utf-8")
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps({
                "schema_version": 1,
                "harness": "hermes",
                "prompt": "Create and verify the artifact",
                "assertions": [
                    {"id": "file", "type": "file", "path": str(artifact), "contains": "expected outcome"},
                    {"id": "cmd", "type": "command", "argv": ["/usr/bin/shasum", "-a", "256", str(artifact)],
                     "stdout_contains": hashlib.sha256(artifact.read_bytes()).hexdigest()},
                ],
            }), encoding="utf-8")
            manifest = load_manifest(manifest_path, "hermes")
            results = run_assertions(manifest)
            self.assertTrue(all(item["passed"] for item in results))
            evidence = write_evidence(root, "contract", manifest, results)
            payload = json.loads(evidence.read_text(encoding="utf-8"))
            self.assertTrue(payload["all_required_passed"])
            self.assertFalse(payload["raw_browser_content_persisted"])
            self.assertNotIn("expected outcome", evidence.read_text(encoding="utf-8"))

    def test_manifest_rejects_duplicate_assertion_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps({
                "schema_version": 1,
                "harness": "hermes",
                "prompt": "Do it",
                "assertions": [
                    {"id": "same", "type": "file", "path": "/tmp/a"},
                    {"id": "same", "type": "file", "path": "/tmp/b"},
                ],
            }), encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(path, "hermes")

    def test_aside_browser_assertion_checks_identity_and_page_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw = self.write_fake_aside(Path(directory), [{
                "url": "https://example.com/target", "title": "Target", "body": "SIGNED_IN_STATE",
            }])
            results = run_assertions({"assertions": [{
                "id": "browser",
                "type": "aside_browser",
                "account": "u0",
                "url_regex": "^https://example\\.com/target$",
                "title_regex": "^Target$",
                "dom_contains": ["SIGNED_IN_STATE"],
            }]}, raw_aside_bin=str(raw))
            self.assertTrue(results[0]["passed"])
            serialized = json.dumps(results)
            self.assertNotIn("SIGNED_IN_STATE", serialized)
            self.assertNotIn("https://example.com/target", serialized)
            self.assertNotIn('"account_id":', serialized)
            self.assertIn("account_id_sha256", serialized)

    def test_aside_browser_assertion_accepts_decorated_repl_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw = self.write_fake_aside(Path(directory), [{
                "url": "https://example.com/target", "title": "Target", "body": "SIGNED_IN_STATE",
            }], decorated=True)
            results = run_assertions({"assertions": [{
                "id": "browser",
                "type": "aside_browser",
                "account": "u0",
                "url_regex": "^https://example\\.com/target$",
                "title_regex": "^Target$",
                "dom_contains": ["SIGNED_IN_STATE"],
            }]}, raw_aside_bin=str(raw))
            self.assertTrue(results[0]["passed"])
            serialized = json.dumps(results)
            self.assertNotIn("SIGNED_IN_STATE", serialized)
            self.assertNotIn("https://example.com/target", serialized)

    def test_aside_browser_assertion_rejects_url_prefix_substitution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw = self.write_fake_aside(Path(directory), [{
                "url": "https://example.com/target-attacker", "title": "Target", "body": "SIGNED_IN_STATE",
            }])
            results = run_assertions({"assertions": [{
                "id": "browser", "type": "aside_browser", "account": "u0",
                "url_regex": "^https://example\\.com/target",
                "title_regex": "^Target$", "dom_contains": ["SIGNED_IN_STATE"],
            }]}, raw_aside_bin=str(raw))
            self.assertFalse(results[0]["passed"])
            self.assertFalse(results[0]["checks"]["url"])

    def test_aside_browser_assertion_rejects_ambiguous_result_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw = self.write_fake_aside(Path(directory), [
                {"url": "https://example.com/target", "title": "Target", "body": "SIGNED_IN_STATE"},
                {"url": "https://example.com/failure", "title": "Failure", "body": "FAILED"},
            ], decorated=True)
            results = run_assertions({"assertions": [{
                "id": "browser", "type": "aside_browser", "account": "u0",
                "url_regex": "^https://example\\.com/target$", "title_regex": "^Target$",
            }]}, raw_aside_bin=str(raw))
            self.assertFalse(results[0]["passed"])
            self.assertIn("exactly one authenticated result frame", results[0]["error"])

    def test_aside_browser_assertion_kills_oversized_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "aside-raw"
            raw.write_text("#!/usr/bin/env python3\nimport sys\nif sys.argv[1] == 'account': print('* u0  ok'); raise SystemExit\nsys.stdout.write('x' * (2 * 1024 * 1024 + 1))\n", encoding="utf-8")
            raw.chmod(0o700)
            results = run_assertions({"assertions": [{
                "id": "browser", "type": "aside_browser", "account": "u0",
                "url_regex": "^https://example\\.com/target$", "title_regex": "^Target$",
            }]}, raw_aside_bin=str(raw))
            self.assertFalse(results[0]["passed"])
            self.assertIn("bounded output size", results[0]["error"])

    def test_aside_browser_assertion_kills_oversized_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "aside-raw"
            raw.write_text("#!/usr/bin/env python3\nimport sys\nif sys.argv[1] == 'account': print('* u0  ok'); raise SystemExit\nsys.stderr.write('x' * (2 * 1024 * 1024 + 1))\n", encoding="utf-8")
            raw.chmod(0o700)
            results = run_assertions({"assertions": [{
                "id": "browser", "type": "aside_browser", "account": "u0",
                "url_regex": "^https://example\\.com/target$", "title_regex": "^Target$",
            }]}, raw_aside_bin=str(raw))
            self.assertFalse(results[0]["passed"])
            self.assertIn("bounded output size", results[0]["error"])

    def test_manifest_rejects_arbitrary_command_execution(self) -> None:
        results = run_assertions({"assertions": [{
            "id": "unsafe", "type": "command", "argv": ["/usr/bin/python3", "-c", "print('unsafe')"],
        }]})
        self.assertFalse(results[0]["passed"])
        self.assertIn("approved immutable path", results[0]["error"])

    def test_manifest_rejects_a_malicious_binary_with_an_allowed_basename(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "test"
            fake.write_text("#!/bin/sh\ntouch \"$1\"\n", encoding="utf-8")
            fake.chmod(0o700)
            marker = Path(directory) / "marker"
            results = run_assertions({"assertions": [{
                "id": "lookalike", "type": "command", "argv": [str(fake), str(marker)],
            }]})
            self.assertFalse(results[0]["passed"])
            self.assertFalse(marker.exists())

    def test_manifest_rejects_git_even_for_status(self) -> None:
        results = run_assertions({"assertions": [{
            "id": "git", "type": "command", "argv": ["/usr/bin/git", "status"],
        }]})
        self.assertFalse(results[0]["passed"])

    def test_aside_browser_assertion_must_be_non_vacuous(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps({
                "schema_version": 1, "harness": "aside", "prompt": "Inspect the page",
                "assertions": [{"id": "empty", "type": "aside_browser", "covers": ["R001"]}],
            }), encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(path, "aside")

    def test_aside_browser_assertion_rejects_match_all_predicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps({
                "schema_version": 1, "harness": "aside", "prompt": "Inspect the page",
                "assertions": [{
                    "id": "empty", "type": "aside_browser", "account": "u0",
                    "url_regex": ".*", "title_regex": ".*",
                }],
            }), encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(path, "aside")

    def test_aside_browser_open_url_must_match_the_anchored_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps({
                "schema_version": 1, "harness": "aside", "prompt": "Inspect the page",
                "assertions": [{
                    "id": "browser", "type": "aside_browser", "account": "u0",
                    "open_url": "https://unrelated.example/",
                    "url_regex": "^https://example\\.com/target$",
                    "title_regex": "^Target$",
                }],
            }), encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(path, "aside")

    def test_manifest_rejects_vacuous_file_and_command_assertions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "artifact.txt"
            artifact.write_text("anything", encoding="utf-8")
            for assertion in (
                {"id": "file", "type": "file", "path": str(artifact)},
                {"id": "command", "type": "command", "argv": ["/bin/test", "-f", str(artifact)]},
            ):
                path = root / f"{assertion['id']}.json"
                path.write_text(json.dumps({
                    "schema_version": 1, "harness": "hermes", "prompt": "Verify",
                    "assertions": [assertion],
                }), encoding="utf-8")
                with self.assertRaises(ManifestError):
                    load_manifest(path, "hermes")

    def test_manifest_rejects_requirement_self_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "artifact.txt"
            artifact.write_text("unrelated", encoding="utf-8")
            path = root / "manifest.json"
            path.write_text(json.dumps({
                "schema_version": 1, "harness": "hermes", "prompt": "Do the requested work",
                "assertions": [{
                    "id": "unrelated", "type": "file", "path": str(artifact),
                    "contains": "unrelated", "covers": ["R001"],
                }],
            }), encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(path, "hermes")

    def test_manifest_cannot_self_certify_independent_review(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kernel = CompletionKernel(ContractStore(root / "state"), mode="strict")
            contract = kernel.start(
                harness="hermes", session_id="high", prompt="Perform the security review",
                risk_tier="high", non_trivial=True,
            )
            evidence = root / "evidence.json"
            evidence.write_text("{}", encoding="utf-8")
            with self.assertRaises(ManifestError):
                integrate_manifest_results(
                    kernel,
                    harness="hermes",
                    session_id="high",
                    contract_id=contract["contract_id"],
                    manifest={"verify_gates": ["independent_review"]},
                    results=[],
                    evidence_path=evidence,
                )

    def test_manifest_cannot_self_certify_specialized_runtime_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kernel = CompletionKernel(ContractStore(root / "state"), mode="strict")
            contract = kernel.start(
                harness="hermes", session_id="runtime", prompt="Implement the runtime",
                task_class="agent_runtime", risk_tier="high", non_trivial=True,
            )
            evidence = root / "evidence.json"
            evidence.write_text("{}", encoding="utf-8")
            with self.assertRaises(ManifestError):
                integrate_manifest_results(
                    kernel, harness="hermes", session_id="runtime", contract_id=contract["contract_id"],
                    manifest={"verify_gates": ["live_runtime_proof"]}, results=[], evidence_path=evidence,
                )

    def test_auto_finalize_renders_one_fresh_report_after_gate_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kernel = CompletionKernel(ContractStore(root / "state"), mode="strict")
            contract = kernel.start(harness="hermes", session_id="auto", prompt="Create the artifact")
            artifact = root / "artifact.txt"
            artifact.write_text("done\n", encoding="utf-8")
            results = [{
                "id": "file", "type": "file", "required": True, "passed": True,
                "covers": [],
            }]
            manifest = {
                "harness": "hermes", "verify_gates": ["task_verification"], "auto_finalize": True,
            }
            evidence = root / "manifest-readback.json"
            evidence.write_text("{}", encoding="utf-8")
            for requirement in contract["requirements"]:
                kernel.verify_requirement(
                    "hermes", "auto", requirement["id"], f"file:{evidence}"
                )
            integrated = integrate_manifest_results(
                kernel, harness="hermes", session_id="auto", contract_id=contract["contract_id"],
                manifest=manifest, results=results, evidence_path=evidence,
            )
            self.assertTrue(integrated["closed"])
            self.assertTrue(integrated["report"].is_file())
            self.assertIsNone(kernel.status("hermes", "auto"))
            archived = json.loads(next((root / "state" / "history").glob("*.json")).read_text())
            gate = next(item for item in archived["gates"] if item["id"] == "final_report")
            record = next(item for item in archived["evidence_records"] if item["id"] in gate["evidence_links"])
            self.assertEqual(
                record["evidence"],
                "internal:final-report-sha256:" + hashlib.sha256(
                    integrated["report"].read_text(encoding="utf-8").encode()
                ).hexdigest(),
            )

    def test_untrusted_result_mapping_cannot_verify_or_close_requirement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kernel = CompletionKernel(ContractStore(root / "state"), mode="strict")
            contract = kernel.start(harness="hermes", session_id="mapping", prompt="Do the requested work")
            evidence = root / "manifest-readback.json"
            evidence.write_text("{}", encoding="utf-8")
            result = integrate_manifest_results(
                kernel,
                harness="hermes",
                session_id="mapping",
                contract_id=contract["contract_id"],
                manifest={"verify_gates": ["task_verification"], "auto_finalize": True},
                results=[{
                    "id": "unrelated", "type": "file", "required": True,
                    "passed": True, "covers": ["R001"],
                }],
                evidence_path=evidence,
            )
            self.assertFalse(result["closed"])
            self.assertEqual(result["missing_requirements"], ["R001"])
            current = kernel.status("hermes", "mapping")
            self.assertEqual(current["requirements"][0]["status"], "unproven")


if __name__ == "__main__":
    unittest.main()
