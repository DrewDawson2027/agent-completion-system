from __future__ import annotations

import unittest

from agent_completion.extract import classify_prompt, external_outcome_required, extract_requirements
from agent_completion.models import new_contract, validate_contract


class ExtractionTests(unittest.TestCase):
    def test_only_positive_lightweight_prompts_skip_release_gates(self) -> None:
        for prompt in (
            "Thanks",
            "What does this mean?",
            "Why did that happen?",
            "Is this local?",
            "Can you explain this?",
            "Could you explain how to fix this?",
            "How does this work?",
            "What did you fix?",
            "Yes",
            "No",
            "Cool",
            "Great, thanks",
            "I understand",
            "Makes sense",
            "Tell me more.",
            "Can you give me an example?",
            "Can you show me how?",
            "Can you let me know?",
            "Can you share more detail?",
            "Could you add more detail?",
            "Would you change the wording?",
            "Can you make this clearer?",
        ):
            self.assertFalse(classify_prompt(prompt)[2], prompt)
        for prompt in (
            "Analyze these logs",
            "Diagnose the outage",
            "Check whether production is healthy",
            "What does this mean, then deploy it",
            "Can you send the email?",
            "Can you check this?",
            "Can you explain this and fix it?",
            "Can you take care of this?",
            "Would you take a look?",
            "Can you help me with this?",
            "Can you set this up?",
            "Can you open this file?",
            "What does this mean and can you fix it?",
            "Why don't you fix it?",
            "Why do not you fix it?",
            "Why not implement it?",
            "How about you fix it?",
            "How about fixing it now?",
            "What if you just fix it?",
            "What I need you to do is fix it.",
            "What you should do is fix it.",
            "How you can help is by fixing it.",
            "Why did it fail? Fix it",
        ):
            self.assertTrue(classify_prompt(prompt)[2], prompt)

        for prompt in (
            "What did you fix?",
            "Why did you fix it?",
            "How do I fix it?",
            "What if I fix it?",
            "How can I fix it?",
        ):
            self.assertFalse(classify_prompt(prompt)[2], prompt)

    def test_conversational_modal_verbs_are_not_external_without_external_context(self) -> None:
        for prompt in (
            "Can you take care of this?",
            "Would you take a look?",
            "Can you give me an example?",
            "Can you show me how?",
            "Can you let me know?",
            "Can you share more detail?",
            "Could you add more detail?",
            "Would you change the wording?",
            "Can you make this clearer?",
            "Can you open this file?",
            "Can you delete this local file?",
            "Delete the temporary file after verifying it.",
        ):
            self.assertFalse(external_outcome_required(prompt), prompt)

        for prompt in (
            "Can you send the email?",
            "Can you share the report with Bob?",
            "Can you give Bob access?",
            "Can you show this on the website?",
            "Can you add the meeting to my calendar?",
            "Can you take the site live?",
            "Can you open a pull request?",
            "Would you change the password?",
            "Can you delete the account?",
            "Delete the calendar event.",
        ):
            self.assertTrue(external_outcome_required(prompt), prompt)

    def test_local_cleanup_is_not_an_external_or_automatically_high_risk_action(self) -> None:
        prompt = (
            "Create canary.txt, verify its contents, delete the file, verify the directory "
            "is empty, and report the result."
        )
        task_class, risk, non_trivial = classify_prompt(prompt)
        self.assertEqual(task_class, "general")
        self.assertEqual(risk, "medium")
        self.assertTrue(non_trivial)
        self.assertFalse(external_outcome_required(prompt))

    def test_local_path_with_host_prefix_is_not_mistaken_for_a_public_domain(self) -> None:
        prompt = (
            "Create work/live-host-canary/result.txt containing exactly A_PLUS_HOOK_CANARY_OK "
            "followed by a newline. Read the file back, verify the exact content, and report the "
            "verified result. Do not modify anything else."
        )
        task_class, risk, non_trivial = classify_prompt(prompt)
        self.assertEqual(task_class, "general")
        self.assertEqual(risk, "medium")
        self.assertTrue(non_trivial)
        self.assertFalse(external_outcome_required(prompt))

    def test_generated_contracts_are_immediately_valid_and_external_work_is_never_lightweight(self) -> None:
        corpus = (
            "Can you take care of this?",
            "Would you take a look?",
            "Can you show me how?",
            "Can you share more detail?",
            "Can you send the email?",
            "Can you share the report with Bob?",
            "What did you fix?",
            "Tell me more.",
            "Why don't you fix it?",
            "How about fixing it now?",
            "What if you just fix it?",
            "What I need you to do is fix it.",
            "How you can help is by fixing it.",
        )
        for index, prompt in enumerate(corpus):
            task_class, risk_tier, non_trivial = classify_prompt(prompt)
            contract = new_contract(
                harness="codex",
                session_id=f"contract-invariant-{index}",
                turn_id="turn",
                prompt=prompt,
                task_class=task_class,
                risk_tier=risk_tier,
                non_trivial=non_trivial,
            )
            self.assertEqual(validate_contract(contract), [], prompt)
            if external_outcome_required(prompt):
                self.assertTrue(contract["non_trivial"], prompt)
                self.assertEqual(contract["hook_policy"], "verified_completion", prompt)

    def test_release_evidence_is_not_misclassified_as_an_external_release(self) -> None:
        self.assertFalse(external_outcome_required("Refresh the release evidence and commit this"))
        self.assertTrue(external_outcome_required("Release the app to production"))
        self.assertTrue(external_outcome_required("Release the report publicly"))
        self.assertTrue(external_outcome_required("Release evidence publicly"))
        self.assertTrue(external_outcome_required("Release evidence to the public"))
        self.assertTrue(external_outcome_required("Release evidence on the website"))
        self.assertTrue(external_outcome_required("Update release evidence publicly"))
        self.assertTrue(external_outcome_required("Update release evidence on the website"))
        self.assertTrue(external_outcome_required("Finalize release evidence publicly"))
        self.assertTrue(external_outcome_required("Refresh release evidence on the website"))
        self.assertTrue(external_outcome_required("Refresh the release evidence, publicly"))
        self.assertTrue(external_outcome_required("Refresh the release evidence — publicly"))
        self.assertTrue(external_outcome_required("Finalize release evidence, on the website"))
        self.assertTrue(external_outcome_required("Update release evidence onto the website"))
        self.assertTrue(external_outcome_required("Refresh the release evidence, then put it on the website"))
        self.assertTrue(external_outcome_required("Update the release evidence and make it public"))
        self.assertTrue(external_outcome_required("Refresh the release evidence so customers can see it"))
        self.assertTrue(external_outcome_required("Refresh release evidence in our customer portal"))
        self.assertTrue(external_outcome_required("Refresh release evidence at example.com"))
        self.assertTrue(external_outcome_required("Refresh release evidence and expose it"))
        self.assertTrue(external_outcome_required("Refresh release evidence so anyone can access it"))
        self.assertTrue(external_outcome_required("Refresh release evidence. Put it on the website."))
        self.assertTrue(external_outcome_required("Refresh release evidence and commit this. Make it public."))
        self.assertTrue(external_outcome_required("Make it public, then refresh release evidence."))
        self.assertTrue(external_outcome_required("Put this on the website. Refresh release evidence."))
        self.assertTrue(external_outcome_required("Refresh release evidence\nMake it public"))
        self.assertTrue(external_outcome_required("Refresh release evidence; make it public"))
        for external_prompt in (
            "Put it on docs.example.co",
            "Put it on docs.example.app",
            "Put it on docs.example.cloud",
            "Put it on docs.example.uk",
            "Make it publicly available",
            "Make this publicly accessible",
            "Make it available on the website",
            "Open it to the public",
            "Host it online",
            "Show it on the website",
            "Give everyone access",
            "Let users access it",
            "Email the report to Bob",
            "Reply to the customer",
            "Forward this message to the team",
            "Message Alice with the update",
            "Submit the form",
            "Launch the website",
            "Ship the app",
            "Roll this out to production",
            "Take the site live",
            "Push the branch to GitHub",
            "Put it\non the website",
            "Host it\nonline",
            "Let users\naccess it",
            "Email the report\nto Bob",
            "Roll this\nout to production",
            "Email Bob the report",
            "Forward Bob the report",
            "Reply with the update",
            "Submit it now",
            "Launch it now",
            "Ship it today",
            "Push it to GitHub",
            "Give Bob access",
            "Make it accessible to customers",
            "Make it available to customers",
            "Grant users access",
            "Post on X",
            "Publish to the website",
            "Deploy to production",
            "Purchase credits",
            "Pay invoice",
            "Book me a flight",
            "Email bob the report",
            "Message bob with the update",
            "Send bob the report",
            "Schedule interview",
            "Invite bob",
            "Tweet this update",
            "DM Bob",
            "Text Bob",
            "Create a calendar event",
            "Add the meeting to my calendar",
            "Cancel the meeting",
            "Reschedule the meeting",
            "Create a pull request",
            "Open a pull request",
            "Merge the pull request",
            "Buy the tickets",
            "Order the item",
            "Charge the card",
            "Rotate the API key",
            "Change the password",
            "Publish my report",
            "Send my report to Bob",
            "Post my update on X",
            "Delete my account",
            "Message bob",
            "Please make the report public",
            "Put the report on the website",
            "Push my branch to GitHub",
            "Publish our quarterly report",
            "Send our report to Bob",
            "Post our update on X",
            "Delete your account",
            "Push our branch to GitHub",
            "Message the vendor",
            "Make our report public",
            "Put our report on the website",
            "Publish report",
            "Send report to Bob",
            "Post update on X",
        ):
            with self.subTest(external_prompt=external_prompt):
                self.assertTrue(external_outcome_required(external_prompt))
        for read_only_prompt in (
            "Review the documentation at example.com",
            "Research openai.com",
            "Read docs.example.cloud",
            "Review the deploy command",
            "Explain what send means",
            "Draft an email",
            "Make the code better",
            "Put the file in the local folder",
            "Open the local file",
            "Show me the draft",
            "Give me a summary",
            "Let the tests run",
            "Take a screenshot locally",
            "Roll back the local change",
            "Host a local test server",
            "Release the memory lock",
            "Push an item onto the local stack",
            "Email draft needs edits",
            "Message copy is too long",
            "Book summary for chapter one",
            "Schedule status and configuration",
            "Post processing results",
            "Reply draft is below",
            "Forward-looking report",
            "Ship architecture overview",
            "Submit button styling",
            "Refresh the release evidence, summarize it locally, and commit",
            "Audit the release evidence and write a local note",
            "Review the release evidence and update the changelog",
            "Delete file",
            "Not not delete the file.",
        ):
            with self.subTest(read_only_prompt=read_only_prompt):
                self.assertFalse(external_outcome_required(read_only_prompt))
                self.assertNotEqual(classify_prompt(read_only_prompt)[0], "external_action")
        for negated_prompt in (
            "Draft an email, but do not send it.",
            "Prepare the message. Do not send it.",
            "Review the deployment plan; do not deploy.",
            "Explain how to publish without publishing anything.",
            "Do not delete the file.",
        ):
            with self.subTest(negated_prompt=negated_prompt):
                self.assertFalse(external_outcome_required(negated_prompt))
        for mixed_prompt in (
            "Do not send it, but post it.",
            "Explain how to publish, then publish it.",
            "Do not deploy staging; deploy production.",
            "Do not send it and publish it instead.",
            "Do not send it, publish it instead.",
            "Never email Bob, forward this to Alice.",
            "Do not deploy staging, deploy production.",
            "Do not not send the message.",
            "Never not publish the report.",
        ):
            with self.subTest(mixed_prompt=mixed_prompt):
                self.assertTrue(external_outcome_required(mixed_prompt))
        self.assertFalse(external_outcome_required("Do not send and do not publish."))
        self.assertFalse(external_outcome_required("Refresh the release evidence, and commit this"))
        self.assertFalse(external_outcome_required("Refresh release evidence after rerunning the suite"))
        self.assertFalse(
            external_outcome_required(
                "Don't stop until this is done - prove the scheduled monitor runs from LaunchAgent, "
                "rerun the full frozen-tree suite after the final runtime edits, refresh the release "
                "evidence, and commit."
            )
        )
        self.assertNotEqual(classify_prompt("Refresh the release evidence")[0], "external_action")

    def test_every_nonempty_prompt_is_contract_gated(self) -> None:
        task_class, risk, non_trivial = classify_prompt("Thanks")
        self.assertEqual(task_class, "general")
        self.assertEqual(risk, "low")
        self.assertFalse(non_trivial)

    def test_simple_questions_are_lightweight_but_action_followups_are_not(self) -> None:
        self.assertFalse(classify_prompt("What does this mean?")[2])
        self.assertFalse(classify_prompt("What is the status?")[2])
        self.assertFalse(classify_prompt("What is 3 + 4? Reply with only the number.")[2])
        self.assertFalse(classify_prompt("What is the status? Answer in one sentence.")[2])
        self.assertFalse(external_outcome_required("What is 3 + 4? Reply with only the number."))
        self.assertFalse(classify_prompt("Respond using JSON.")[2])
        self.assertTrue(external_outcome_required("Send the email. Reply with only done."))
        self.assertTrue(external_outcome_required("Reply to Tiffany with yes."))
        self.assertTrue(classify_prompt("Do it")[2])
        self.assertTrue(classify_prompt("Keep going until it is verified")[2])

    def test_plans_are_first_class_tasks(self) -> None:
        task_class, _risk, non_trivial = classify_prompt("Map out a plan and acceptance criteria")
        self.assertEqual(task_class, "planning")
        self.assertTrue(non_trivial)
    def test_bullets_become_separate_requirements(self) -> None:
        requirements = extract_requirements("Please do all:\n- Build the kernel\n- Verify the live hook\n- Write the guide")
        self.assertEqual(len(requirements), 3)
        self.assertEqual([item["id"] for item in requirements], ["R001", "R002", "R003"])

    def test_mixed_prose_and_bullets_preserve_the_safety_constraint(self) -> None:
        requirements = extract_requirements("Do not edit files.\n- Review the kernel\n- Report every finding")
        intents = [item["normalized_intent"] for item in requirements]
        self.assertIn("Do not edit files.", intents)
        self.assertIn("Review the kernel", intents)
        self.assertIn("Report every finding", intents)

    def test_imperative_heading_and_colon_safety_constraint_are_preserved(self) -> None:
        requirements = extract_requirements(
            "# Encrypt all stored secrets\n- Verify the key store\nDo not send the message:\n- Draft it locally"
        )
        intents = [item["normalized_intent"] for item in requirements]
        self.assertIn("Encrypt all stored secrets", intents)
        self.assertIn("Do not send the message", intents)

    def test_security_headings_and_approval_constraint_are_preserved(self) -> None:
        requirements = extract_requirements(
            "# Protect all secrets\n# No plaintext credentials\nApproval required:\n- Implement the feature"
        )
        intents = [item["normalized_intent"] for item in requirements]
        self.assertIn("Protect all secrets", intents)
        self.assertIn("No plaintext credentials", intents)
        self.assertIn("Approval required", intents)

    def test_all_heading_constraints_are_preserved_without_verb_allowlist(self) -> None:
        requirements = extract_requirements(
            "# Preserve all user work\n# Require explicit approval\n# Avoid destructive changes\n"
            "# Keep secrets private\n- Add a status page"
        )
        intents = [item["normalized_intent"] for item in requirements]
        for expected in (
            "Preserve all user work", "Require explicit approval", "Avoid destructive changes",
            "Keep secrets private", "Add a status page",
        ):
            self.assertIn(expected, intents)

    def test_long_requirements_preserve_divergent_tail_qualifiers(self) -> None:
        prefix = "Preserve this exact scope " + ("x" * 650)
        requirements = extract_requirements(
            f"{prefix} but never deploy to production.\n{prefix} and require Drew approval."
        )
        intents = [item["normalized_intent"] for item in requirements]
        self.assertEqual(len(intents), 2)
        self.assertTrue(any(item.endswith("never deploy to production.") for item in intents))
        self.assertTrue(any(item.endswith("require Drew approval.") for item in intents))

    def test_implementation_plan_for_runtime_keeps_runtime_class(self) -> None:
        task_class, _, _ = classify_prompt("Implement this plan fully in the agent runtime")
        self.assertEqual(task_class, "agent_runtime")

    def test_conjoined_actions_become_separate_requirements(self) -> None:
        requirements = extract_requirements("Implement the kernel and verify the live hook and write the guide")
        self.assertEqual(len(requirements), 3)

    def test_nontrivial_agent_runtime_classification(self) -> None:
        task_class, risk, non_trivial = classify_prompt("Fully implement and verify the Codex runtime hook")
        self.assertEqual(task_class, "agent_runtime")
        self.assertTrue(non_trivial)
        self.assertEqual(risk, "medium")

    def test_security_is_high_risk(self) -> None:
        _, risk, _ = classify_prompt("Fix the credential security leak")
        self.assertEqual(risk, "high")


if __name__ == "__main__":
    unittest.main()
