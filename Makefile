.PHONY: test lint shell-check release-verify

PYTHON ?= python3

test:
	$(PYTHON) -B -m pytest -q -p no:cacheprovider

lint:
	ruff check .

shell-check:
	sh -n scripts/install-health-runtime scripts/activate-health-launchagent
	/usr/bin/plutil -lint runtime/com.drew.agent-completion-health.plist

release-verify: lint shell-check test
	git diff --check
