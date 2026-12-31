.PHONY: test integration_test lint format check_versions

MODELS ?= kimi-k3-1-pro kimi-k3-2-flash deepseek-4-1-flash-1214 glm-5-4 qwen4-max

# Offline unit tests, with network access blocked.
test:
	uv run --group test pytest -q --disable-socket --allow-unix-socket tests/unit_tests

# Billable: calls Verda endpoints. Needs VERDA_INFERENCE_API_KEY and all models enabled.
integration_test:
	VERDA_LIVE_TESTS=1 uv run --group test --group test_integration pytest -q tests/integration_tests/test_models.py -x
	for model in $(MODELS); do \
		VERDA_LIVE_TESTS=1 VERDA_TEST_MODEL="$$model" uv run --group test --group test_integration \
			pytest -q tests/integration_tests/test_live_standard.py -x || exit 1; \
	done

lint:
	uv run --group lint ruff check .

format:
	uv run --group lint ruff check --fix .

# Re-run the unit tests against the minimum and newest langchain-openai 1.x.
check_versions:
	bash scripts/check-versions.sh
