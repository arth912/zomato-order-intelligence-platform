PY=PYTHONPATH=. .venv/bin/python
.PHONY: setup test test-foundation specs policy security data
setup:
	uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
test-foundation:
	$(PY) -m pytest -m "foundation or security" -q
test:
	$(PY) -m pytest -q
specs:
	$(PY) scripts/check_specs.py
policy:
	$(PY) scripts/check_repo_policy.py
security:
	.venv/bin/bandit -q -r src app guardrails mlops scripts -x tests && .venv/bin/pip-audit -r requirements.txt
data:
	$(PY) data/generate_data.py
