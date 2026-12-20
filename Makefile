.PHONY: help docs-build docs-serve

.DEFAULT_GOAL := help

help:
	@printf '%s\n' \
		'docs-build  Build the MkDocs site into ./site' \
		'docs-serve  Preview the site at http://127.0.0.1:8001/bayes-anomaly/'

docs-build:
	uv run --group docs mkdocs build --strict

docs-serve:
	uv run --group docs mkdocs serve --dev-addr 127.0.0.1:8001
