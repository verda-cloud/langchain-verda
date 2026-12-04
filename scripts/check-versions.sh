#!/usr/bin/env bash
# Run the unit tests against the minimum and newest compatible langchain-openai 1.x.
set -eu
cd "$(dirname "$0")/.."
project="$PWD"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for version in 'langchain-openai==1.1.0' 'langchain-openai>=1.1,<2'; do
    envdir="$work/$version"
    uv venv -q --python 3.11 "$envdir"
    uv pip install -q --python "$envdir" "$project" --group "$project/pyproject.toml:test" "$version"
    uv pip show --python "$envdir" langchain-openai | head -n 2
    (cd "$work" && "$envdir/bin/python" -m pytest -q --disable-socket --allow-unix-socket "$project/tests/unit_tests")
done
