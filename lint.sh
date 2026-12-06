#!/bin/bash
set -o errexit

# Lint using ruff (fast Python linter) and ty (static type checker)
# Run from project root directory

if [[ -z "${PYTHON:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
        PYTHON="${VIRTUAL_ENV}/bin/python"
    elif [[ -x ".venv/bin/python" ]]; then
        PYTHON=".venv/bin/python"
    else
        PYTHON="$(command -v python || command -v python3)"
    fi
fi

PYTHON_EXE="$("${PYTHON}" -c 'import sys; print(sys.executable)')"

echo "Running ruff linter..."
"${PYTHON}" -m ruff check mhcflurry/ test/ --output-format=concise
echo "Passes ruff check"

echo "Running ty type checker..."
"${PYTHON}" -m ty check --error-on-warning --python "${PYTHON_EXE}" mhcflurry
echo "Passes ty check"
