#!/usr/bin/env bash
set -Eeuo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔧 Installing HTTPX gateway dependency"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

BACKUP_DIR=".backups/httpx-dependency-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

for file in \
    requirements.txt \
    requirements-dev.txt \
    pyproject.toml \
    uv.lock \
    poetry.lock
do
    if [[ -f "$file" ]]; then
        cp "$file" "$BACKUP_DIR/$file"
    fi
done

echo
echo "📦 Installing HTTPX into the active virtual environment..."

python -m pip install \
    "httpx>=0.27,<1.0"

HTTPX_VERSION="$(
    python - <<'PY'
from importlib.metadata import version

print(version("httpx"))
PY
)"

echo "✅ HTTPX ${HTTPX_VERSION} installed"

echo
echo "📝 Recording runtime dependency..."

if [[ -f requirements.txt ]]; then
    export HTTPX_VERSION

    python <<'PY'
from __future__ import annotations

import os
import re
from pathlib import Path


path = Path("requirements.txt")
version = os.environ["HTTPX_VERSION"]

lines = path.read_text(
    encoding="utf-8"
).splitlines()

replacement = f"httpx=={version}"

pattern = re.compile(
    r"^\s*httpx(?:\[[^\]]+\])?"
    r"(?:\s*[<>=!~].*)?$",
    re.IGNORECASE,
)

updated: list[str] = []
replaced = False

for line in lines:
    if pattern.match(line):
        if not replaced:
            updated.append(replacement)
            replaced = True

        continue

    updated.append(line)

if not replaced:
    if updated and updated[-1].strip():
        updated.append("")

    updated.append(replacement)

path.write_text(
    "\n".join(updated).rstrip() + "\n",
    encoding="utf-8",
)

print(
    f"✅ requirements.txt now contains "
    f"{replacement}"
)
PY

elif [[ -f uv.lock ]] && command -v uv >/dev/null 2>&1; then
    uv add "httpx>=0.27,<1.0"
    echo "✅ Dependency recorded with uv"

elif [[ -f poetry.lock ]] && command -v poetry >/dev/null 2>&1; then
    poetry add "httpx>=0.27,<1.0"
    echo "✅ Dependency recorded with Poetry"

elif [[ -f pyproject.toml ]]; then
    python <<'PY'
from __future__ import annotations

import re
from pathlib import Path


path = Path("pyproject.toml")
text = path.read_text(
    encoding="utf-8"
)

if re.search(
    r'["\']httpx(?:\[[^\]]+\])?'
    r'(?:[<>=!~][^"\']*)?["\']',
    text,
    flags=re.IGNORECASE,
):
    print(
        "✅ HTTPX already recorded in pyproject.toml"
    )

else:
    pattern = re.compile(
        r"(?m)^(\s*dependencies\s*=\s*\[\s*)$"
    )

    match = pattern.search(text)

    if match:
        insertion = (
            match.group(1)
            + '\n    "httpx>=0.27,<1.0",'
        )

        text = (
            text[:match.start()]
            + insertion
            + text[match.end():]
        )

        path.write_text(
            text,
            encoding="utf-8",
        )

        print(
            "✅ Added HTTPX to pyproject.toml"
        )

    else:
        fallback = Path(
            "requirements-gateway.txt"
        )

        fallback.write_text(
            "httpx>=0.27,<1.0\n",
            encoding="utf-8",
        )

        print(
            "⚠️ pyproject.toml uses an unfamiliar "
            "dependency structure."
        )
        print(
            "✅ Created requirements-gateway.txt "
            "without modifying pyproject.toml."
        )
PY

else
    cat > requirements.txt <<EOF
httpx==${HTTPX_VERSION}
EOF

    echo "✅ Created requirements.txt"
fi

echo
echo "🔎 Verifying HTTPX..."

python <<'PY'
import httpx

print(f"HTTPX import successful: {httpx.__version__}")
print("AsyncClient available:", hasattr(httpx, "AsyncClient"))
PY

echo
echo "🔍 Compiling compatibility gateway..."

python -m compileall \
    backend/compatibility \
    backend/runtime_instances/llamacpp.py \
    backend/main.py \
    tests/test_compatibility_gateway.py

echo
echo "🧪 Running compatibility gateway tests..."

pytest -q \
    tests/test_compatibility_gateway.py

echo
echo "🧪 Running complete test suite..."

pytest -q

echo
echo "🏗️ Validating complete FastAPI application import..."

python <<'PY'
from backend.main import app

paths = {
    route.path
    for route in app.routes
}

required = {
    "/v1/models",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
    "/v1/messages",
    "/api/v1/compatibility",
}

missing = required - paths

if missing:
    raise RuntimeError(
        "Missing compatibility routes: "
        + ", ".join(sorted(missing))
    )

print("✅ FastAPI application imported")
print("✅ All compatibility routes registered")
PY

echo
echo "♻️ Restarting orchestrator API..."

mkdir -p .runtime

if [[ -f .runtime/uvicorn.pid ]]; then
    OLD_PID="$(
        cat .runtime/uvicorn.pid \
        2>/dev/null || true
    )"

    if [[ -n "$OLD_PID" ]]; then
        kill "$OLD_PID" \
            2>/dev/null || true
    fi
fi

pkill -f \
    "uvicorn backend.main:app" \
    2>/dev/null || true

sleep 2

nohup uvicorn backend.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    > .runtime/uvicorn.log \
    2>&1 &

echo $! > .runtime/uvicorn.pid

API_READY=false

for _ in $(seq 1 30); do
    if curl -fsS \
        http://127.0.0.1:8000/health \
        >/dev/null 2>&1
    then
        API_READY=true
        break
    fi

    sleep 1
done

if [[ "$API_READY" != "true" ]]; then
    echo "❌ Orchestrator API failed to restart"
    echo
    cat .runtime/uvicorn.log || true
    exit 1
fi

echo "✅ Orchestrator API restarted"

echo
echo "🔌 Compatibility gateway information:"

curl -fsS \
    http://127.0.0.1:8000/api/v1/compatibility \
    | python -m json.tool

echo
echo "🤖 Models exposed through the stable endpoint:"

curl -fsS \
    http://127.0.0.1:8000/v1/models \
    | python -m json.tool

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🏆 UNIVERSAL COMPATIBILITY GATEWAY READY"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "OpenAI-compatible base URL:"
echo "  http://127.0.0.1:8000/v1"
echo
echo "Models:"
echo "  http://127.0.0.1:8000/v1/models"
echo
echo "OpenAPI schema:"
echo "  http://127.0.0.1:8000/openapi.json"
echo
echo "Swagger UI:"
echo "  http://127.0.0.1:8000/docs"
echo
echo "Backup:"
echo "  $BACKUP_DIR"
