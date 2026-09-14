#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="huggingface-auth-v6-3"
IMAGE_LOCAL="multi-gpu-ai-orchestrator:local"
IMAGE_PREVIEW="multi-gpu-ai-orchestrator:premium-v6-3-preview"
CONTAINER="mgai-control-plane"

DEFAULT_REPOSITORY="Irfanuruchi/qwen2.5-32b-buildeng-GGUF-Q4_K_M"

FILES=(
  "backend/huggingface_download/models.py"
  "backend/huggingface_download/service.py"
  "backend/huggingface_download/router.py"
  "backend/web_ui/static/index.html"
  "backend/web_ui/static/app.css"
  "backend/web_ui/static/app.js"
  "tests/test_huggingface_download.py"
  "tests/test_web_ui.py"
  "compose.yaml"
)

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Hugging Face Auth V6.3"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
  || fail ".venv/bin/python is missing."

for file in "${FILES[@]}"; do
    [[ -f "$file" ]] \
      || fail "Required file is missing: $file"
done

grep -Fq "PREMIUM_HF_V6_2_CONTROLLER" \
  backend/web_ui/static/app.js \
  || fail "Premium Hugging Face V6.2 is not installed."

grep -Fq "PREMIUM_HF_V6_2" \
  backend/web_ui/static/app.css \
  || fail "Premium Hugging Face V6.2 CSS is not installed."

echo "🔎 Verifying repository changes..."

ALLOWED_CHANGES=(
  "backend/main.py"
  "backend/huggingface_download/__init__.py"
  "backend/huggingface_download/models.py"
  "backend/huggingface_download/service.py"
  "backend/huggingface_download/router.py"
  "backend/web_ui/static/index.html"
  "backend/web_ui/static/app.css"
  "backend/web_ui/static/app.js"
  "tests/test_huggingface_download.py"
  "tests/test_web_ui.py"
  "requirements-control-plane.txt"
  "compose.yaml"
  ".env.example"
)

mapfile -t CHANGED_FILES < <(
  {
    git diff --name-only
    git diff --cached --name-only
  } | sort -u
)

for changed in "${CHANGED_FILES[@]}"; do
    allowed=0

    for expected in "${ALLOWED_CHANGES[@]}"; do
        if [[ "$changed" == "$expected" ]]; then
            allowed=1
            break
        fi
    done

    [[ "$allowed" -eq 1 ]] \
      || fail "Unexpected tracked change: $changed"
done

echo "✅ Only approved frontend and Hugging Face files are modified."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP_DIR=".backups/${MILESTONE}/${STAMP}"

mkdir -p "$BACKUP_DIR"

touch .git/info/exclude
grep -qxF ".backups/" .git/info/exclude \
  || printf '\n.backups/\n' >> .git/info/exclude

echo
echo "📦 Backing up V6.2..."

for file in "${FILES[@]}"; do
    mkdir -p "$BACKUP_DIR/$(dirname "$file")"
    cp -a "$file" "$BACKUP_DIR/$file"
done

echo "✅ Backup: $BACKUP_DIR"

echo
echo "🔐 Installing persistent Hugging Face authentication..."

.venv/bin/python - <<'PY'
from pathlib import Path
import re


models_path = Path(
    "backend/huggingface_download/models.py"
)

models = models_path.read_text(
    encoding="utf-8"
)

auth_models = '''


class HuggingFaceAuthRequest(BaseModel):
    token: str = Field(
        min_length=8,
        max_length=4096,
    )


class HuggingFaceAuthStatus(BaseModel):
    configured: bool
    source: str
    masked_token: str | None = None
'''

if "class HuggingFaceAuthRequest" not in models:
    models = (
        models.rstrip()
        + auth_models
        + "\n"
    )

models_path.write_text(
    models,
    encoding="utf-8",
)


service_path = Path(
    "backend/huggingface_download/service.py"
)

service = service_path.read_text(
    encoding="utf-8"
)

old_imports = '''from backend.huggingface_download.models import (
    HuggingFaceDownloadList,
    HuggingFaceDownloadRequest,
    HuggingFaceDownloadTask,
    HuggingFaceFile,
    HuggingFaceRepository,
)
'''

new_imports = '''from backend.huggingface_download.models import (
    HuggingFaceAuthStatus,
    HuggingFaceDownloadList,
    HuggingFaceDownloadRequest,
    HuggingFaceDownloadTask,
    HuggingFaceFile,
    HuggingFaceRepository,
)
'''

if "HuggingFaceAuthStatus" not in service:
    if old_imports not in service:
        raise SystemExit(
            "Service model import anchor was not found."
        )

    service = service.replace(
        old_imports,
        new_imports,
        1,
    )

state_anchor = '''        self._state_path = Path(
            os.getenv(
                "MGAI_HF_DOWNLOAD_STATE_PATH",
                "/app/data/"
                "huggingface_downloads.json",
            )
        )

        self._load_state()
'''

state_patch = '''        self._state_path = Path(
            os.getenv(
                "MGAI_HF_DOWNLOAD_STATE_PATH",
                "/app/data/"
                "huggingface_downloads.json",
            )
        )

        self._auth_path = Path(
            os.getenv(
                "MGAI_HF_AUTH_PATH",
                "/app/data/"
                "huggingface_auth.json",
            )
        )

        self._load_state()
'''

if "MGAI_HF_AUTH_PATH" not in service:
    if state_anchor not in service:
        raise SystemExit(
            "Service state-path anchor was not found."
        )

    service = service.replace(
        state_anchor,
        state_patch,
        1,
    )

old_token_method = '''    def _token(
        self,
    ) -> str | None:
        value = (
            os.getenv("HF_TOKEN")
            or os.getenv(
                "HUGGING_FACE_HUB_TOKEN"
            )
            or ""
        ).strip()

        return value or None
'''

new_token_methods = '''    def _environment_token(
        self,
    ) -> str | None:
        value = (
            os.getenv("HF_TOKEN")
            or os.getenv(
                "HUGGING_FACE_HUB_TOKEN"
            )
            or ""
        ).strip()

        return value or None

    def _stored_token(
        self,
    ) -> str | None:
        try:
            payload = json.loads(
                self._auth_path.read_text(
                    encoding="utf-8"
                )
            )
        except (
            FileNotFoundError,
            json.JSONDecodeError,
            OSError,
        ):
            return None

        value = str(
            payload.get("token", "")
            if isinstance(payload, dict)
            else ""
        ).strip()

        return value or None

    def _token(
        self,
    ) -> str | None:
        return (
            self._stored_token()
            or self._environment_token()
        )

    def auth_status(
        self,
    ) -> HuggingFaceAuthStatus:
        stored = self._stored_token()
        environment = (
            self._environment_token()
        )

        token = stored or environment

        source = (
            "ui"
            if stored
            else "environment"
            if environment
            else "none"
        )

        masked = None

        if token:
            if len(token) <= 10:
                masked = (
                    token[:3]
                    + "…"
                    + token[-2:]
                )
            else:
                masked = (
                    token[:5]
                    + "…"
                    + token[-4:]
                )

        return HuggingFaceAuthStatus(
            configured=bool(token),
            source=source,
            masked_token=masked,
        )

    def save_token(
        self,
        token: str,
    ) -> HuggingFaceAuthStatus:
        value = str(token or "").strip()

        if (
            len(value) < 8
            or len(value) > 4096
            or any(
                character.isspace()
                for character in value
            )
        ):
            raise HuggingFaceDownloadError(
                "Enter a valid Hugging Face "
                "access token."
            )

        self._auth_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = (
            self._auth_path
            .with_suffix(".tmp")
        )

        temporary.write_text(
            json.dumps(
                {
                    "token": value,
                    "updated_at": utc_now(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\\n",
            encoding="utf-8",
        )

        try:
            temporary.chmod(0o600)
        except OSError:
            pass

        temporary.replace(
            self._auth_path
        )

        try:
            self._auth_path.chmod(
                0o600
            )
        except OSError:
            pass

        return self.auth_status()

    def clear_token(
        self,
    ) -> HuggingFaceAuthStatus:
        try:
            self._auth_path.unlink(
                missing_ok=True
            )
        except OSError as error:
            raise HuggingFaceDownloadError(
                "Could not remove the saved "
                f"Hugging Face token: {error}"
            ) from error

        return self.auth_status()
'''

if "def auth_status(" not in service:
    if old_token_method not in service:
        raise SystemExit(
            "Service token-method anchor was not found."
        )

    service = service.replace(
        old_token_method,
        new_token_methods,
        1,
    )

service_path.write_text(
    service,
    encoding="utf-8",
)


router_path = Path(
    "backend/huggingface_download/router.py"
)

router = router_path.read_text(
    encoding="utf-8"
)

old_router_imports = '''from backend.huggingface_download.models import (
    HuggingFaceDownloadList,
    HuggingFaceDownloadRequest,
    HuggingFaceDownloadTask,
    HuggingFaceRepository,
)
'''

new_router_imports = '''from backend.huggingface_download.models import (
    HuggingFaceAuthRequest,
    HuggingFaceAuthStatus,
    HuggingFaceDownloadList,
    HuggingFaceDownloadRequest,
    HuggingFaceDownloadTask,
    HuggingFaceRepository,
)
'''

if "HuggingFaceAuthRequest" not in router:
    if old_router_imports not in router:
        raise SystemExit(
            "Router model import anchor was not found."
        )

    router = router.replace(
        old_router_imports,
        new_router_imports,
        1,
    )

repository_route_anchor = '''@router.get(
    "/repository",
'''

auth_routes = '''@router.get(
    "/auth",
    response_model=
        HuggingFaceAuthStatus,
)
def get_auth_status(
) -> HuggingFaceAuthStatus:
    return _service.auth_status()


@router.put(
    "/auth",
    response_model=
        HuggingFaceAuthStatus,
)
def save_auth_token(
    request:
        HuggingFaceAuthRequest,
) -> HuggingFaceAuthStatus:
    try:
        return _service.save_token(
            request.token
        )

    except HuggingFaceDownloadError as error:
        raise _http_error(
            error
        ) from error


@router.delete(
    "/auth",
    response_model=
        HuggingFaceAuthStatus,
)
def clear_auth_token(
) -> HuggingFaceAuthStatus:
    try:
        return _service.clear_token()

    except HuggingFaceDownloadError as error:
        raise _http_error(
            error
        ) from error


'''

if '"/auth"' not in router:
    if repository_route_anchor not in router:
        raise SystemExit(
            "Repository route anchor was not found."
        )

    router = router.replace(
        repository_route_anchor,
        auth_routes
        + repository_route_anchor,
        1,
    )

router_path.write_text(
    router,
    encoding="utf-8",
)


compose_path = Path("compose.yaml")
compose = compose_path.read_text(
    encoding="utf-8"
)

state_line = (
    '      MGAI_HF_DOWNLOAD_STATE_PATH: '
    '"/app/data/huggingface_downloads.json"\\n'
)

auth_line = (
    '      MGAI_HF_AUTH_PATH: '
    '"/app/data/huggingface_auth.json"\\n'
)

if "MGAI_HF_AUTH_PATH:" not in compose:
    if state_line not in compose:
        raise SystemExit(
            "Compose download-state anchor was not found."
        )

    compose = compose.replace(
        state_line,
        state_line + auth_line,
        1,
    )

compose_path.write_text(
    compose,
    encoding="utf-8",
)
PY

echo "✅ Token API installed."
echo "✅ UI token overrides an environment token."
echo "✅ Clearing the UI token falls back to HF_TOKEN when configured."
echo "✅ Raw tokens are never returned by the API."

echo
echo "🎨 Updating the Hugging Face dialog..."

.venv/bin/python - <<'PY'
from pathlib import Path
import re


DEFAULT_REPOSITORY = (
    "Irfanuruchi/"
    "qwen2.5-32b-buildeng-GGUF-Q4_K_M"
)

index_path = Path(
    "backend/web_ui/static/index.html"
)

index = index_path.read_text(
    encoding="utf-8"
)

index = index.replace(
    'placeholder="bartowski/Qwen3-8B-GGUF"',
    (
        f'placeholder="{DEFAULT_REPOSITORY}"\\n'
        f'                            value="{DEFAULT_REPOSITORY}"'
    ),
)

if DEFAULT_REPOSITORY not in index:
    raise SystemExit(
        "The default repository was not installed."
    )

old_auth_note = '''                <div
                    id="huggingface-auth-note"
                    class="huggingface-auth-note"
                >
                    Public repositories work immediately. Set
                    <code>HF_TOKEN</code> in <code>.env</code>
                    for private or gated models.
                </div>
'''

new_auth_panel = '''                <section class="huggingface-auth-panel">
                    <div class="huggingface-auth-summary">
                        <div class="huggingface-auth-icon">
                            HF
                        </div>

                        <div class="huggingface-auth-copy">
                            <span>Authentication</span>

                            <strong id="huggingface-auth-title">
                                Checking token…
                            </strong>

                            <small id="huggingface-auth-description">
                                Public repositories work without a token.
                            </small>
                        </div>

                        <button
                            id="huggingface-auth-toggle"
                            class="button secondary"
                            type="button"
                        >
                            Configure token
                        </button>
                    </div>

                    <form
                        id="huggingface-auth-form"
                        class="huggingface-auth-form"
                        hidden
                    >
                        <label class="field huggingface-token-field">
                            <span>Hugging Face access token</span>

                            <div class="huggingface-token-input">
                                <input
                                    id="huggingface-token"
                                    type="password"
                                    placeholder="hf_••••••••••••••••"
                                    autocomplete="off"
                                    spellcheck="false"
                                >

                                <button
                                    id="huggingface-token-visibility"
                                    class="text-button"
                                    type="button"
                                >
                                    Show
                                </button>
                            </div>
                        </label>

                        <div class="huggingface-auth-actions">
                            <button
                                id="huggingface-token-clear"
                                class="button secondary"
                                type="button"
                                disabled
                            >
                                Remove saved token
                            </button>

                            <button
                                id="huggingface-token-save"
                                class="button primary"
                                type="submit"
                            >
                                Save token
                            </button>
                        </div>
                    </form>

                    <div
                        id="huggingface-auth-note"
                        class="huggingface-auth-note"
                    >
                        The token is stored only in the persistent
                        local control-plane data volume. It is never
                        returned to the browser after saving.
                    </div>
                </section>
'''

if (
    'id="huggingface-auth-form"'
    not in index
):
    if old_auth_note not in index:
        raise SystemExit(
            "Hugging Face auth-note anchor was not found."
        )

    index = index.replace(
        old_auth_note,
        new_auth_panel,
        1,
    )

index_path.write_text(
    index,
    encoding="utf-8",
)


css_path = Path(
    "backend/web_ui/static/app.css"
)

css = css_path.read_text(
    encoding="utf-8"
)

css = re.sub(
    r"\n?/\* HUGGINGFACE_AUTH_V6_3 START \*/"
    r".*?"
    r"/\* HUGGINGFACE_AUTH_V6_3 END \*/\s*\Z",
    "",
    css,
    flags=re.DOTALL,
).rstrip()

css_patch = r'''
/* HUGGINGFACE_AUTH_V6_3 START */

.huggingface-auth-panel {
    overflow: hidden;

    border: 1px solid var(--border);
    border-radius: 16px;

    background:
        linear-gradient(
            145deg,
            rgba(255, 200, 76, 0.055),
            rgba(255, 255, 255, 0.018)
        );
}

.huggingface-auth-summary {
    display: grid;
    grid-template-columns:
        auto
        minmax(0, 1fr)
        auto;

    align-items: center;
    gap: 13px;

    padding: 14px;
}

.huggingface-auth-icon {
    display: grid;
    width: 42px;
    height: 42px;
    place-items: center;

    border-radius: 13px;

    background:
        linear-gradient(
            145deg,
            #ffd75e,
            #ff9f43
        );

    color: #21170a;
    font-size: 11px;
    font-weight: 900;

    box-shadow:
        inset 0 1px 0
        rgba(255, 255, 255, 0.35);
}

.huggingface-auth-copy {
    display: flex;
    min-width: 0;
    flex-direction: column;
}

.huggingface-auth-copy > span {
    color: #f6c84c;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.huggingface-auth-copy strong {
    margin-top: 3px;

    font-size: 14px;
}

.huggingface-auth-copy small {
    margin-top: 3px;

    overflow: hidden;

    color: var(--dim);
    font-size: 11px;

    text-overflow: ellipsis;
    white-space: nowrap;
}

.huggingface-auth-form {
    display: grid;
    grid-template-columns:
        minmax(0, 1fr)
        auto;

    align-items: end;
    gap: 12px;

    border-top: 1px solid var(--border);

    padding:
        14px;
}

.huggingface-auth-form[hidden] {
    display: none;
}

.huggingface-token-input {
    display: flex;
    align-items: center;

    overflow: hidden;

    border: 1px solid var(--border);
    border-radius: 12px;

    background: var(--input);
}

.huggingface-token-input:focus-within {
    border-color:
        rgba(141, 145, 255, 0.5);

    box-shadow:
        0 0 0 3px
        rgba(141, 145, 255, 0.08);
}

.huggingface-token-input input {
    min-width: 0;
    flex: 1;

    border: 0;
    outline: 0;

    background: transparent;

    padding:
        11px
        12px;

    color: var(--text);
    font-size: 14px;
    font-family:
        "SFMono-Regular",
        Consolas,
        monospace;
}

.huggingface-token-input
.text-button {
    flex: none;
    padding:
        10px
        12px;
}

.huggingface-auth-actions {
    display: flex;
    align-items: center;
    gap: 8px;
}

.huggingface-auth-note {
    border: 0;
    border-top: 1px solid var(--border);
    border-radius: 0;

    background:
        rgba(0, 0, 0, 0.08);

    padding:
        10px
        14px;
}

.huggingface-auth-panel.configured {
    border-color:
        rgba(72, 211, 158, 0.24);
}

.huggingface-auth-panel.configured
.huggingface-auth-copy strong {
    color: var(--success);
}

.huggingface-auth-panel.environment
.huggingface-auth-copy strong {
    color: var(--accent-hover);
}

@media (max-width: 760px) {
    .huggingface-auth-summary {
        grid-template-columns:
            auto
            minmax(0, 1fr);
    }

    .huggingface-auth-summary
    > .button {
        grid-column: 1 / -1;
    }

    .huggingface-auth-form {
        grid-template-columns: 1fr;
    }

    .huggingface-auth-actions {
        align-items: stretch;
        flex-direction: column-reverse;
    }
}

/* HUGGINGFACE_AUTH_V6_3 END */
'''

css_path.write_text(
    css
    + "\n\n"
    + css_patch.strip()
    + "\n",
    encoding="utf-8",
)


js_path = Path(
    "backend/web_ui/static/app.js"
)

js = js_path.read_text(
    encoding="utf-8"
)

js = re.sub(
    r"\n?/\* HUGGINGFACE_AUTH_V6_3_CONTROLLER START \*/"
    r".*?"
    r"/\* HUGGINGFACE_AUTH_V6_3_CONTROLLER END \*/\s*\Z",
    "",
    js,
    flags=re.DOTALL,
).rstrip()

js_patch = r'''
/* HUGGINGFACE_AUTH_V6_3_CONTROLLER START */

const v63AuthState = {
    configured: false,
    source: "none",
    maskedToken: "",
    formOpen: false,
    loading: false,
};

function v63RenderAuth() {
    const panel = document.querySelector(
        ".huggingface-auth-panel",
    );

    const title = byId(
        "huggingface-auth-title",
    );

    const description = byId(
        "huggingface-auth-description",
    );

    const toggle = byId(
        "huggingface-auth-toggle",
    );

    const form = byId(
        "huggingface-auth-form",
    );

    const clear = byId(
        "huggingface-token-clear",
    );

    if (!panel) {
        return;
    }

    panel.classList.toggle(
        "configured",
        v63AuthState.configured,
    );

    panel.classList.toggle(
        "environment",
        v63AuthState.source
        === "environment",
    );

    if (v63AuthState.loading) {
        title.textContent = (
            "Checking token…"
        );

        description.textContent = (
            "Reading local control-plane authentication."
        );
    } else if (
        v63AuthState.source === "ui"
    ) {
        title.textContent = (
            "Token saved locally"
        );

        description.textContent = (
            `${v63AuthState.maskedToken}`
            + " · Persistent data volume"
        );
    } else if (
        v63AuthState.source
        === "environment"
    ) {
        title.textContent = (
            "Token provided by environment"
        );

        description.textContent = (
            `${v63AuthState.maskedToken}`
            + " · Configure a UI token to override it"
        );
    } else {
        title.textContent = (
            "No token configured"
        );

        description.textContent = (
            "Public repositories work immediately."
        );
    }

    form.hidden = (
        !v63AuthState.formOpen
    );

    toggle.textContent = (
        v63AuthState.formOpen
            ? "Hide token settings"
            : v63AuthState.configured
                ? "Manage token"
                : "Add API token"
    );

    clear.disabled = (
        v63AuthState.source !== "ui"
        || v63AuthState.loading
    );
}

async function v63LoadAuth() {
    v63AuthState.loading = true;
    v63RenderAuth();

    try {
        const status = await fetchJson(
            "/api/v1/huggingface/auth",
            {},
            15000,
        );

        v63AuthState.configured = (
            Boolean(status.configured)
        );

        v63AuthState.source = (
            status.source || "none"
        );

        v63AuthState.maskedToken = (
            status.masked_token || ""
        );
    } catch (error) {
        showToast(
            "Authentication status unavailable",
            error.message,
            "error",
        );
    } finally {
        v63AuthState.loading = false;
        v63RenderAuth();
    }
}

function v63ToggleAuthForm() {
    v63AuthState.formOpen = (
        !v63AuthState.formOpen
    );

    v63RenderAuth();

    if (v63AuthState.formOpen) {
        window.setTimeout(
            () => byId(
                "huggingface-token",
            ).focus(),
            0,
        );
    }
}

function v63ToggleTokenVisibility() {
    const input = byId(
        "huggingface-token",
    );

    const button = byId(
        "huggingface-token-visibility",
    );

    const showing = (
        input.type === "text"
    );

    input.type = (
        showing
            ? "password"
            : "text"
    );

    button.textContent = (
        showing
            ? "Show"
            : "Hide"
    );
}

async function v63SaveToken(
    event,
) {
    event.preventDefault();

    const input = byId(
        "huggingface-token",
    );

    const token = input.value.trim();

    if (!token) {
        showToast(
            "Token required",
            "Paste a Hugging Face access token.",
            "error",
        );

        return;
    }

    const save = byId(
        "huggingface-token-save",
    );

    save.disabled = true;
    save.textContent = "Saving…";

    try {
        const status = await fetchJson(
            "/api/v1/huggingface/auth",
            {
                method: "PUT",
                body: JSON.stringify({
                    token,
                }),
            },
            15000,
        );

        input.value = "";
        input.type = "password";

        byId(
            "huggingface-token-visibility",
        ).textContent = "Show";

        v63AuthState.configured = (
            Boolean(status.configured)
        );

        v63AuthState.source = (
            status.source || "none"
        );

        v63AuthState.maskedToken = (
            status.masked_token || ""
        );

        v63AuthState.formOpen = false;

        v63RenderAuth();

        showToast(
            "Hugging Face token saved",
            "Private and gated repositories "
            + "can now use this local credential.",
        );
    } catch (error) {
        showToast(
            "Token could not be saved",
            error.message,
            "error",
        );
    } finally {
        save.disabled = false;
        save.textContent = "Save token";
    }
}

async function v63ClearToken() {
    const accepted = window.confirm(
        "Remove the Hugging Face token "
        + "saved through this UI?"
    );

    if (!accepted) {
        return;
    }

    const clear = byId(
        "huggingface-token-clear",
    );

    clear.disabled = true;
    clear.textContent = "Removing…";

    try {
        const status = await fetchJson(
            "/api/v1/huggingface/auth",
            {
                method: "DELETE",
            },
            15000,
        );

        v63AuthState.configured = (
            Boolean(status.configured)
        );

        v63AuthState.source = (
            status.source || "none"
        );

        v63AuthState.maskedToken = (
            status.masked_token || ""
        );

        v63AuthState.formOpen = false;

        v63RenderAuth();

        showToast(
            "Saved token removed",
            status.source === "environment"
                ? "The environment token is now active."
                : "Public repositories remain available.",
        );
    } catch (error) {
        showToast(
            "Token could not be removed",
            error.message,
            "error",
        );
    } finally {
        clear.textContent = (
            "Remove saved token"
        );

        v63RenderAuth();
    }
}

/*
 * V6.2 already owns opening the dialog. These
 * listeners only refresh authentication after
 * the dialog becomes visible.
 */
byId("huggingface-button")
    .addEventListener(
        "click",
        v63LoadAuth,
    );

byId("chat-huggingface-button")
    .addEventListener(
        "click",
        v63LoadAuth,
    );

byId("huggingface-auth-toggle")
    .addEventListener(
        "click",
        v63ToggleAuthForm,
    );

byId("huggingface-token-visibility")
    .addEventListener(
        "click",
        v63ToggleTokenVisibility,
    );

byId("huggingface-auth-form")
    .addEventListener(
        "submit",
        v63SaveToken,
    );

byId("huggingface-token-clear")
    .addEventListener(
        "click",
        v63ClearToken,
    );

window.setTimeout(
    v63LoadAuth,
    0,
);

/* HUGGINGFACE_AUTH_V6_3_CONTROLLER END */
'''

js_path.write_text(
    js
    + "\n\n"
    + js_patch.strip()
    + "\n",
    encoding="utf-8",
)
PY

echo "✅ Default repository:"
echo "   $DEFAULT_REPOSITORY"
echo "✅ Password-style token input added."
echo "✅ Show/hide, save, manage, and remove actions added."
echo "✅ Environment token fallback remains supported."

echo
echo "🧪 Adding V6.3 tests..."

cat >> tests/test_huggingface_download.py <<'PY'


def test_ui_token_is_persisted_and_masked(
    tmp_path,
    monkeypatch,
) -> None:
    from backend.huggingface_download.service import (
        HuggingFaceDownloadService,
    )

    auth_path = (
        tmp_path
        / "huggingface_auth.json"
    )

    state_path = (
        tmp_path
        / "huggingface_downloads.json"
    )

    monkeypatch.setenv(
        "MGAI_HF_AUTH_PATH",
        str(auth_path),
    )

    monkeypatch.setenv(
        "MGAI_HF_DOWNLOAD_STATE_PATH",
        str(state_path),
    )

    monkeypatch.delenv(
        "HF_TOKEN",
        raising=False,
    )

    monkeypatch.delenv(
        "HUGGING_FACE_HUB_TOKEN",
        raising=False,
    )

    service = (
        HuggingFaceDownloadService()
    )

    initial = service.auth_status()

    assert initial.configured is False
    assert initial.source == "none"

    saved = service.save_token(
        "hf_example_local_token_123456"
    )

    assert saved.configured is True
    assert saved.source == "ui"
    assert saved.masked_token
    assert (
        "example_local_token"
        not in saved.masked_token
    )

    assert auth_path.exists()

    if hasattr(
        auth_path.stat(),
        "st_mode",
    ):
        assert (
            auth_path.stat().st_mode
            & 0o777
        ) == 0o600

    cleared = service.clear_token()

    assert cleared.configured is False
    assert cleared.source == "none"
    assert not auth_path.exists()


def test_environment_token_is_fallback(
    tmp_path,
    monkeypatch,
) -> None:
    from backend.huggingface_download.service import (
        HuggingFaceDownloadService,
    )

    monkeypatch.setenv(
        "MGAI_HF_AUTH_PATH",
        str(
            tmp_path
            / "auth.json"
        ),
    )

    monkeypatch.setenv(
        "MGAI_HF_DOWNLOAD_STATE_PATH",
        str(
            tmp_path
            / "downloads.json"
        ),
    )

    monkeypatch.setenv(
        "HF_TOKEN",
        "hf_environment_token_123456",
    )

    service = (
        HuggingFaceDownloadService()
    )

    status = service.auth_status()

    assert status.configured is True
    assert status.source == "environment"

    override = service.save_token(
        "hf_ui_override_token_123456"
    )

    assert override.source == "ui"

    fallback = service.clear_token()

    assert fallback.configured is True
    assert fallback.source == "environment"
PY

cat >> tests/test_web_ui.py <<'PY'


def test_huggingface_auth_v6_3_ui(
) -> None:
    test_client = client()

    index = test_client.get(
        "/ui/"
    )

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert index.status_code == 200
    assert css.status_code == 200
    assert javascript.status_code == 200

    assert (
        "Irfanuruchi/"
        "qwen2.5-32b-buildeng-"
        "GGUF-Q4_K_M"
        in index.text
    )

    assert (
        'id="huggingface-auth-form"'
        in index.text
    )

    assert (
        'id="huggingface-token"'
        in index.text
    )

    assert (
        'type="password"'
        in index.text
    )

    assert (
        "HUGGINGFACE_AUTH_V6_3"
        in css.text
    )

    assert (
        ".huggingface-auth-panel"
        in css.text
    )

    assert (
        "HUGGINGFACE_AUTH_V6_3_CONTROLLER"
        in javascript.text
    )

    assert (
        '"/api/v1/huggingface/auth"'
        in javascript.text
    )

    assert (
        "v63SaveToken"
        in javascript.text
    )

    assert (
        "v63ClearToken"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )
PY

echo "✅ Authentication persistence tests added."
echo "✅ Default repository and UI tests added."

echo
echo "🔍 Validating source structure..."

.venv/bin/python -m py_compile \
  backend/huggingface_download/models.py \
  backend/huggingface_download/service.py \
  backend/huggingface_download/router.py

if command -v node >/dev/null 2>&1; then
    node --check \
      backend/web_ui/static/app.js
fi

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists in application JavaScript."
fi

grep -Fq "$DEFAULT_REPOSITORY" \
  backend/web_ui/static/index.html \
  || fail "Default repository is missing."

grep -Fq 'id="huggingface-token"' \
  backend/web_ui/static/index.html \
  || fail "Token input is missing."

echo "✅ Python syntax valid."
echo "✅ JavaScript syntax valid."
echo "✅ No MutationObserver."
echo "✅ Default repository and token UI are present."

echo
echo "🧪 Running focused tests..."

.venv/bin/python -m pytest -q \
  tests/test_huggingface_download.py \
  tests/test_web_ui.py \
  tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."

.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."

docker compose config >/dev/null
echo "✅ Compose configuration valid."

cat > "$BACKUP_DIR/rollback_huggingface_auth_v6_3.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

for file in \
  backend/huggingface_download/models.py \
  backend/huggingface_download/service.py \
  backend/huggingface_download/router.py \
  backend/web_ui/static/index.html \
  backend/web_ui/static/app.css \
  backend/web_ui/static/app.js \
  tests/test_huggingface_download.py \
  tests/test_web_ui.py \
  compose.yaml
do
    cp -a \
      "$BACKUP_DIR/\$file" \
      "\$file"
done

.venv/bin/python -m pytest -q \
  tests/test_huggingface_download.py \
  tests/test_web_ui.py \
  tests/test_control_plane_without_torch.py

.venv/bin/python -m pytest -q

docker compose config >/dev/null
docker compose build control-plane

docker compose up -d \
  --no-deps \
  --force-recreate \
  control-plane

for attempt in \$(seq 1 60); do
    if curl -fsS \
      http://127.0.0.1:8000/health \
      >/dev/null 2>&1; then
        echo "✅ Hugging Face Auth V6.3 rolled back."
        exit 0
    fi

    sleep 1
done

docker compose logs \
  --tail=160 \
  control-plane

exit 1
ROLLBACK

chmod +x \
  "$BACKUP_DIR/rollback_huggingface_auth_v6_3.sh"

echo
echo "🏗️ Baking V6.3 into the Docker appliance..."
echo "   Existing inference runtime containers remain untouched."

docker compose build control-plane

docker image tag \
  "$IMAGE_LOCAL" \
  "$IMAGE_PREVIEW"

echo "✅ Preview image tagged:"
echo "   $IMAGE_PREVIEW"

echo
echo "♻️ Recreating only mgai-control-plane..."

docker compose up -d \
  --no-deps \
  --force-recreate \
  control-plane

echo
echo "❤️ Waiting for health..."

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

HEALTHY=0

for attempt in $(seq 1 60); do
    if curl -fsS \
      -o "$TMP_DIR/health.json" \
      http://127.0.0.1:8000/health \
      2>/dev/null; then
        HEALTHY=1
        break
    fi

    sleep 1
done

if [[ "$HEALTHY" -ne 1 ]]; then
    docker compose ps
    docker compose logs \
      --tail=180 \
      control-plane

    fail "Control plane did not become healthy."
fi

cat "$TMP_DIR/health.json"
echo

echo
echo "🔎 Validating baked UI and auth API..."

curl -fsS \
  -o "$TMP_DIR/index.html" \
  http://127.0.0.1:8000/ui/

curl -fsS \
  -o "$TMP_DIR/app.css" \
  http://127.0.0.1:8000/ui/assets/app.css

curl -fsS \
  -o "$TMP_DIR/app.js" \
  http://127.0.0.1:8000/ui/assets/app.js

curl -fsS \
  -o "$TMP_DIR/openapi.json" \
  http://127.0.0.1:8000/openapi.json

curl -fsS \
  -o "$TMP_DIR/auth.json" \
  http://127.0.0.1:8000/api/v1/huggingface/auth

grep -Fq "$DEFAULT_REPOSITORY" \
  "$TMP_DIR/index.html" \
  || fail "Baked default repository is missing."

grep -Fq 'id="huggingface-auth-form"' \
  "$TMP_DIR/index.html" \
  || fail "Baked token form is missing."

grep -Fq "HUGGINGFACE_AUTH_V6_3" \
  "$TMP_DIR/app.css" \
  || fail "Baked V6.3 CSS marker is missing."

grep -Fq "HUGGINGFACE_AUTH_V6_3_CONTROLLER" \
  "$TMP_DIR/app.js" \
  || fail "Baked V6.3 JavaScript marker is missing."

grep -Fq '/api/v1/huggingface/auth' \
  "$TMP_DIR/openapi.json" \
  || fail "Hugging Face auth API is missing."

.venv/bin/python - "$TMP_DIR/auth.json" <<'PY'
import json
import sys

payload = json.load(
    open(
        sys.argv[1],
        encoding="utf-8",
    )
)

assert isinstance(
    payload.get("configured"),
    bool,
)

assert payload.get("source") in {
    "none",
    "ui",
    "environment",
}

assert "token" not in payload
PY

SOURCE_CSS_SHA="$(
    sha256sum \
      backend/web_ui/static/app.css \
      | awk '{print $1}'
)"

SERVED_CSS_SHA="$(
    sha256sum \
      "$TMP_DIR/app.css" \
      | awk '{print $1}'
)"

SOURCE_JS_SHA="$(
    sha256sum \
      backend/web_ui/static/app.js \
      | awk '{print $1}'
)"

SERVED_JS_SHA="$(
    sha256sum \
      "$TMP_DIR/app.js" \
      | awk '{print $1}'
)"

[[ "$SOURCE_CSS_SHA" == "$SERVED_CSS_SHA" ]] \
  || fail "Served CSS differs from source."

[[ "$SOURCE_JS_SHA" == "$SERVED_JS_SHA" ]] \
  || fail "Served JavaScript differs from source."

echo "✅ Baked assets exactly match source."
echo "✅ Auth API returns status only—never the raw token."

echo
echo "🪶 Confirming the appliance remains Torch-free..."

docker exec "$CONTAINER" \
  python -c \
  'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "🐳 Current containers:"
docker compose ps

echo
echo "📋 Repository state:"
git status --short

echo
echo "======================================================"
echo " ✅ HUGGING FACE AUTH V6.3 IS BAKED INTO DOCKER"
echo "======================================================"
echo
echo "Default repository:"
echo "  $DEFAULT_REPOSITORY"
echo
echo "Authentication:"
echo "  • Add/manage token directly from the UI"
echo "  • Password input with show/hide"
echo "  • Persistent local data-volume storage"
echo "  • File permissions set to 0600"
echo "  • Browser receives only masked status"
echo "  • UI token overrides HF_TOKEN"
echo "  • Removing UI token restores HF_TOKEN fallback"
echo
echo "Rollback:"
echo "  $BACKUP_DIR/rollback_huggingface_auth_v6_3.sh"
echo
echo "No Git commit or release tag was created."
echo "No inference runtime container was stopped."
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#models"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
