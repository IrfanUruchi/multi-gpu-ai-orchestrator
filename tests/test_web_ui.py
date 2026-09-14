from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.web_ui.router import router


def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_ui_redirects_to_trailing_slash() -> None:
    response = client().get(
        "/ui",
        follow_redirects=False,
    )

    assert response.status_code == 307
    assert response.headers["location"] == "/ui/"


def test_chat_first_v6_shell_is_served() -> None:
    response = client().get("/ui/")

    assert response.status_code == 200
    assert "Multi-GPU Orchestrator" in response.text

    required_ids = [
        "page-chat",
        "page-models",
        "page-instances",
        "page-launch",
        "page-dashboard",
        "chat-model-trigger",
        "model-command-overlay",
        "chat-history-panel",
        "chat-history-scrim",
        "advanced-launch-options",
    ]

    for element_id in required_ids:
        assert f'id="{element_id}"' in response.text


def test_ui_uses_one_css_and_one_javascript_application() -> None:
    response = client().get("/ui/")

    assert response.status_code == 200

    assert response.text.count(
        'rel="stylesheet"'
    ) == 1

    assert response.text.count(
        "<script "
    ) == 1

    assert response.text.count(
        "./assets/app.css"
    ) == 1

    assert response.text.count(
        "./assets/app.js"
    ) == 1


def test_chat_first_v6_assets_are_served() -> None:
    test_client = client()

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert css.status_code == 200
    assert javascript.status_code == 200

    assert "CHAT_FIRST_V6" in css.text

    assert (
        "CHAT_FIRST_V6_CONTROLLER"
        in javascript.text
    )

    assert ".model-command" in css.text
    assert ".chat-history-panel" in css.text
    assert ".chat-composer" in css.text

    assert (
        "v6LaunchSelectedModel"
        in javascript.text
    )

    assert (
        "v6SelectRunningModel"
        in javascript.text
    )

    assert (
        "v6RegistryModelForIdentity"
        in javascript.text
    )


def test_chat_model_picker_uses_progressive_disclosure() -> None:
    test_client = client()

    index = test_client.get("/ui/")
    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert (
        'id="chat-model-auto-launch"'
        in index.text
    )

    assert (
        'id="chat-model-configure"'
        in index.text
    )

    assert (
        'id="advanced-launch-options"'
        in index.text
    )

    assert (
        'data-v6-running-model'
        in javascript.text
    )

    assert (
        'data-v6-registry-model'
        in javascript.text
    )

    assert (
        'goal: "balanced"'
        in javascript.text
    )

    assert (
        'gpu_mode: "auto"'
        in javascript.text
    )

    assert (
        'conflict_policy: "coexist"'
        in javascript.text
    )


def test_stop_button_is_hidden_initially() -> None:
    response = client().get("/ui/")

    assert response.status_code == 200

    stop_markup = response.text.split(
        'id="chat-stop-button"',
        1,
    )[1].split(
        ">",
        1,
    )[0]

    assert "hidden" in stop_markup


def test_chat_state_truthfulness_is_encoded() -> None:
    javascript = client().get(
        "/ui/assets/app.js"
    )

    assert javascript.status_code == 200

    assert (
        "v6CurrentLiveModel"
        in javascript.text
    )

    assert (
        "v6CurrentConversationIdentity"
        in javascript.text
    )

    assert (
        "This conversation used"
        in javascript.text
    )

    assert (
        "Model is stopped"
        in javascript.text
    )

    assert (
        "send.disabled = ("
        in javascript.text
    )

    assert (
        "!live"
        in javascript.text
    )


def test_chat_history_is_a_drawer_not_a_permanent_rail() -> None:
    test_client = client()

    index = test_client.get("/ui/")
    css = test_client.get(
        "/ui/assets/app.css"
    )

    assert (
        "history-collapsed"
        in index.text
    )

    assert (
        "position: absolute;"
        in css.text
    )

    assert (
        ".chat-shell.history-collapsed"
        in css.text
    )

    assert "conversation-rail" not in index.text
    assert "model-picker-overlay" not in index.text


def test_ui_does_not_use_mutation_observer() -> None:
    response = client().get(
        "/ui/assets/app.js"
    )

    assert response.status_code == 200
    assert "MutationObserver" not in response.text


def test_working_backend_contracts_remain_referenced() -> None:
    javascript = client().get(
        "/ui/assets/app.js"
    )

    assert javascript.status_code == 200

    required_routes = [
        "/api/v1/models",
        "/api/v1/runtime-instances",
        "/api/v1/launch/inventory",
        "/api/v1/launch/plan",
        "/api/v1/launch",
        "/api/v1/chat/models",
        "/api/v1/chat/completions",
    ]

    for route in required_routes:
        assert route in javascript.text


def test_obsolete_ui_assets_are_not_referenced() -> None:
    response = client().get("/ui/")

    obsolete = [
        "product-v2.css",
        "product-v2.js",
        "status-v2.css",
        "status-v2.js",
        "ui-redesign-v3.css",
        "ui-redesign-v3.js",
        "chat.js",
    ]

    for asset in obsolete:
        assert asset not in response.text


def test_missing_asset_returns_404() -> None:
    response = client().get(
        "/ui/assets/not-found.js"
    )

    assert response.status_code == 404


def test_ui_config_is_served(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "MGAI_UI_TITLE",
        "Test Orchestrator",
    )

    response = client().get(
        "/api/v1/ui/config"
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["title"] == (
        "Test Orchestrator"
    )

    assert payload["docs_url"] == "/docs"


def test_premium_huggingface_v6_2_ui(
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
        'id="huggingface-button"'
        in index.text
    )

    assert (
        'id="huggingface-overlay"'
        in index.text
    )

    assert (
        'id="chat-huggingface-button"'
        in index.text
    )

    assert (
        "PREMIUM_HF_V6_2"
        in css.text
    )

    assert (
        ".premium-user-bubble"
        in css.text
    )

    assert (
        ".premium-assistant-content"
        in css.text
    )

    assert (
        "PREMIUM_HF_V6_2_CONTROLLER"
        in javascript.text
    )

    assert (
        "/api/v1/huggingface/repository"
        in javascript.text
    )

    assert (
        "/api/v1/huggingface/downloads"
        in javascript.text
    )

    assert (
        "chatModelMatchesRegistryV62"
        in javascript.text
    )

    assert (
        "renderChatMessagesV62"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )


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



def test_runtime_packs_v7_1_ui(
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

    assert 'data-page="runtime-packs"' in index.text
    assert 'id="page-runtime-packs"' in index.text
    assert 'id="runtime-packs-content"' in index.text
    assert 'id="runtime-packs-primary-action"' in index.text

    assert "RUNTIME_PACKS_V7_1_UI" in css.text
    assert ".runtime-pack-card" in css.text
    assert ".runtime-pack-progress" in css.text

    assert "RUNTIME_PACKS_V7_1_UI_CONTROLLER" in javascript.text
    assert '"/api/v1/runtime-packs"' in javascript.text
    assert '"/api/v1/runtime-packs/tasks"' in javascript.text
    assert "v71RuntimePackAction" in javascript.text
    assert "auto_install" not in index.text.lower()
    assert "MutationObserver" not in javascript.text


def test_runtime_aware_launch_v7_2_ui() -> None:
    test_client = client()

    css = test_client.get("/ui/assets/app.css")
    javascript = test_client.get("/ui/assets/app.js")

    assert css.status_code == 200
    assert javascript.status_code == 200

    assert "RUNTIME_AWARE_LAUNCH_V7_2" in css.text
    assert ".runtime-recommendation-card" in css.text

    assert (
        "RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER"
        in javascript.text
    )
    assert (
        "/api/v1/runtime-selection/recommend"
        in javascript.text
    )
    assert "data-v72-install-pack" in javascript.text
    assert "MutationObserver" not in javascript.text


def test_guided_setup_v7_3_ui() -> None:
    test_client = client()

    index = test_client.get("/ui/")
    css = test_client.get("/ui/assets/app.css")
    javascript = test_client.get("/ui/assets/app.js")

    assert index.status_code == 200
    assert css.status_code == 200
    assert javascript.status_code == 200

    assert 'id="guided-setup-panel"' in index.text

    assert "GUIDED_SETUP_V7_3" in css.text
    assert ".guided-setup-panel" in css.text
    assert ".guided-setup-steps" in css.text

    assert "GUIDED_SETUP_V7_3_CONTROLLER" in javascript.text
    assert '"/api/v1/runtime-packs"' in javascript.text
    assert "v73RenderGuidedSetup" in javascript.text
    assert "v73InstallRecommended" in javascript.text
    assert "v71RuntimePackAction" in javascript.text
    assert "v62OpenHub" in javascript.text
    assert "scanModels" in javascript.text

    assert "MutationObserver" not in javascript.text


def test_model_discovery_v7_4_ui() -> None:
    test_client = client()

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert css.status_code == 200
    assert javascript.status_code == 200

    assert (
        "MODEL_DISCOVERY_V7_4"
        in css.text
    )

    assert (
        ".model-source-dialog"
        in css.text
    )

    assert (
        "MODEL_DISCOVERY_V7_4_CONTROLLER"
        in javascript.text
    )

    assert (
        "/api/v1/model-discovery/sources"
        in javascript.text
    )

    assert (
        "/api/v1/model-discovery/scan"
        in javascript.text
    )

    assert (
        "model-sources-button"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )


def test_chat_experience_v7_4_1() -> None:
    test_client = client()

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert css.status_code == 200
    assert javascript.status_code == 200

    assert (
        "CHAT_EXPERIENCE_V7_4_1"
        in css.text
    )

    assert (
        ".chat-lifecycle-status"
        in css.text
    )

    assert (
        ".chat-latest-button"
        in css.text
    )

    assert (
        "CHAT_EXPERIENCE_V7_4_1_CONTROLLER"
        in javascript.text
    )

    assert (
        "v741HandleMessageScroll"
        in javascript.text
    )

    assert (
        "followLatest"
        in javascript.text
    )

    assert (
        "v741ScrollToLatest"
        in javascript.text
    )

    assert (
        "Loading model"
        in javascript.text
    )

    assert (
        "Preparing inference"
        in javascript.text
    )

    assert (
        "Generating response"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )


def test_clean_chat_picker_v7_4_2() -> None:
    test_client = client()

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert css.status_code == 200
    assert javascript.status_code == 200

    assert (
        "CLEAN_CHAT_PICKER_V7_4_2"
        in css.text
    )

    assert (
        "CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER"
        in javascript.text
    )

    assert (
        "v742LogicalModelKey"
        in javascript.text
    )

    assert (
        "v742PreferredModel"
        in javascript.text
    )

    assert (
        "v742IsPrimaryRunnableModel"
        in javascript.text
    )

    assert (
        "Ready to launch"
        in javascript.text
    )

    assert (
        "chat-model-auto-launch"
        in javascript.text
    )

    assert (
        "/api/v1/model-discovery/sources"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )




def test_unified_ui_state_v7_4_7() -> None:
    test_client = client()

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert css.status_code == 200
    assert javascript.status_code == 200

    assert (
        "UNIFIED_UI_STATE_V7_4_7"
        in css.text
    )

    assert (
        "UNIFIED_UI_STATE_V7_4_7_CONTROLLER"
        in javascript.text
    )

    assert (
        "/api/v1/runtime-instances"
        in javascript.text
    )

    assert (
        "/api/v1/chat/models"
        in javascript.text
    )

    assert (
        "v747InstancePhase"
        in javascript.text
    )

    assert (
        "v747ModelPhase"
        in javascript.text
    )

    assert (
        "v747ApplyInstances"
        in javascript.text
    )

    assert (
        "v747ApplyPicker"
        in javascript.text
    )

    assert (
        "v747ApplyChat"
        in javascript.text
    )

    assert (
        "v747ApplyLaunch"
        in javascript.text
    )

    assert (
        "Launch accepted"
        in javascript.text
    )


def test_v747_renderer_authority() -> None:
    test_client = client()

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert javascript.status_code == 200

    source = javascript.text

    assert (
        "V747_RENDERER_AUTHORITY START"
        in source
    )

    assert (
        "renderChatModelSummaryV747Authority"
        in source
    )

    assert (
        "v747ApplyChatAuthoritative"
        in source
    )

    assert (
        "v747AuthorityReadyEntry"
        in source
    )

    assert (
        "v747AuthoritySyncCoreChatState"
        in source
    )

    assert (
        "Starting runtime"
        in source
    )

    assert (
        "Ready to launch"
        in source
    )

    assert (
        "MutationObserver"
        not in source
    )
