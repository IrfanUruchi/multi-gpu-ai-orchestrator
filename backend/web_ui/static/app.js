"use strict";

const state = {
    page: "chat",

    connection: "connecting",

    loading: false,

    loaded: {
        models: false,
        instances: false,
        inventory: false,
        chatModels: false,
    },

    models: [],
    instances: [],
    inventory: [],
    chatModels: [],

    modelSearch: "",
    modelFilter: "all",

    launch: {
        modelId: "",
        goal: "balanced",
        gpuMode: "auto",
        selectedGpuIds: [],
        shares: {},
        plan: null,
    },

    runtimeFilter: "active",

    chat: {
        modelId: "",
        messages: [],
        sessions: [],
        activeSessionId: "",
        historyOpen: false,
        generating: false,
        switchingModel: false,
        pendingRegistryId: "",
        controller: null,
        startedAt: null,
        firstTokenAt: null,
        usage: null,
        timings: null,
    },
};

const pageInformation = {
    dashboard: {
        context: "System",
        title: "Overview",
    },

    models: {
        context: "Library",
        title: "Models",
    },

    launch: {
        context: "Planner",
        title: "Advanced launch",
    },

    chat: {
        context: "Inference",
        title: "Chat",
    },

    instances: {
        context: "Runtime",
        title: "Instances",
    },
};

function byId(id) {
    return document.getElementById(id);
}

function all(selector, root = document) {
    return [
        ...root.querySelectorAll(selector),
    ];
}

function escapeHtml(value) {
    return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function normalizeList(payload, keys) {
    if (Array.isArray(payload)) {
        return payload.filter(
            (item) =>
                item
                && typeof item === "object",
        );
    }

    if (!payload || typeof payload !== "object") {
        return [];
    }

    for (const key of keys) {
        if (Array.isArray(payload[key])) {
            return payload[key].filter(
                (item) =>
                    item
                    && typeof item === "object",
            );
        }
    }

    return [];
}

async function fetchJson(
    path,
    options = {},
    timeoutMs = 10000,
) {
    const controller = new AbortController();

    const timeout = window.setTimeout(
        () => controller.abort(),
        timeoutMs,
    );

    try {
        const response = await fetch(
            path,
            {
                cache: "no-store",
                ...options,
                signal: controller.signal,
                headers: {
                    Accept: "application/json",
                    ...(options.body
                        ? {
                            "Content-Type":
                                "application/json",
                        }
                        : {}),
                    ...(options.headers || {}),
                },
            },
        );

        const text = await response.text();

        let payload = {};

        if (text) {
            try {
                payload = JSON.parse(text);
            } catch {
                payload = {
                    detail: text,
                };
            }
        }

        if (!response.ok) {
            throw new Error(
                payload.detail
                || payload.error?.message
                || text
                || `HTTP ${response.status}`,
            );
        }

        return payload;
    } finally {
        window.clearTimeout(timeout);
    }
}

function formatBytes(bytes) {
    const value = Number(bytes || 0);

    if (!Number.isFinite(value) || value <= 0) {
        return "Unknown";
    }

    if (value >= 1024 ** 3) {
        return `${
            (value / 1024 ** 3).toFixed(2)
        } GiB`;
    }

    if (value >= 1024 ** 2) {
        return `${
            Math.round(value / 1024 ** 2)
        } MiB`;
    }

    return `${value} B`;
}

function formatMemoryMb(value) {
    const amount = Number(value || 0);

    if (!Number.isFinite(amount)) {
        return "Unknown";
    }

    if (amount >= 1024) {
        return `${(amount / 1024).toFixed(1)} GiB`;
    }

    return `${Math.round(amount)} MiB`;
}

function formatContext(value) {
    const amount = Number(value || 0);

    if (!amount) {
        return "Unknown";
    }

    if (amount >= 1000) {
        return `${(amount / 1000).toFixed(
            amount % 1000 === 0 ? 0 : 1,
        )}K`;
    }

    return String(amount);
}

function basename(path) {
    return String(path || "")
        .replaceAll("\\", "/")
        .split("/")
        .filter(Boolean)
        .at(-1)
        || "";
}

function instanceId(instance) {
    return (
        instance?.instance_id
        || instance?.id
        || instance?.runtime_instance_id
        || ""
    );
}

function instanceStatus(instance) {
    return String(
        instance?.status
        || instance?.state
        || "unknown",
    ).toLowerCase();
}

function instanceHealth(instance) {
    return String(
        instance?.health
        || "unknown",
    ).toLowerCase();
}

function statusBadge(value) {
    const normalized = String(
        value || "unknown",
    ).toLowerCase();

    let variant = "";

    if (
        [
            "healthy",
            "running",
            "available",
            "ready",
        ].includes(normalized)
    ) {
        variant = "success";
    } else if (
        [
            "starting",
            "loading",
            "created",
            "unknown",
            "stopped",
        ].includes(normalized)
    ) {
        variant = "warning";
    } else if (
        [
            "error",
            "unhealthy",
            "missing",
            "crashed",
        ].includes(normalized)
    ) {
        variant = "danger";
    }

    return `
        <span class="badge ${variant}">
            ${escapeHtml(normalized)}
        </span>
    `;
}

function showToast(
    title,
    message,
    type = "",
) {
    const container = byId(
        "toast-container",
    );

    const toast = document.createElement(
        "div",
    );

    toast.className = `toast ${type}`;

    toast.innerHTML = `
        <strong>
            ${escapeHtml(title)}
        </strong>

        <span>
            ${escapeHtml(message)}
        </span>
    `;

    container.appendChild(toast);

    window.setTimeout(
        () => toast.remove(),
        4800,
    );
}

function setConnection(status) {
    state.connection = status;

    const chip = byId(
        "connection-chip",
    );

    const sidebarDot = byId(
        "sidebar-status-dot",
    );

    const sidebarText = byId(
        "sidebar-status-text",
    );

    chip.className = (
        `connection-chip ${status}`
    );

    sidebarDot.className = (
        `status-dot ${
            status === "online"
                ? "online"
                : status === "offline"
                    ? "offline"
                    : "connecting"
        }`
    );

    const labels = {
        connecting: "Connecting",
        online: "Online",
        partial: "Partial",
        offline: "Offline",
    };

    chip.querySelector("strong").textContent = (
        labels[status]
        || "Unknown"
    );

    sidebarText.textContent = (
        labels[status]
        || "Unknown"
    );
}

function navigate(page) {
    if (!pageInformation[page]) {
        page = "dashboard";
    }

    state.page = page;

    all(".nav-button").forEach(
        (button) => {
            button.classList.toggle(
                "active",
                button.dataset.page === page,
            );
        },
    );

    all("[data-page-panel]").forEach(
        (panel) => {
            panel.classList.toggle(
                "active",
                panel.dataset.pagePanel === page,
            );
        },
    );

    byId("page-context").textContent = (
        pageInformation[page].context
    );

    byId("page-title").textContent = (
        pageInformation[page].title
    );

    if (
        window.location.hash
        !== `#${page}`
    ) {
        history.replaceState(
            null,
            "",
            `#${page}`,
        );
    }
}

async function loadData({
    silent = false,
} = {}) {
    if (state.loading) {
        return;
    }

    state.loading = true;

    if (!silent) {
        setConnection("connecting");
    }

    byId("refresh-button")
        .classList.add("spinning");

    const requests = {
        models: fetchJson(
            "/api/v1/models",
        ),

        instances: fetchJson(
            "/api/v1/runtime-instances",
        ),

        inventory: fetchJson(
            "/api/v1/launch/inventory",
        ),

        chatModels: fetchJson(
            "/api/v1/chat/models",
        ),
    };

    const entries = Object.entries(
        requests,
    );

    const results = await Promise.allSettled(
        entries.map(
            ([, request]) => request,
        ),
    );

    let successful = 0;

    results.forEach(
        (result, index) => {
            const [key] = entries[index];

            if (result.status !== "fulfilled") {
                console.error(
                    `${key} failed:`,
                    result.reason,
                );

                return;
            }

            successful += 1;
            state.loaded[key] = true;

            const payload = result.value;

            if (key === "models") {
                state.models = normalizeList(
                    payload,
                    [
                        "models",
                        "items",
                        "data",
                    ],
                );
            }

            if (key === "instances") {
                state.instances = normalizeList(
                    payload,
                    [
                        "instances",
                        "runtime_instances",
                        "items",
                        "data",
                    ],
                );
            }

            if (key === "inventory") {
                state.inventory = (
                    payload?.inventory?.devices
                    || payload?.devices
                    || []
                );
            }

            if (key === "chatModels") {
                state.chatModels = normalizeList(
                    payload,
                    [
                        "data",
                        "models",
                        "items",
                    ],
                );
            }
        },
    );

    if (successful === entries.length) {
        setConnection("online");
    } else if (successful > 0) {
        setConnection("partial");

        if (!silent) {
            showToast(
                "Partial data",
                "Some control-plane endpoints did not respond.",
                "error",
            );
        }
    } else {
        setConnection("offline");

        if (!silent) {
            showToast(
                "Control plane unavailable",
                "Live state could not be loaded.",
                "error",
            );
        }
    }

    renderEverything();

    byId("refresh-button")
        .classList.remove("spinning");

    state.loading = false;
}

function renderEverything() {
    renderDashboard();
    renderModels();
    renderLaunchControls();
    renderInstances();
    renderChatModels();
    renderChatMessages();
    renderChatHistory();
}

function loadingMarkup(message) {
    return `
        <div class="loading-state">
            ${escapeHtml(message)}
        </div>
    `;
}

function runningInstances() {
    return state.instances.filter(
        (instance) =>
            [
                "running",
                "starting",
            ].includes(
                instanceStatus(instance),
            ),
    );
}

function healthyInstances() {
    return state.instances.filter(
        (instance) =>
            instanceStatus(instance)
            === "running"
            && instanceHealth(instance)
            === "healthy",
    );
}

function renderDashboard() {
    const summary = byId(
        "dashboard-summary",
    );

    if (
        !state.loaded.models
        && !state.loaded.instances
        && !state.loaded.inventory
        && !state.loaded.chatModels
    ) {
        summary.innerHTML = Array.from(
            {length: 4},
            () => `
                <div class="summary-item">
                    <span>
                        Loading
                    </span>

                    <strong>
                        —
                    </strong>

                    <small>
                        Waiting for verified state
                    </small>
                </div>
            `,
        ).join("");
    } else {
        const availableModels = state.models.filter(
            (model) =>
                model.status === "available",
        );

        const running = runningInstances();
        const healthy = healthyInstances();

        const assignedGpuIds = new Set(
            running.flatMap(
                (instance) =>
                    Array.isArray(
                        instance.gpu_devices,
                    )
                        ? instance.gpu_devices
                        : [],
            ),
        );

        const values = [
            {
                label: "Models",
                value: state.loaded.models
                    ? availableModels.length
                    : "—",
                note: state.loaded.models
                    ? `${state.models.length} registry records`
                    : "Registry unavailable",
            },
            {
                label: "Active runtimes",
                value: state.loaded.instances
                    ? running.length
                    : "—",
                note: state.loaded.instances
                    ? `${state.instances.length} managed records`
                    : "Runtime state unavailable",
            },
            {
                label: "Healthy services",
                value: state.loaded.instances
                    ? healthy.length
                    : "—",
                note: state.loaded.chatModels
                    ? `${state.chatModels.length} gateway models`
                    : "Gateway state unavailable",
            },
            {
                label: "Assigned GPUs",
                value: state.loaded.inventory
                    ? assignedGpuIds.size
                    : "—",
                note: state.loaded.inventory
                    ? `${state.inventory.length} detected devices`
                    : "Hardware state unavailable",
            },
        ];

        summary.innerHTML = values.map(
            (item) => `
                <article class="summary-item">
                    <span>
                        ${escapeHtml(item.label)}
                    </span>

                    <strong>
                        ${escapeHtml(item.value)}
                    </strong>

                    <small>
                        ${escapeHtml(item.note)}
                    </small>
                </article>
            `,
        ).join("");
    }

    renderDashboardGpus();
    renderDashboardServing();
    renderDashboardInstances();
}

function renderDashboardGpus() {
    const target = byId(
        "dashboard-gpus",
    );

    if (!state.loaded.inventory) {
        target.innerHTML = loadingMarkup(
            state.connection === "offline"
                ? "Hardware inventory unavailable"
                : "Loading hardware inventory",
        );

        return;
    }

    if (!state.inventory.length) {
        target.innerHTML = loadingMarkup(
            "No GPU devices were reported",
        );

        return;
    }

    const active = runningInstances();

    target.innerHTML = state.inventory.map(
        (gpu) => {
            const assignments = active.filter(
                (instance) =>
                    Array.isArray(
                        instance.gpu_devices,
                    )
                    && instance.gpu_devices.includes(
                        gpu.device_id,
                    ),
            );

            const total = Number(
                gpu.total_vram_mb || 0,
            );

            const reserve = Math.max(
                512,
                Math.min(
                    1024,
                    Math.round(total * 0.08),
                ),
            );

            const allocatable = Math.max(
                0,
                total - reserve,
            );

            const fill = assignments.length
                ? 100
                : 0;

            return `
                <article class="gpu-item">
                    <div class="gpu-item-header">
                        <div>
                            <h3>
                                ${escapeHtml(gpu.name)}
                            </h3>

                            <p>
                                ${escapeHtml(gpu.device_id)}
                            </p>
                        </div>

                        <strong>
                            ${formatMemoryMb(total)}
                        </strong>
                    </div>

                    <div class="memory-bar">
                        <span
                            style="width:${fill}%"
                        ></span>
                    </div>

                    <div class="meta-row">
                        <span>
                            ${formatMemoryMb(allocatable)}
                            allocatable
                        </span>

                        <span>
                            ${assignments.length}
                            active assignment${
                                assignments.length === 1
                                    ? ""
                                    : "s"
                            }
                        </span>
                    </div>
                </article>
            `;
        },
    ).join("");
}

function renderDashboardServing() {
    const target = byId(
        "dashboard-serving",
    );

    if (!state.loaded.chatModels) {
        target.innerHTML = loadingMarkup(
            state.connection === "offline"
                ? "Gateway state unavailable"
                : "Loading active models",
        );

        return;
    }

    if (!state.chatModels.length) {
        target.innerHTML = `
            <div class="loading-state">
                No model is currently serving requests
            </div>
        `;

        return;
    }

    target.innerHTML = state.chatModels.map(
        (model) => {
            const mgai = model.mgai || {};

            return `
                <article class="serving-item">
                    <div class="serving-item-header">
                        <div>
                            <h3>
                                ${escapeHtml(model.id)}
                            </h3>

                            <p>
                                Port
                                ${escapeHtml(
                                    mgai.host_port || "—",
                                )}
                            </p>
                        </div>

                        ${statusBadge(
                            mgai.health || "healthy",
                        )}
                    </div>

                    <div class="model-badges">
                        <span class="badge accent">
                            ${escapeHtml(
                                model.architecture
                                || "unknown",
                            )}
                        </span>

                        <span class="badge">
                            ${escapeHtml(
                                model.quantization
                                || "unknown",
                            )}
                        </span>

                        <span class="badge">
                            ${
                                Array.isArray(
                                    mgai.gpu_devices,
                                )
                                    ? mgai.gpu_devices.length
                                    : 0
                            }
                            GPU
                        </span>
                    </div>
                </article>
            `;
        },
    ).join("");
}

function renderDashboardInstances() {
    const target = byId(
        "dashboard-instances",
    );

    if (!state.loaded.instances) {
        target.innerHTML = loadingMarkup(
            state.connection === "offline"
                ? "Runtime state unavailable"
                : "Loading runtime state",
        );

        return;
    }

    if (!state.instances.length) {
        target.innerHTML = loadingMarkup(
            "No managed runtime instances",
        );

        return;
    }

    target.innerHTML = state.instances
        .slice(0, 6)
        .map(
            (instance) => `
                <div class="data-row">
                    <div>
                        <strong>
                            ${escapeHtml(
                                instance.model_name
                                || basename(
                                    instance.model_path,
                                )
                                || instanceId(instance),
                            )}
                        </strong>

                        <small>
                            ${escapeHtml(
                                instanceId(instance),
                            )}
                        </small>
                    </div>

                    <div>
                        ${statusBadge(
                            instanceStatus(instance),
                        )}
                    </div>

                    <div>
                        <strong>
                            ${escapeHtml(
                                instance.planner_id
                                || instance.metadata
                                    ?.execution_mode
                                || "managed",
                            )}
                        </strong>

                        <small>
                            ${
                                Array.isArray(
                                    instance.gpu_devices,
                                )
                                    ? instance.gpu_devices.length
                                    : 0
                            }
                            GPU
                        </small>
                    </div>

                    <div>
                        <strong>
                            :${escapeHtml(
                                instance.host_port || "—",
                            )}
                        </strong>

                        <small>
                            host port
                        </small>
                    </div>
                </div>
            `,
        )
        .join("");
}

function filteredModels() {
    const query = (
        state.modelSearch
        .trim()
        .toLowerCase()
    );

    return state.models.filter(
        (model) => {
            if (
                state.modelFilter !== "all"
                && model.status
                !== state.modelFilter
            ) {
                return false;
            }

            if (!query) {
                return true;
            }

            const searchable = [
                model.name,
                model.file_name,
                model.architecture,
                model.quantization,
                model.size_label,
                ...(model.tags || []),
            ]
                .filter(Boolean)
                .join(" ")
                .toLowerCase();

            return searchable.includes(query);
        },
    );
}

function renderModels() {
    const target = byId(
        "model-list",
    );

    if (!state.loaded.models) {
        target.innerHTML = loadingMarkup(
            state.connection === "offline"
                ? "Model registry unavailable"
                : "Loading model library",
        );

        return;
    }

    const models = filteredModels();

    if (!models.length) {
        target.innerHTML = loadingMarkup(
            "No matching models",
        );

        return;
    }

    target.innerHTML = models.map(
        (model) => `
            <article class="model-item">
                <div class="model-main">
                    <h3>
                        ${escapeHtml(
                            model.name
                            || model.file_name,
                        )}
                    </h3>

                    <p title="${escapeHtml(model.path)}">
                        ${escapeHtml(model.file_name)}
                    </p>

                    <div class="model-badges">
                        ${statusBadge(model.status)}

                        <span class="badge accent">
                            ${escapeHtml(
                                model.architecture
                                || "unknown",
                            )}
                        </span>

                        <span class="badge">
                            ${escapeHtml(
                                model.quantization
                                || "unknown",
                            )}
                        </span>

                        ${
                            model.chat_template_present
                                ? `
                                    <span class="badge success">
                                        chat template
                                    </span>
                                `
                                : `
                                    <span class="badge warning">
                                        compatibility mode
                                    </span>
                                `
                        }
                    </div>
                </div>

                <div class="model-specs">
                    <div class="model-spec">
                        <span>
                            Size
                        </span>

                        <strong>
                            ${formatBytes(
                                model.size_bytes,
                            )}
                        </strong>
                    </div>

                    <div class="model-spec">
                        <span>
                            Context
                        </span>

                        <strong>
                            ${formatContext(
                                model.context_length,
                            )}
                        </strong>
                    </div>

                    <div class="model-spec">
                        <span>
                            Parameters
                        </span>

                        <strong>
                            ${escapeHtml(
                                model.size_label
                                || "Unknown",
                            )}
                        </strong>
                    </div>

                    <div class="model-spec">
                        <span>
                            Blocks
                        </span>

                        <strong>
                            ${escapeHtml(
                                model.block_count
                                ?? "Unknown",
                            )}
                        </strong>
                    </div>
                </div>

                <div class="model-actions">
                    <button
                        class="button secondary"
                        data-model-details="${escapeHtml(
                            model.model_id,
                        )}"
                        type="button"
                    >
                        Details
                    </button>

                    <button
                        class="button primary"
                        data-model-launch="${escapeHtml(
                            model.model_id,
                        )}"
                        type="button"
                        ${
                            model.status === "available"
                                ? ""
                                : "disabled"
                        }
                    >
                        Launch
                    </button>
                </div>
            </article>
        `,
    ).join("");
}

function renderLaunchControls() {
    renderLaunchModelOptions();
    renderGpuOptions();
    renderPlan();
}

function renderLaunchModelOptions() {
    const select = byId(
        "launch-model",
    );

    const available = state.models.filter(
        (model) =>
            model.status === "available",
    );

    const previous = (
        state.launch.modelId
        || select.value
        || available[0]?.model_id
        || ""
    );

    select.innerHTML = available.map(
        (model) => `
            <option value="${escapeHtml(
                model.model_id,
            )}">
                ${escapeHtml(
                    model.name
                    || model.file_name,
                )}
                ·
                ${escapeHtml(
                    model.quantization
                    || "unknown",
                )}
                ·
                ${formatBytes(model.size_bytes)}
            </option>
        `,
    ).join("");

    if (
        available.some(
            (model) =>
                model.model_id === previous,
        )
    ) {
        select.value = previous;
    } else {
        select.value = (
            available[0]?.model_id
            || ""
        );
    }

    state.launch.modelId = select.value;

    byId("preview-plan-button").disabled = (
        !available.length
    );

    byId("launch-button").disabled = (
        !available.length
    );
}

function renderGpuOptions() {
    const target = byId(
        "gpu-device-options",
    );

    const mode = state.launch.gpuMode;

    if (mode === "auto") {
        target.innerHTML = `
            <div class="loading-state">
                The planner will select the safest GPU configuration.
            </div>
        `;

        return;
    }

    if (!state.loaded.inventory) {
        target.innerHTML = loadingMarkup(
            "GPU inventory unavailable",
        );

        return;
    }

    if (!state.inventory.length) {
        target.innerHTML = loadingMarkup(
            "No GPUs detected",
        );

        return;
    }

    if (
        !state.launch.selectedGpuIds.length
    ) {
        if (mode === "single") {
            state.launch.selectedGpuIds = [
                state.inventory[0].device_id,
            ];
        } else {
            state.launch.selectedGpuIds = (
                state.inventory.map(
                    (gpu) => gpu.device_id,
                )
            );
        }
    }

    if (
        mode === "single"
        && state.launch.selectedGpuIds.length !== 1
    ) {
        state.launch.selectedGpuIds = [
            state.launch.selectedGpuIds[0]
            || state.inventory[0].device_id,
        ];
    }

    target.innerHTML = state.inventory.map(
        (gpu) => {
            const selected = (
                state.launch.selectedGpuIds.includes(
                    gpu.device_id,
                )
            );

            const inputType = (
                mode === "single"
                    ? "radio"
                    : "checkbox"
            );

            const share = (
                state.launch.shares[
                    gpu.device_id
                ]
                || ""
            );

            return `
                <label class="gpu-option">
                    <input
                        type="${inputType}"
                        name="launch-gpu-device"
                        value="${escapeHtml(
                            gpu.device_id,
                        )}"
                        data-gpu-device
                        ${selected ? "checked" : ""}
                    >

                    <span class="gpu-option-copy">
                        <strong>
                            ${escapeHtml(gpu.name)}
                        </strong>

                        <span>
                            ${formatMemoryMb(
                                gpu.total_vram_mb,
                            )}
                            · score
                            ${escapeHtml(
                                gpu.performance_score
                                || 1,
                            )}
                        </span>
                    </span>

                    ${
                        mode === "multi"
                            ? `
                                <input
                                    class="gpu-share-input"
                                    type="number"
                                    min="1"
                                    max="100"
                                    step="1"
                                    placeholder="Auto"
                                    value="${escapeHtml(
                                        share,
                                    )}"
                                    data-gpu-share="${escapeHtml(
                                        gpu.device_id,
                                    )}"
                                    ${selected ? "" : "disabled"}
                                >
                            `
                            : ""
                    }
                </label>
            `;
        },
    ).join("");
}

function launchPayload() {
    const payload = {
        model_id: byId(
            "launch-model",
        ).value,

        goal: state.launch.goal,

        gpu_mode: state.launch.gpuMode,

        conflict_policy: byId(
            "launch-conflict-policy",
        ).value,
    };

    if (state.launch.gpuMode !== "auto") {
        const selected = all(
            "[data-gpu-device]:checked",
        ).map(
            (input) => input.value,
        );

        if (
            state.launch.gpuMode === "single"
            && selected.length !== 1
        ) {
            throw new Error(
                "Select exactly one GPU.",
            );
        }

        if (
            state.launch.gpuMode === "multi"
            && selected.length < 2
        ) {
            throw new Error(
                "Select at least two GPUs.",
            );
        }

        payload.gpu_device_ids = selected;

        if (state.launch.gpuMode === "multi") {
            const shares = selected.map(
                (deviceId) => {
                    const input = document.querySelector(
                        `[data-gpu-share="${deviceId}"]`,
                    );

                    return input?.value
                        ? Number(input.value)
                        : null;
                },
            );

            const supplied = shares.filter(
                (value) => value !== null,
            );

            if (
                supplied.length > 0
                && supplied.length
                !== selected.length
            ) {
                throw new Error(
                    "Enter shares for every selected GPU or leave all blank.",
                );
            }

            if (
                supplied.length
                === selected.length
            ) {
                payload.tensor_split = supplied;
            }
        }
    }

    const context = byId(
        "launch-context",
    ).value;

    const port = byId(
        "launch-port",
    ).value;

    if (context) {
        payload.context_length = Number(
            context,
        );
    }

    if (port) {
        payload.host_port = Number(port);
    }

    return payload;
}

async function previewPlan() {
    const button = byId(
        "preview-plan-button",
    );

    button.disabled = true;
    button.textContent = "Planning…";

    try {
        state.launch.plan = await fetchJson(
            "/api/v1/launch/plan",
            {
                method: "POST",
                body: JSON.stringify(
                    launchPayload(),
                ),
            },
            30000,
        );

        renderPlan();

        showToast(
            "Plan ready",
            "The execution strategy was generated.",
        );
    } catch (error) {
        showToast(
            "Planning failed",
            error.message,
            "error",
        );
    } finally {
        button.disabled = false;
        button.textContent = "Preview plan";
    }
}

function renderPlan() {
    const target = byId(
        "plan-preview",
    );

    const plan = state.launch.plan;

    if (!plan) {
        target.className = "empty-state";

        target.innerHTML = `
            <span class="empty-icon">
                ◌
            </span>

            <strong>
                No plan generated
            </strong>

            <p>
                Choose a model and preview the plan before launching.
            </p>
        `;

        return;
    }

    target.className = "plan-content";

    target.innerHTML = `
        <div class="plan-summary">
            <h3>
                ${escapeHtml(
                    String(
                        plan.execution_mode
                        || "automatic",
                    ).replaceAll("_", " "),
                )}
            </h3>

            <p>
                ${escapeHtml(
                    plan.reason
                    || "Planner-generated execution strategy.",
                )}
            </p>
        </div>

        <div class="plan-grid">
            <div class="plan-metric">
                <span>
                    Context
                </span>

                <strong>
                    ${formatContext(
                        plan.context_length,
                    )}
                </strong>
            </div>

            <div class="plan-metric">
                <span>
                    Working set
                </span>

                <strong>
                    ${formatMemoryMb(
                        plan.estimated_working_set_mb,
                    )}
                </strong>
            </div>

            <div class="plan-metric">
                <span>
                    CPU offload
                </span>

                <strong>
                    ${formatMemoryMb(
                        plan.estimated_cpu_offload_mb,
                    )}
                </strong>
            </div>

            <div class="plan-metric">
                <span>
                    Runtime
                </span>

                <strong>
                    ${escapeHtml(
                        plan.runtime_id,
                    )}
                </strong>
            </div>

            <div class="plan-metric">
                <span>
                    Host port
                </span>

                <strong>
                    ${escapeHtml(
                        plan.host_port,
                    )}
                </strong>
            </div>

            <div class="plan-metric">
                <span>
                    Planner
                </span>

                <strong>
                    ${escapeHtml(
                        plan.planner_id,
                    )}
                </strong>
            </div>
        </div>

        <div>
            ${(plan.selected_gpus || []).map(
                (gpu) => `
                    <div class="plan-gpu">
                        <div>
                            <strong>
                                ${escapeHtml(
                                    gpu.name,
                                )}
                            </strong>
                        </div>

                        <span>
                            ${Math.round(
                                Number(
                                    gpu.tensor_share
                                    || 0,
                                )
                                * 100,
                            )}%
                        </span>
                    </div>
                `,
            ).join("")}
        </div>
    `;
}

async function launchModel() {
    const button = byId(
        "launch-button",
    );

    button.disabled = true;
    button.textContent = "Launching…";

    try {
        const response = await fetchJson(
            "/api/v1/launch",
            {
                method: "POST",
                body: JSON.stringify(
                    launchPayload(),
                ),
            },
            300000,
        );

        state.launch.plan = (
            response.plan
            || state.launch.plan
        );

        showToast(
            "Launch accepted",
            "The runtime is being prepared.",
        );

        await loadData({
            silent: true,
        });

        navigate("instances");
    } catch (error) {
        showToast(
            "Launch failed",
            error.message,
            "error",
        );
    } finally {
        button.disabled = false;
        button.textContent = "Launch model";
    }
}

function runtimeCategory(instance) {
    const status = instanceStatus(
        instance,
    );

    if (
        [
            "running",
            "starting",
        ].includes(status)
    ) {
        return "active";
    }

    return "stopped";
}

function filteredInstances() {
    if (state.runtimeFilter === "all") {
        return state.instances;
    }

    return state.instances.filter(
        (instance) =>
            runtimeCategory(instance)
            === state.runtimeFilter,
    );
}

function renderInstances() {
    const target = byId(
        "instance-list",
    );

    if (!state.loaded.instances) {
        target.innerHTML = loadingMarkup(
            state.connection === "offline"
                ? "Runtime state unavailable"
                : "Loading runtime instances",
        );

        return;
    }

    const instances = filteredInstances();

    if (!instances.length) {
        target.innerHTML = loadingMarkup(
            state.runtimeFilter === "active"
                ? "No active runtime instances"
                : state.runtimeFilter === "stopped"
                    ? "No stopped runtime instances"
                    : "No managed runtime instances",
        );

        return;
    }

    target.innerHTML = instances.map(
        (instance) => {
            const id = instanceId(
                instance,
            );

            const status = instanceStatus(
                instance,
            );

            const active = (
                runtimeCategory(instance)
                === "active"
            );

            return `
                <article
                    class="
                        instance-item
                        ${active
                            ? "active-runtime"
                            : ""}
                    "
                >
                    <div class="instance-header">
                        <div>
                            <h3>
                                ${escapeHtml(
                                    instance.model_name
                                    || basename(
                                        instance.model_path,
                                    )
                                    || id,
                                )}
                            </h3>

                            <p>
                                ${escapeHtml(id)}
                                ·
                                ${escapeHtml(
                                    instance.container_name
                                    || "container unavailable",
                                )}
                            </p>
                        </div>

                        <div class="instance-badges">
                            ${statusBadge(status)}

                            ${statusBadge(
                                instanceHealth(
                                    instance,
                                ),
                            )}
                        </div>
                    </div>

                    <div class="instance-specs">
                        <div class="instance-spec">
                            <span>
                                Runtime
                            </span>

                            <strong>
                                ${escapeHtml(
                                    instance.runtime_id
                                    || "—",
                                )}
                            </strong>
                        </div>

                        <div class="instance-spec">
                            <span>
                                Planner
                            </span>

                            <strong>
                                ${escapeHtml(
                                    instance.planner_id
                                    || "—",
                                )}
                            </strong>
                        </div>

                        <div class="instance-spec">
                            <span>
                                Port
                            </span>

                            <strong>
                                ${escapeHtml(
                                    instance.host_port
                                    || "—",
                                )}
                            </strong>
                        </div>

                        <div class="instance-spec">
                            <span>
                                GPUs
                            </span>

                            <strong>
                                ${
                                    Array.isArray(
                                        instance.gpu_devices,
                                    )
                                        ? instance.gpu_devices.length
                                        : 0
                                }
                            </strong>
                        </div>

                        <div class="instance-spec">
                            <span>
                                Tensor split
                            </span>

                            <strong>
                                ${
                                    Array.isArray(
                                        instance.tensor_split,
                                    )
                                        ? instance.tensor_split.join(
                                            " / ",
                                        )
                                        : "—"
                                }
                            </strong>
                        </div>
                    </div>

                    ${
                        instance.error
                            ? `
                                <div class="instance-error">
                                    ${escapeHtml(
                                        instance.error,
                                    )}
                                </div>
                            `
                            : ""
                    }

                    <div class="instance-actions">
                        ${
                            active
                                ? `
                                    <button
                                        class="button secondary"
                                        data-runtime-action="stop"
                                        data-instance-id="${escapeHtml(
                                            id,
                                        )}"
                                        type="button"
                                    >
                                        Stop
                                    </button>
                                `
                                : `
                                    <button
                                        class="button primary"
                                        data-runtime-action="start"
                                        data-instance-id="${escapeHtml(
                                            id,
                                        )}"
                                        type="button"
                                    >
                                        Start
                                    </button>
                                `
                        }

                        <button
                            class="button secondary"
                            data-runtime-action="restart"
                            data-instance-id="${escapeHtml(
                                id,
                            )}"
                            type="button"
                        >
                            Restart
                        </button>

                        <button
                            class="button secondary"
                            data-runtime-logs="${escapeHtml(
                                id,
                            )}"
                            type="button"
                        >
                            Logs
                        </button>

                        <button
                            class="button danger"
                            data-runtime-remove="${escapeHtml(
                                id,
                            )}"
                            type="button"
                        >
                            Remove
                        </button>
                    </div>
                </article>
            `;
        },
    ).join("");
}

function registryModelForInstance(instance) {
    const registryId = (
        instance?.metadata?.registry_model_id
    );

    if (registryId) {
        const direct = state.models.find(
            (model) =>
                model.model_id === registryId,
        );

        if (direct) {
            return direct;
        }
    }

    const fileName = basename(
        instance.model_path
        || instance.model_name,
    ).toLowerCase();

    return state.models.find(
        (model) =>
            String(
                model.file_name || "",
            ).toLowerCase()
            === fileName,
    ) || null;
}

async function runtimeAction(
    id,
    action,
) {
    const instance = state.instances.find(
        (item) =>
            instanceId(item) === id,
    );

    if (!instance) {
        return;
    }

    const body = {};

    if (
        action === "start"
        || action === "restart"
    ) {
        const registryModel = (
            registryModelForInstance(
                instance,
            )
        );

        if (registryModel?.directory) {
            body.host_models_directory = (
                registryModel.directory
            );
        }
    }

    try {
        await fetchJson(
            `/api/v1/runtime-instances/${
                encodeURIComponent(id)
            }/${action}`,
            {
                method: "POST",
                body: JSON.stringify(body),
            },
            180000,
        );

        showToast(
            "Runtime operation accepted",
            `${action} was requested for ${id}.`,
        );

        await loadData({
            silent: true,
        });
    } catch (error) {
        showToast(
            `${action} failed`,
            error.message,
            "error",
        );
    }
}

async function removeRuntime(id) {
    const instance = state.instances.find(
        (item) =>
            instanceId(item) === id,
    );

    if (!instance) {
        return;
    }

    if (
        !window.confirm(
            `Remove runtime ${id}?\n\nThe GGUF model file will not be deleted.`,
        )
    ) {
        return;
    }

    try {
        if (
            runtimeCategory(instance)
            === "active"
        ) {
            try {
                await fetchJson(
                    `/api/v1/runtime-instances/${
                        encodeURIComponent(id)
                    }/stop`,
                    {
                        method: "POST",
                        body: JSON.stringify({}),
                    },
                    120000,
                );
            } catch {
                // Continue with removal.
            }
        }

        try {
            await fetchJson(
                `/api/v1/runtime-instances/${
                    encodeURIComponent(id)
                }/container`,
                {
                    method: "DELETE",
                },
                120000,
            );
        } catch {
            // A stale runtime may have no container.
        }

        await fetchJson(
            `/api/v1/runtime-instances/${
                encodeURIComponent(id)
            }`,
            {
                method: "DELETE",
            },
            120000,
        );

        showToast(
            "Runtime removed",
            `${id} was removed.`,
        );

        await loadData({
            silent: true,
        });
    } catch (error) {
        showToast(
            "Removal failed",
            error.message,
            "error",
        );
    }
}

async function cleanStaleRuntimes() {
    const stale = state.instances.filter(
        (instance) => {
            const status = instanceStatus(
                instance,
            );

            const health = instanceHealth(
                instance,
            );

            return (
                Boolean(instance.error)
                || status === "error"
                || health === "unhealthy"
            );
        },
    );

    if (!stale.length) {
        showToast(
            "No stale runtimes",
            "No failed runtime records were found.",
        );

        return;
    }

    if (
        !window.confirm(
            `Remove ${stale.length} failed runtime record${
                stale.length === 1 ? "" : "s"
            }?`,
        )
    ) {
        return;
    }

    for (const instance of stale) {
        await removeRuntime(
            instanceId(instance),
        );
    }
}

async function showLogs(id) {
    openModal(
        `Logs · ${id}`,
        "Loading logs…",
    );

    try {
        const response = await fetch(
            `/api/v1/runtime-instances/${
                encodeURIComponent(id)
            }/logs`,
            {
                cache: "no-store",
            },
        );

        const text = await response.text();

        if (!response.ok) {
            throw new Error(
                text || `HTTP ${response.status}`,
            );
        }

        let output = text;

        try {
            const payload = JSON.parse(text);

            output = (
                payload.logs
                || payload.output
                || payload.data
                || JSON.stringify(
                    payload,
                    null,
                    2,
                )
            );
        } catch {
            // Plain text logs are expected.
        }

        byId("modal-content").textContent = (
            String(output || "").trim()
            || "<no logs>"
        );
    } catch (error) {
        byId("modal-content").textContent = (
            `Could not load logs:\n${error.message}`
        );
    }
}

function normalizeModelKey(value) {
    return String(value || "")
        .replaceAll("\\", "/")
        .split("/")
        .filter(Boolean)
        .at(-1)
        ?.toLowerCase()
        ?.replace(/\.gguf$/, "")
        || "";
}

function chatModelMatchesRegistry(
    chatModel,
    registryModel,
) {
    if (
        chatModel.registry_model_id
        && chatModel.registry_model_id
        === registryModel.model_id
    ) {
        return true;
    }

    const activeKeys = new Set(
        [
            chatModel.id,
            chatModel.root,
            chatModel.mgai?.model_name,
            chatModel.mgai?.model_path,
        ]
            .map(normalizeModelKey)
            .filter(Boolean),
    );

    const registryKeys = [
        registryModel.name,
        registryModel.file_name,
        registryModel.path,
        registryModel.runtime_model_path,
    ]
        .map(normalizeModelKey)
        .filter(Boolean);

    return registryKeys.some(
        (key) => activeKeys.has(key),
    );
}

function unloadedRegistryModels() {
    return state.models.filter(
        (registryModel) =>
            registryModel.status === "available"
            && !state.chatModels.some(
                (chatModel) =>
                    chatModelMatchesRegistry(
                        chatModel,
                        registryModel,
                    ),
            ),
    );
}

async function waitForChatModel(
    registryModel,
    timeoutMs = 300000,
) {
    const deadline = Date.now() + timeoutMs;

    while (Date.now() < deadline) {
        const payload = await fetchJson(
            "/api/v1/chat/models",
            {},
            15000,
        );

        const models = normalizeList(
            payload,
            [
                "data",
                "models",
                "items",
            ],
        );

        state.chatModels = models;
        state.loaded.chatModels = true;

        const match = models.find(
            (chatModel) =>
                chatModelMatchesRegistry(
                    chatModel,
                    registryModel,
                ),
        );

        if (match) {
            return match;
        }

        await new Promise(
            (resolve) =>
                window.setTimeout(
                    resolve,
                    1800,
                ),
        );
    }

    throw new Error(
        "The model did not become ready "
        + "within five minutes.",
    );
}

async function switchOrLaunchChatModel(
    registryId,
) {
    const registryModel = state.models.find(
        (model) =>
            model.model_id === registryId,
    );

    if (!registryModel) {
        showToast(
            "Model unavailable",
            "The selected registry model could not be found.",
            "error",
        );

        renderChatModels();
        return;
    }

    state.chat.switchingModel = true;
    state.chat.pendingRegistryId = registryId;

    renderChatModels();
    renderChatModelSummary();
    updateChatButtons();

    showToast(
        "Switching model",
        `${
            registryModel.name
            || registryModel.file_name
        } is being loaded.`,
    );

    try {
        await fetchJson(
            "/api/v1/launch",
            {
                method: "POST",

                body: JSON.stringify({
                    model_id: registryId,
                    goal: "balanced",
                    gpu_mode: "auto",
                    conflict_policy: "coexist",
                }),
            },
            300000,
        );

        const activeModel = (
            await waitForChatModel(
                registryModel,
            )
        );

        state.chat.modelId = (
            activeModel.id
        );

        loadChatConversation();

        showToast(
            "Model ready",
            `${activeModel.id} is ready for Chat.`,
        );

        await loadData({
            silent: true,
        });
    } catch (error) {
        showToast(
            "Model switch failed",
            error.message,
            "error",
        );
    } finally {
        state.chat.switchingModel = false;
        state.chat.pendingRegistryId = "";

        renderChatModels();
        renderChatModelSummary();
        updateChatButtons();
    }
}

function renderChatModels() {
    const select = byId(
        "chat-model",
    );

    if (state.chat.switchingModel) {
        const pending = state.models.find(
            (model) =>
                model.model_id
                === state.chat.pendingRegistryId,
        );

        select.innerHTML = `
            <option value="">
                Loading ${
                    escapeHtml(
                        pending?.name
                        || pending?.file_name
                        || "model",
                    )
                }…
            </option>
        `;

        select.disabled = true;
        return;
    }

    if (
        !state.loaded.chatModels
        && !state.loaded.models
    ) {
        select.innerHTML = `
            <option value="">
                Loading model catalog…
            </option>
        `;

        select.disabled = true;
        renderChatModelSummary();
        updateChatButtons();

        return;
    }

    const activeModels = (
        state.chatModels
    );

    const availableModels = (
        unloadedRegistryModels()
    );

    const options = [
        `
            <option value="">
                Choose a model
            </option>
        `,
    ];

    if (activeModels.length) {
        options.push(
            `
                <optgroup label="Running">
                    ${activeModels.map(
                        (model) => `
                            <option value="${escapeHtml(
                                model.id,
                            )}">
                                ${escapeHtml(model.id)}
                                · Running
                                · ${
                                    Array.isArray(
                                        model.mgai
                                            ?.gpu_devices,
                                    )
                                        ? model.mgai
                                            .gpu_devices
                                            .length
                                        : 0
                                }
                                GPU
                            </option>
                        `,
                    ).join("")}
                </optgroup>
            `,
        );
    }

    if (availableModels.length) {
        options.push(
            `
                <optgroup label="Available to load">
                    ${availableModels.map(
                        (model) => `
                            <option
                                value="load:${escapeHtml(
                                    model.model_id,
                                )}"
                            >
                                ${
                                    escapeHtml(
                                        model.name
                                        || model.file_name,
                                    )
                                }
                                · Load and switch
                            </option>
                        `,
                    ).join("")}
                </optgroup>
            `,
        );
    }

    select.innerHTML = options.join("");
    select.disabled = false;

    if (
        activeModels.some(
            (model) =>
                model.id
                === state.chat.modelId,
        )
    ) {
        select.value = state.chat.modelId;
    } else if (activeModels.length) {
        state.chat.modelId = (
            activeModels[0].id
        );

        select.value = (
            state.chat.modelId
        );

        loadChatConversation();
    } else {
        state.chat.modelId = "";
        select.value = "";
    }

    renderChatModelSummary();
    updateChatButtons();
}

function activeChatModel() {
    return state.chatModels.find(
        (model) =>
            model.id === state.chat.modelId,
    ) || null;
}

function renderChatModelSummary() {
    const target = byId(
        "chat-model-summary",
    );

    if (state.chat.switchingModel) {
        const pending = state.models.find(
            (model) =>
                model.model_id
                === state.chat.pendingRegistryId,
        );

        target.innerHTML = `
            <div class="chat-model-loading">
                Loading ${
                    escapeHtml(
                        pending?.name
                        || pending?.file_name
                        || "selected model",
                    )
                } through the automatic planner…
            </div>
        `;

        return;
    }

    const model = activeChatModel();

    if (!model) {
        target.innerHTML = `
            <div class="chat-model-summary-content">
                <span class="badge warning">
                    No active model
                </span>

                <button
                    class="text-button"
                    data-navigate="launch"
                    type="button"
                >
                    Launch a model
                </button>
            </div>
        `;

        return;
    }

    const mgai = model.mgai || {};

    target.innerHTML = `
        <div class="chat-model-summary-content">
            ${statusBadge(
                mgai.health || "healthy",
            )}

            <span class="badge accent">
                ${escapeHtml(
                    model.architecture
                    || "unknown",
                )}
            </span>

            <span class="badge">
                ${escapeHtml(
                    model.quantization
                    || "unknown",
                )}
            </span>

            <span class="badge">
                ${formatContext(
                    model.context_length,
                )}
                context
            </span>

            <span class="badge">
                ${escapeHtml(
                    model.prompt_profile
                    || "native_chat",
                )}
            </span>
        </div>
    `;
}

const CHAT_HISTORY_STORAGE_KEY = (
    "mgai-chat-history-v1"
);

const CHAT_ACTIVE_SESSION_KEY = (
    "mgai-chat-active-session-v1"
);

function legacyChatStorageKey(
    modelId = state.chat.modelId,
) {
    return (
        `mgai-chat-v4:${
            modelId || "none"
        }`
    );
}

function chatStorageKey() {
    return legacyChatStorageKey();
}

function createSessionId() {
    return (
        `chat-${Date.now()}-${
            Math.random()
                .toString(16)
                .slice(2)
        }`
    );
}

function currentChatSession() {
    return state.chat.sessions.find(
        (session) =>
            session.id
            === state.chat.activeSessionId,
    ) || null;
}

function conversationTitle(
    messages,
) {
    const firstUserMessage = messages.find(
        (message) =>
            message.role === "user"
            && String(
                message.content || "",
            ).trim(),
    );

    if (!firstUserMessage) {
        return "New conversation";
    }

    const normalized = String(
        firstUserMessage.content,
    )
        .replace(/\s+/g, " ")
        .trim();

    if (normalized.length <= 38) {
        return normalized;
    }

    return `${normalized.slice(0, 38)}…`;
}

function sortChatSessions() {
    state.chat.sessions.sort(
        (left, right) =>
            Number(right.updatedAt || 0)
            - Number(left.updatedAt || 0),
    );
}

function persistChatHistory() {
    const session = currentChatSession();

    if (session) {
        session.messages = (
            state.chat.messages.map(
                (message) => ({
                    ...message,
                }),
            )
        );

        session.modelId = (
            state.chat.modelId
            || session.modelId
            || ""
        );

        session.title = conversationTitle(
            session.messages,
        );

        session.updatedAt = Date.now();
    }

    sortChatSessions();

    try {
        localStorage.setItem(
            CHAT_HISTORY_STORAGE_KEY,
            JSON.stringify(
                state.chat.sessions.slice(
                    0,
                    80,
                ),
            ),
        );

        localStorage.setItem(
            CHAT_ACTIVE_SESSION_KEY,
            state.chat.activeSessionId,
        );
    } catch {
        // Local storage is optional.
    }

    renderChatHistory();
}

function createChatSession({
    modelId = state.chat.modelId,
    messages = [],
    activate = true,
} = {}) {
    const now = Date.now();

    const session = {
        id: createSessionId(),
        title: conversationTitle(messages),
        modelId: modelId || "",
        messages: messages.map(
            (message) => ({
                ...message,
            }),
        ),
        createdAt: now,
        updatedAt: now,
    };

    state.chat.sessions.unshift(
        session,
    );

    if (activate) {
        state.chat.activeSessionId = (
            session.id
        );

        state.chat.messages = (
            session.messages.map(
                (message) => ({
                    ...message,
                }),
            )
        );
    }

    persistChatHistory();

    return session;
}

function loadChatHistoryStore() {
    state.chat.sessions = [];

    try {
        const raw = localStorage.getItem(
            CHAT_HISTORY_STORAGE_KEY,
        );

        if (raw) {
            const parsed = JSON.parse(raw);

            if (Array.isArray(parsed)) {
                state.chat.sessions = (
                    parsed.filter(
                        (session) =>
                            session
                            && typeof session.id
                            === "string"
                            && Array.isArray(
                                session.messages,
                            ),
                    )
                );
            }
        }

        state.chat.activeSessionId = (
            localStorage.getItem(
                CHAT_ACTIVE_SESSION_KEY,
            )
            || ""
        );
    } catch {
        state.chat.sessions = [];
        state.chat.activeSessionId = "";
    }

    sortChatSessions();

    let active = currentChatSession();

    if (!active && state.chat.sessions.length) {
        active = state.chat.sessions[0];

        state.chat.activeSessionId = (
            active.id
        );
    }

    if (!active) {
        active = createChatSession({
            activate: true,
        });
    }

    state.chat.messages = (
        active.messages.map(
            (message) => ({
                ...message,
            }),
        )
    );

    state.chat.modelId = (
        active.modelId || ""
    );

    renderChatHistory();
}

function saveChatConversation() {
    persistChatHistory();
}

function migrateLegacyConversation(
    session,
) {
    if (
        !session
        || session.messages.length
        || !state.chat.modelId
    ) {
        return;
    }

    try {
        const raw = localStorage.getItem(
            legacyChatStorageKey(
                state.chat.modelId,
            ),
        );

        if (!raw) {
            return;
        }

        const parsed = JSON.parse(raw);

        if (!Array.isArray(parsed)) {
            return;
        }

        session.messages = parsed;
        state.chat.messages = parsed.map(
            (message) => ({
                ...message,
            }),
        );

        localStorage.removeItem(
            legacyChatStorageKey(
                state.chat.modelId,
            ),
        );
    } catch {
        // Invalid legacy data is ignored.
    }
}

function loadChatConversation() {
    let session = currentChatSession();

    if (!session) {
        session = createChatSession({
            modelId: state.chat.modelId,
        });
    }

    if (state.chat.modelId) {
        session.modelId = (
            state.chat.modelId
        );
    }

    migrateLegacyConversation(
        session,
    );

    state.chat.messages = (
        session.messages.map(
            (message) => ({
                ...message,
            }),
        )
    );

    persistChatHistory();
    renderChatMessages();
}

function startNewConversation() {
    if (state.chat.generating) {
        stopChatGeneration();
    }

    createChatSession({
        modelId: state.chat.modelId,
    });

    byId("chat-input").value = "";

    byId("metric-ttft").textContent = "—";
    byId("metric-speed").textContent = "—";

    renderChatMessages();
    renderChatHistory();

    byId("chat-input").focus();
}

function selectChatSession(
    sessionId,
) {
    const session = state.chat.sessions.find(
        (item) =>
            item.id === sessionId,
    );

    if (!session) {
        return;
    }

    if (state.chat.generating) {
        stopChatGeneration();
    }

    state.chat.activeSessionId = (
        session.id
    );

    state.chat.messages = (
        session.messages.map(
            (message) => ({
                ...message,
            }),
        )
    );

    const activeModelExists = (
        state.chatModels.some(
            (model) =>
                model.id
                === session.modelId,
        )
    );

    if (
        session.modelId
        && activeModelExists
    ) {
        state.chat.modelId = (
            session.modelId
        );

        byId("chat-model").value = (
            session.modelId
        );
    }

    persistChatHistory();
    renderChatModels();
    renderChatModelSummary();
    renderChatMessages();
    updateChatButtons();

    byId("chat-input").focus();
}

function deleteChatSession(
    sessionId,
) {
    const session = state.chat.sessions.find(
        (item) =>
            item.id === sessionId,
    );

    if (!session) {
        return;
    }

    if (
        session.messages.length
        && !window.confirm(
            `Delete "${session.title}"?`,
        )
    ) {
        return;
    }

    state.chat.sessions = (
        state.chat.sessions.filter(
            (item) =>
                item.id !== sessionId,
        )
    );

    if (
        state.chat.activeSessionId
        === sessionId
    ) {
        const next = (
            state.chat.sessions[0]
            || createChatSession({
                activate: false,
            })
        );

        state.chat.activeSessionId = (
            next.id
        );

        state.chat.messages = (
            next.messages.map(
                (message) => ({
                    ...message,
                }),
            )
        );

        if (
            next.modelId
            && state.chatModels.some(
                (model) =>
                    model.id
                    === next.modelId,
            )
        ) {
            state.chat.modelId = (
                next.modelId
            );
        }
    }

    persistChatHistory();
    renderChatModels();
    renderChatModelSummary();
    renderChatMessages();
}

function formatConversationTime(
    timestamp,
) {
    const value = Number(timestamp || 0);

    if (!value) {
        return "";
    }

    const date = new Date(value);
    const now = new Date();

    const sameDay = (
        date.toDateString()
        === now.toDateString()
    );

    if (sameDay) {
        return date.toLocaleTimeString(
            [],
            {
                hour: "2-digit",
                minute: "2-digit",
            },
        );
    }

    return date.toLocaleDateString(
        [],
        {
            month: "short",
            day: "numeric",
        },
    );
}

function renderChatHistory() {
    const target = byId(
        "chat-history-list",
    );

    if (!target) {
        return;
    }

    sortChatSessions();

    if (!state.chat.sessions.length) {
        target.innerHTML = `
            <div class="chat-history-empty">
                No conversations yet.
            </div>
        `;

        return;
    }

    target.innerHTML = (
        state.chat.sessions.map(
            (session) => `
                <article
                    class="
                        chat-history-item
                        ${
                            session.id
                            === state.chat.activeSessionId
                                ? "active"
                                : ""
                        }
                    "
                    data-chat-session="${escapeHtml(
                        session.id,
                    )}"
                >
                    <div class="chat-history-item-main">
                        <div class="chat-history-item-title">
                            ${escapeHtml(
                                session.title
                                || "New conversation",
                            )}
                        </div>

                        <div class="chat-history-item-model">
                            ${escapeHtml(
                                session.modelId
                                || "No model selected",
                            )}
                        </div>

                        <div class="chat-history-item-time">
                            ${escapeHtml(
                                formatConversationTime(
                                    session.updatedAt,
                                ),
                            )}
                        </div>
                    </div>

                    <button
                        class="chat-history-delete"
                        data-delete-session="${escapeHtml(
                            session.id,
                        )}"
                        type="button"
                        title="Delete conversation"
                        aria-label="Delete conversation"
                    >
                        ×
                    </button>
                </article>
            `,
        ).join("")
    );
}

function toggleChatHistory() {
    state.chat.historyOpen = (
        !state.chat.historyOpen
    );

    const shell = document.querySelector(
        ".chat-shell",
    );

    shell?.classList.toggle(
        "history-collapsed",
        !state.chat.historyOpen,
    );

    byId(
        "chat-history-button",
    ).textContent = (
        state.chat.historyOpen
            ? "Hide history"
            : "History"
    );
}

function renderMarkdown(value) {
    const escaped = escapeHtml(
        String(value || "")
            .replaceAll(
                "<|im_start|>",
                "",
            )
            .replaceAll(
                "<|im_end|>",
                "",
            ),
    );

    const parts = escaped.split(
        /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g,
    );

    let result = "";

    for (
        let index = 0;
        index < parts.length;
        index += 3
    ) {
        const normal = (
            parts[index] || ""
        )
            .replace(
                /\*\*([^*\n]+)\*\*/g,
                "<strong>$1</strong>",
            )
            .replace(
                /`([^`\n]+)`/g,
                "<code>$1</code>",
            )
            .replaceAll("\n", "<br>");

        result += normal;

        if (
            parts[index + 2]
            !== undefined
        ) {
            result += (
                `<pre><code>${
                    parts[index + 2]
                }</code></pre>`
            );
        }
    }

    return result;
}

function renderChatMessages() {
    const target = byId(
        "chat-messages",
    );

    if (!state.chat.modelId) {
        target.innerHTML = `
            <div class="chat-empty-state">
                <strong>
                    No active model
                </strong>

                <p>
                    Launch a model first, then return here to begin a conversation.
                </p>

                <button
                    class="button primary"
                    data-navigate="launch"
                    type="button"
                >
                    Open Launch
                </button>
            </div>
        `;

        return;
    }

    if (!state.chat.messages.length) {
        target.innerHTML = `
            <div class="chat-empty-state">
                <strong>
                    Start a conversation
                </strong>

                <p>
                    Messages stream through the template-aware compatibility gateway.
                </p>
            </div>
        `;

        return;
    }

    target.innerHTML = state.chat.messages.map(
        (message) => `
            <article
                class="
                    chat-message
                    ${escapeHtml(message.role)}
                "
                data-message-id="${escapeHtml(
                    message.id,
                )}"
            >
                <div class="message-avatar">
                    ${
                        message.role === "assistant"
                            ? "AI"
                            : "YOU"
                    }
                </div>

                <div class="message-body">
                    <div class="message-header">
                        <strong>
                            ${
                                message.role
                                === "assistant"
                                    ? "Assistant"
                                    : "You"
                            }
                        </strong>

                        ${
                            message.role
                            === "assistant"
                            && message.content
                                ? `
                                    <button
                                        data-copy-message="${escapeHtml(
                                            message.id,
                                        )}"
                                        type="button"
                                    >
                                        Copy
                                    </button>
                                `
                                : ""
                        }
                    </div>

                    <div class="message-content">
                        ${
                            message.role
                            === "assistant"
                                ? renderMarkdown(
                                    message.content
                                    || "Generating…",
                                )
                                : escapeHtml(
                                    message.content,
                                )
                        }
                    </div>
                </div>
            </article>
        `,
    ).join("");

    requestAnimationFrame(
        () => {
            target.scrollTop = (
                target.scrollHeight
            );
        },
    );
}

function updateChatMessage(message) {
    const element = document.querySelector(
        `[data-message-id="${message.id}"]`,
    );

    if (!element) {
        renderChatMessages();
        return;
    }

    const content = element.querySelector(
        ".message-content",
    );

    content.innerHTML = renderMarkdown(
        message.content || "Generating…",
    );

    const messages = byId(
        "chat-messages",
    );

    messages.scrollTop = (
        messages.scrollHeight
    );
}

function updateChatButtons() {
    const send = byId(
        "chat-send-button",
    );

    const stop = byId(
        "chat-stop-button",
    );

    const input = byId(
        "chat-input",
    );

    const modelSelect = byId(
        "chat-model",
    );

    if (state.chat.switchingModel) {
        send.hidden = false;
        send.disabled = true;
        send.textContent = "Loading model…";

        send.classList.remove(
            "primary",
            "danger",
            "stop-mode",
        );

        send.classList.add(
            "secondary",
        );

        stop.hidden = true;
        input.disabled = true;
        modelSelect.disabled = true;

        return;
    }

    if (state.chat.generating) {
        /*
         * Stop is available in two places:
         * 1. the fixed Chat header
         * 2. the fixed composer action
         */
        send.hidden = false;
        send.disabled = false;
        send.textContent = "Stop generation";

        send.classList.remove(
            "primary",
            "secondary",
        );

        send.classList.add(
            "danger",
            "stop-mode",
        );

        stop.hidden = false;
        stop.disabled = false;
        stop.textContent = "Stop generation";

        input.disabled = true;
        modelSelect.disabled = true;

        return;
    }

    send.hidden = false;
    send.disabled = !state.chat.modelId;
    send.textContent = "Send";

    send.classList.remove(
        "secondary",
        "danger",
        "stop-mode",
    );

    send.classList.add(
        "primary",
    );

    stop.hidden = true;
    stop.disabled = false;
    stop.textContent = "Stop generation";

    input.disabled = false;
    modelSelect.disabled = false;
}

function chatRequestMessages(
    pendingAssistantId,
) {
    const messages = [];

    const systemPrompt = byId(
        "chat-system-prompt",
    ).value.trim();

    if (systemPrompt) {
        messages.push({
            role: "system",
            content: systemPrompt,
        });
    }

    for (
        const message
        of state.chat.messages
    ) {
        if (
            message.id
            === pendingAssistantId
            || !message.content.trim()
        ) {
            continue;
        }

        messages.push({
            role: message.role,
            content: message.content,
        });
    }

    return messages;
}

function randomId(prefix) {
    return (
        `${prefix}-${Date.now()}-${
            Math.random()
                .toString(16)
                .slice(2)
        }`
    );
}

function extractStreamDelta(payload) {
    const choice = payload?.choices?.[0];

    return (
        choice?.delta?.content
        || choice?.text
        || choice?.message?.content
        || ""
    );
}

async function consumeChatStream(
    response,
    assistant,
) {
    if (!response.body) {
        throw new Error(
            "Streaming response body unavailable.",
        );
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    let buffer = "";

    while (true) {
        const {
            value,
            done,
        } = await reader.read();

        if (done) {
            break;
        }

        buffer += decoder.decode(
            value,
            {
                stream: true,
            },
        );

        const events = buffer.split(
            "\n\n",
        );

        buffer = events.pop() || "";

        for (const event of events) {
            for (
                const rawLine
                of event.split(/\r?\n/)
            ) {
                const line = rawLine.trim();

                if (!line.startsWith("data:")) {
                    continue;
                }

                const data = line
                    .slice(5)
                    .trim();

                if (
                    !data
                    || data === "[DONE]"
                ) {
                    continue;
                }

                let payload;

                try {
                    payload = JSON.parse(data);
                } catch {
                    continue;
                }

                if (payload.usage) {
                    state.chat.usage = (
                        payload.usage
                    );
                }

                if (payload.timings) {
                    state.chat.timings = (
                        payload.timings
                    );
                }

                const delta = extractStreamDelta(
                    payload,
                );

                if (!delta) {
                    continue;
                }

                if (
                    state.chat.firstTokenAt
                    === null
                ) {
                    state.chat.firstTokenAt = (
                        performance.now()
                    );
                }

                assistant.content += delta;

                assistant.content = (
                    assistant.content
                        .replaceAll(
                            "<|im_start|>",
                            "",
                        )
                        .replaceAll(
                            "<|im_end|>",
                            "",
                        )
                );

                updateChatMessage(
                    assistant,
                );
            }
        }
    }
}

function updateChatMetrics(
    assistantText,
) {
    const now = performance.now();

    const totalMs = (
        state.chat.startedAt === null
            ? null
            : now - state.chat.startedAt
    );

    const ttftMs = (
        state.chat.startedAt === null
        || state.chat.firstTokenAt === null
            ? null
            : (
                state.chat.firstTokenAt
                - state.chat.startedAt
            )
    );

    const tokens = Number(
        state.chat.usage?.completion_tokens
        || Math.ceil(
            String(assistantText || "").length
            / 4,
        ),
    );

    let speed = Number(
        state.chat.timings?.predicted_per_second
        || state.chat.timings?.tokens_per_second
        || 0,
    );

    if (
        !speed
        && totalMs
        && tokens
    ) {
        const generationMs = Math.max(
            1,
            totalMs - (ttftMs || 0),
        );

        speed = tokens / (
            generationMs / 1000
        );
    }

    byId("metric-ttft").textContent = (
        ttftMs === null
            ? "—"
            : ttftMs < 1000
                ? `${Math.round(ttftMs)} ms`
                : `${(ttftMs / 1000).toFixed(2)} s`
    );

    byId("metric-speed").textContent = (
        speed
            ? `${speed.toFixed(1)} tok/s`
            : "—"
    );
}

async function sendChatMessage() {
    if (
        state.chat.generating
        || state.chat.switchingModel
        || !state.chat.modelId
    ) {
        return;
    }

    const input = byId(
        "chat-input",
    );

    const content = input.value.trim();

    if (!content) {
        return;
    }

    const userMessage = {
        id: randomId("user"),
        role: "user",
        content,
    };

    const assistantMessage = {
        id: randomId("assistant"),
        role: "assistant",
        content: "",
    };

    state.chat.messages.push(
        userMessage,
        assistantMessage,
    );

    saveChatConversation();

    input.value = "";

    state.chat.generating = true;
    state.chat.startedAt = performance.now();
    state.chat.firstTokenAt = null;
    state.chat.usage = null;
    state.chat.timings = null;
    state.chat.controller = (
        new AbortController()
    );

    renderChatMessages();
    updateChatButtons();

    try {
        const response = await fetch(
            "/api/v1/chat/completions",
            {
                method: "POST",

                headers: {
                    Accept: "text/event-stream",
                    "Content-Type":
                        "application/json",
                },

                body: JSON.stringify({
                    model: state.chat.modelId,

                    messages: chatRequestMessages(
                        assistantMessage.id,
                    ),

                    temperature: Number(
                        byId(
                            "chat-temperature",
                        ).value,
                    ),

                    max_tokens: Math.max(
                        1,
                        Number(
                            byId(
                                "chat-max-tokens",
                            ).value,
                        )
                        || 512,
                    ),

                    stream: true,
                }),

                signal: (
                    state.chat.controller.signal
                ),
            },
        );

        if (!response.ok) {
            const text = await response.text();

            throw new Error(
                text || `HTTP ${response.status}`,
            );
        }

        await consumeChatStream(
            response,
            assistantMessage,
        );

        assistantMessage.content = (
            assistantMessage.content.trim()
        );

        if (!assistantMessage.content) {
            throw new Error(
                "The model returned an empty response.",
            );
        }

        updateChatMetrics(
            assistantMessage.content,
        );

        saveChatConversation();
        renderChatMessages();
    } catch (error) {
        if (error?.name === "AbortError") {
            if (!assistantMessage.content) {
                assistantMessage.content = (
                    "Generation stopped."
                );
            }

            showToast(
                "Generation stopped",
                "The streaming request was cancelled.",
            );
        } else {
            assistantMessage.content = (
                assistantMessage.content
                || "The response could not be generated."
            );

            showToast(
                "Chat request failed",
                error.message,
                "error",
            );
        }

        renderChatMessages();
    } finally {
        state.chat.generating = false;
        state.chat.controller = null;

        saveChatConversation();
        renderChatHistory();
        updateChatButtons();

        input.focus();
    }
}

function stopChatGeneration() {
    if (!state.chat.controller) {
        return;
    }

    byId(
        "chat-send-button",
    ).textContent = "Stopping…";

    byId(
        "chat-send-button",
    ).disabled = true;

    byId(
        "chat-stop-button",
    ).textContent = "Stopping…";

    byId(
        "chat-stop-button",
    ).disabled = true;

    state.chat.controller.abort();
}

function openChatSettings() {
    byId(
        "drawer-overlay",
    ).hidden = false;

    byId(
        "chat-settings-drawer",
    ).classList.add("open");

    byId(
        "chat-settings-drawer",
    ).setAttribute(
        "aria-hidden",
        "false",
    );
}

function closeChatSettings() {
    byId(
        "drawer-overlay",
    ).hidden = true;

    byId(
        "chat-settings-drawer",
    ).classList.remove("open");

    byId(
        "chat-settings-drawer",
    ).setAttribute(
        "aria-hidden",
        "true",
    );
}

function clearChat() {
    if (
        state.chat.messages.length
        && !window.confirm(
            "Clear this conversation?",
        )
    ) {
        return;
    }

    if (state.chat.generating) {
        stopChatGeneration();
    }

    state.chat.messages = [];

    saveChatConversation();
    renderChatMessages();
    renderChatHistory();
    closeChatSettings();
}

function openModal(
    title,
    content,
) {
    byId("modal-title").textContent = title;

    byId("modal-content").textContent = (
        content
    );

    byId("modal-overlay").hidden = false;
}

function closeModal() {
    byId("modal-overlay").hidden = true;
}

function showModelDetails(modelId) {
    const model = state.models.find(
        (item) =>
            item.model_id === modelId,
    );

    if (!model) {
        return;
    }

    openModal(
        model.name || model.file_name,
        JSON.stringify(
            model,
            null,
            2,
        ),
    );
}

async function scanModels() {
    const button = byId(
        "scan-models-button",
    );

    button.disabled = true;
    button.textContent = "Scanning…";

    try {
        const result = await fetchJson(
            "/api/v1/models/scan",
            {
                method: "POST",
                body: JSON.stringify({}),
            },
            300000,
        );

        showToast(
            "Scan complete",
            `${
                result.discovered ?? 0
            } models discovered.`,
        );

        await loadData({
            silent: true,
        });
    } catch (error) {
        showToast(
            "Scan failed",
            error.message,
            "error",
        );
    } finally {
        button.disabled = false;
        button.textContent = "Scan folders";
    }
}

function bindEvents() {
    all(".nav-button").forEach(
        (button) => {
            button.addEventListener(
                "click",
                () => navigate(
                    button.dataset.page,
                ),
            );
        },
    );

    document.addEventListener(
        "click",
        (event) => {
            const deleteSessionButton = (
                event.target.closest(
                    "[data-delete-session]",
                )
            );

            if (deleteSessionButton) {
                event.stopPropagation();

                deleteChatSession(
                    deleteSessionButton.dataset
                        .deleteSession,
                );

                return;
            }

            const sessionButton = (
                event.target.closest(
                    "[data-chat-session]",
                )
            );

            if (sessionButton) {
                selectChatSession(
                    sessionButton.dataset
                        .chatSession,
                );

                return;
            }

            const navigateButton = (
                event.target.closest(
                    "[data-navigate]",
                )
            );

            if (navigateButton) {
                navigate(
                    navigateButton.dataset.navigate,
                );

                return;
            }

            const detailsButton = (
                event.target.closest(
                    "[data-model-details]",
                )
            );

            if (detailsButton) {
                showModelDetails(
                    detailsButton.dataset
                        .modelDetails,
                );

                return;
            }

            const launchButton = (
                event.target.closest(
                    "[data-model-launch]",
                )
            );

            if (launchButton) {
                state.launch.modelId = (
                    launchButton.dataset
                        .modelLaunch
                );

                renderLaunchModelOptions();
                navigate("launch");

                return;
            }

            const runtimeButton = (
                event.target.closest(
                    "[data-runtime-action]",
                )
            );

            if (runtimeButton) {
                runtimeAction(
                    runtimeButton.dataset
                        .instanceId,
                    runtimeButton.dataset
                        .runtimeAction,
                );

                return;
            }

            const logsButton = (
                event.target.closest(
                    "[data-runtime-logs]",
                )
            );

            if (logsButton) {
                showLogs(
                    logsButton.dataset
                        .runtimeLogs,
                );

                return;
            }

            const removeButton = (
                event.target.closest(
                    "[data-runtime-remove]",
                )
            );

            if (removeButton) {
                removeRuntime(
                    removeButton.dataset
                        .runtimeRemove,
                );

                return;
            }

            const copyButton = (
                event.target.closest(
                    "[data-copy-message]",
                )
            );

            if (copyButton) {
                const message = (
                    state.chat.messages.find(
                        (item) =>
                            item.id
                            === copyButton.dataset
                                .copyMessage,
                    )
                );

                if (message?.content) {
                    navigator.clipboard
                        .writeText(
                            message.content,
                        )
                        .then(
                            () => showToast(
                                "Copied",
                                "Response copied.",
                            ),
                        )
                        .catch(
                            () => showToast(
                                "Copy failed",
                                "Clipboard access was denied.",
                                "error",
                            ),
                        );
                }
            }
        },
    );

    byId("refresh-button")
        .addEventListener(
            "click",
            () => loadData(),
        );

    byId("model-search")
        .addEventListener(
            "input",
            (event) => {
                state.modelSearch = (
                    event.target.value
                );

                renderModels();
            },
        );

    byId("model-filter")
        .addEventListener(
            "change",
            (event) => {
                state.modelFilter = (
                    event.target.value
                );

                renderModels();
            },
        );

    byId("scan-models-button")
        .addEventListener(
            "click",
            scanModels,
        );

    byId("launch-model")
        .addEventListener(
            "change",
            (event) => {
                state.launch.modelId = (
                    event.target.value
                );

                state.launch.plan = null;
                renderPlan();
            },
        );

    all("[data-goal]").forEach(
        (button) => {
            button.addEventListener(
                "click",
                () => {
                    state.launch.goal = (
                        button.dataset.goal
                    );

                    all("[data-goal]")
                        .forEach(
                            (item) =>
                                item.classList.toggle(
                                    "active",
                                    item === button,
                                ),
                        );

                    state.launch.plan = null;
                    renderPlan();
                },
            );
        },
    );

    all("[data-gpu-mode]").forEach(
        (button) => {
            button.addEventListener(
                "click",
                () => {
                    state.launch.gpuMode = (
                        button.dataset.gpuMode
                    );

                    state.launch.selectedGpuIds = [];
                    state.launch.shares = {};
                    state.launch.plan = null;

                    all("[data-gpu-mode]")
                        .forEach(
                            (item) =>
                                item.classList.toggle(
                                    "active",
                                    item === button,
                                ),
                        );

                    renderGpuOptions();
                    renderPlan();
                },
            );
        },
    );

    byId("gpu-device-options")
        .addEventListener(
            "change",
            (event) => {
                if (
                    event.target.matches(
                        "[data-gpu-device]",
                    )
                ) {
                    state.launch.selectedGpuIds = (
                        all(
                            "[data-gpu-device]:checked",
                        ).map(
                            (input) =>
                                input.value,
                        )
                    );

                    renderGpuOptions();
                    return;
                }

                if (
                    event.target.matches(
                        "[data-gpu-share]",
                    )
                ) {
                    state.launch.shares[
                        event.target.dataset
                            .gpuShare
                    ] = event.target.value;
                }
            },
        );

    byId("preview-plan-button")
        .addEventListener(
            "click",
            previewPlan,
        );

    byId("launch-form")
        .addEventListener(
            "submit",
            (event) => {
                event.preventDefault();
                launchModel();
            },
        );

    all("[data-runtime-filter]")
        .forEach(
            (button) => {
                button.addEventListener(
                    "click",
                    () => {
                        state.runtimeFilter = (
                            button.dataset
                                .runtimeFilter
                        );

                        all(
                            "[data-runtime-filter]",
                        ).forEach(
                            (item) =>
                                item.classList.toggle(
                                    "active",
                                    item === button,
                                ),
                        );

                        renderInstances();
                    },
                );
            },
        );

    byId("clean-stale-button")
        .addEventListener(
            "click",
            cleanStaleRuntimes,
        );

    byId("chat-model")
        .addEventListener(
            "change",
            async (event) => {
                const value = (
                    event.target.value
                );

                if (
                    value.startsWith(
                        "load:",
                    )
                ) {
                    const registryId = (
                        value.slice(
                            "load:".length,
                        )
                    );

                    await switchOrLaunchChatModel(
                        registryId,
                    );

                    return;
                }

                state.chat.modelId = value;

                loadChatConversation();
                renderChatModelSummary();
                updateChatButtons();
            },
        );

    byId("chat-send-button")
        .addEventListener(
            "click",
            () => {
                if (state.chat.generating) {
                    stopChatGeneration();
                    return;
                }

                sendChatMessage();
            },
        );

    byId("chat-stop-button")
        .addEventListener(
            "click",
            stopChatGeneration,
        );

    byId("chat-input")
        .addEventListener(
            "keydown",
            (event) => {
                if (
                    event.key === "Enter"
                    && !event.shiftKey
                ) {
                    event.preventDefault();
                    sendChatMessage();
                }
            },
        );

    byId("chat-history-button")
        .addEventListener(
            "click",
            toggleChatHistory,
        );

    byId("new-chat-button")
        .addEventListener(
            "click",
            startNewConversation,
        );

    byId("chat-settings-button")
        .addEventListener(
            "click",
            openChatSettings,
        );

    byId("close-settings-button")
        .addEventListener(
            "click",
            closeChatSettings,
        );

    byId("drawer-overlay")
        .addEventListener(
            "click",
            closeChatSettings,
        );

    byId("clear-chat-button")
        .addEventListener(
            "click",
            clearChat,
        );

    byId("chat-temperature")
        .addEventListener(
            "input",
            (event) => {
                byId(
                    "temperature-value",
                ).textContent = Number(
                    event.target.value,
                ).toFixed(1);
            },
        );

    byId("modal-close-button")
        .addEventListener(
            "click",
            closeModal,
        );

    byId("modal-overlay")
        .addEventListener(
            "click",
            (event) => {
                if (
                    event.target.id
                    === "modal-overlay"
                ) {
                    closeModal();
                }
            },
        );

    document.addEventListener(
        "keydown",
        (event) => {
            if (event.key !== "Escape") {
                return;
            }

            if (state.chat.generating) {
                stopChatGeneration();
                return;
            }

            closeChatSettings();
            closeModal();
        },
    );

    window.addEventListener(
        "hashchange",
        () => {
            navigate(
                window.location.hash.slice(1)
                || "chat",
            );
        },
    );
}

async function initialize() {
    loadChatHistoryStore();
    bindEvents();

    navigate(
        window.location.hash.slice(1)
        || "chat",
    );

    renderEverything();

    await loadData();

    window.setInterval(
        () => {
            if (
                document.visibilityState
                === "visible"
                && !state.chat.generating
                && !state.chat.switchingModel
            ) {
                loadData({
                    silent: true,
                });
            }
        },
        12000,
    );
}

initialize().catch(
    (error) => {
        console.error(error);

        setConnection("offline");

        showToast(
            "Application failed to initialize",
            error.message,
            "error",
        );
    },
);


/* CLEAN_UI_V4_2_CHAT_SWITCHER */

function v42NormalizeModelIdentity(
    value,
) {
    return String(value || "")
        .replaceAll("\\", "/")
        .split("/")
        .filter(Boolean)
        .at(-1)
        ?.toLowerCase()
        ?.replace(/\.gguf$/i, "")
        || "";
}

function v42ActiveModelForRegistry(
    registryModel,
    activeModels = state.chatModels,
) {
    if (!registryModel) {
        return null;
    }

    const registryId = String(
        registryModel.model_id || "",
    );

    const registryCandidates = new Set(
        [
            registryModel.file_name,
            registryModel.name,
            registryModel.path,
            registryModel.runtime_model_path,
        ]
            .map(
                v42NormalizeModelIdentity,
            )
            .filter(Boolean),
    );

    return activeModels.find(
        (activeModel) => {
            if (
                activeModel.registry_model_id
                && activeModel.registry_model_id
                === registryId
            ) {
                return true;
            }

            const activeCandidates = [
                activeModel.id,
                activeModel.root,
                activeModel.mgai?.model_name,
                activeModel.mgai?.model_path,
            ]
                .map(
                    v42NormalizeModelIdentity,
                )
                .filter(Boolean);

            return activeCandidates.some(
                (candidate) =>
                    registryCandidates.has(
                        candidate,
                    ),
            );
        },
    ) || null;
}

async function v42WaitForChatModel(
    registryModel,
    timeoutMs = 300000,
) {
    const deadline = (
        Date.now() + timeoutMs
    );

    while (Date.now() < deadline) {
        const payload = await fetchJson(
            "/api/v1/chat/models",
            {},
            15000,
        );

        const activeModels = normalizeList(
            payload,
            [
                "data",
                "models",
                "items",
            ],
        );

        const active = (
            v42ActiveModelForRegistry(
                registryModel,
                activeModels,
            )
        );

        if (active) {
            state.chatModels = activeModels;
            state.loaded.chatModels = true;

            return active;
        }

        await new Promise(
            (resolve) => {
                window.setTimeout(
                    resolve,
                    2000,
                );
            },
        );
    }

    throw new Error(
        "The selected model did not become "
        + "healthy within five minutes.",
    );
}

async function v42LoadRegistryModelFromChat(
    modelId,
) {
    const select = byId(
        "chat-model",
    );

    const registryModel = state.models.find(
        (model) =>
            model.model_id === modelId,
    );

    if (!registryModel) {
        throw new Error(
            "The selected model is no longer "
            + "present in the registry.",
        );
    }

    const displayName = (
        registryModel.name
        || registryModel.file_name
        || modelId
    );

    const accepted = window.confirm(
        `Load ${displayName}?\n\n`
        + "The automatic balanced planner will "
        + "choose the execution strategy. A "
        + "conflicting active runtime may be "
        + "stopped to free its GPUs.",
    );

    if (!accepted) {
        renderChatModels();
        return;
    }

    select.disabled = true;

    select.innerHTML = `
        <option>
            Loading ${escapeHtml(
                displayName,
            )}…
        </option>
    `;

    showToast(
        "Loading model",
        `${displayName} is being planned and started.`,
    );

    try {
        await fetchJson(
            "/api/v1/launch",
            {
                method: "POST",

                body: JSON.stringify({
                    model_id: modelId,
                    goal: "balanced",
                    gpu_mode: "auto",
                    conflict_policy: "coexist",
                }),
            },
            300000,
        );

        const active = (
            await v42WaitForChatModel(
                registryModel,
            )
        );

        state.chat.modelId = active.id;

        loadChatConversation();
        renderChatModels();
        renderChatModelSummary();
        renderChatMessages();
        updateChatButtons();

        showToast(
            "Model ready",
            `${displayName} is now active and selected.`,
        );
    } catch (error) {
        renderChatModels();

        showToast(
            "Model load failed",
            error.message,
            "error",
        );

        throw error;
    } finally {
        select.disabled = (
            state.chat.generating
        );
    }
}

/*
 * Replace only the model-catalog rendering function.
 * Existing Chat streaming, persistence and cancellation
 * behavior remains untouched.
 */
renderChatModels = function renderChatModelsV42() {
    const select = byId(
        "chat-model",
    );

    if (
        !state.loaded.models
        || !state.loaded.chatModels
    ) {
        select.innerHTML = `
            <option value="">
                Loading model catalog…
            </option>
        `;

        select.disabled = true;

        renderChatModelSummary();
        updateChatButtons();

        return;
    }

    const runningModels = (
        state.chatModels
    );

    const availableModels = (
        state.models.filter(
            (model) =>
                model.status === "available",
        )
    );

    if (
        !runningModels.length
        && !availableModels.length
    ) {
        select.innerHTML = `
            <option value="">
                No available models
            </option>
        `;

        state.chat.modelId = "";

        renderChatModelSummary();
        updateChatButtons();

        return;
    }

    const runningOptions = (
        runningModels.map(
            (model) => {
                const gpuCount = Array.isArray(
                    model.mgai?.gpu_devices,
                )
                    ? model.mgai.gpu_devices.length
                    : 0;

                return `
                    <option
                        value="${escapeHtml(
                            model.id,
                        )}"
                    >
                        ${escapeHtml(model.id)}
                        · Running
                        · ${gpuCount} GPU${
                            gpuCount === 1
                                ? ""
                                : "s"
                        }
                    </option>
                `;
            },
        ).join("")
    );

    const unloadedModels = (
        availableModels.filter(
            (model) =>
                !v42ActiveModelForRegistry(
                    model,
                ),
        )
    );

    const availableOptions = (
        unloadedModels.map(
            (model) => `
                <option
                    value="__load__:${escapeHtml(
                        model.model_id,
                    )}"
                >
                    ${escapeHtml(
                        model.name
                        || model.file_name,
                    )}
                    · Load
                    · ${escapeHtml(
                        model.quantization
                        || "unknown",
                    )}
                </option>
            `,
        ).join("")
    );

    let options = `
        <option value="">
            Choose a model…
        </option>
    `;

    if (runningOptions) {
        options += `
            <optgroup label="Running">
                ${runningOptions}
            </optgroup>
        `;
    }

    if (availableOptions) {
        options += `
            <optgroup label="Available to load">
                ${availableOptions}
            </optgroup>
        `;
    }

    select.innerHTML = options;

    const selectedRunningModel = (
        runningModels.find(
            (model) =>
                model.id
                === state.chat.modelId,
        )
    );

    if (selectedRunningModel) {
        select.value = (
            selectedRunningModel.id
        );
    } else if (runningModels.length) {
        state.chat.modelId = (
            runningModels[0].id
        );

        select.value = (
            state.chat.modelId
        );

        loadChatConversation();
    } else {
        state.chat.modelId = "";
        select.value = "";
    }

    select.disabled = (
        state.chat.generating
    );

    renderChatModelSummary();
    updateChatButtons();
};

/*
 * Capture phase runs before the original V4 change
 * listener. Running model values continue through the
 * existing listener; registry launch values are handled
 * here and prevented from reaching it.
 */
byId("chat-model").addEventListener(
    "change",
    async (event) => {
        const value = String(
            event.target.value || "",
        );

        if (
            !value.startsWith(
                "__load__:",
            )
        ) {
            return;
        }

        event.preventDefault();
        event.stopImmediatePropagation();

        const modelId = value.slice(
            "__load__:".length,
        );

        try {
            await v42LoadRegistryModelFromChat(
                modelId,
            );
        } catch {
            // Error already displayed.
        }
    },
    true,
);


/* CHAT_FIRST_V6_CONTROLLER */

const v6UiState = {
    modelCommandOpen: false,
    modelSearch: "",
    selectedRegistryId: "",
    modelLaunchBusy: false,
};

function v6NormalizeIdentity(value) {
    return String(value || "")
        .replaceAll("\\", "/")
        .split("/")
        .filter(Boolean)
        .at(-1)
        ?.toLowerCase()
        ?.replace(/\.gguf$/i, "")
        || "";
}

function v6RegistryModelForIdentity(identity) {
    const key = v6NormalizeIdentity(identity);

    if (!key) {
        return null;
    }

    return state.models.find(
        (model) => {
            const candidates = [
                model.model_id,
                model.name,
                model.file_name,
                model.path,
                model.runtime_model_path,
            ]
                .map(v6NormalizeIdentity)
                .filter(Boolean);

            return candidates.includes(key);
        },
    ) || null;
}

function v6RegistryModelForActive(activeModel) {
    if (!activeModel) {
        return null;
    }

    return state.models.find(
        (registryModel) =>
            chatModelMatchesRegistry(
                activeModel,
                registryModel,
            ),
    ) || null;
}

function v6ModelDisplayName(model) {
    if (!model) {
        return "";
    }

    return (
        model.name
        || model.file_name
        || model.id
        || ""
    );
}

function v6ModelInitials(value) {
    const words = String(value || "AI")
        .replace(/[^a-zA-Z0-9]+/g, " ")
        .trim()
        .split(/\s+/)
        .filter(Boolean);

    if (!words.length) {
        return "AI";
    }

    if (words.length === 1) {
        return words[0]
            .slice(0, 2)
            .toUpperCase();
    }

    return (
        words[0][0]
        + words[1][0]
    ).toUpperCase();
}

function v6CurrentConversationIdentity() {
    const session = currentChatSession();

    return (
        state.chat.modelId
        || session?.modelId
        || ""
    );
}

function v6CurrentLiveModel() {
    return state.chatModels.find(
        (model) =>
            model.id
            === state.chat.modelId,
    ) || null;
}

function v6SyncSessionModel(modelId) {
    const session = currentChatSession();

    if (!session) {
        return;
    }

    session.modelId = modelId || "";
    session.updatedAt = Date.now();

    persistChatHistory();
}

function v6SetHistoryOpen(open) {
    state.chat.historyOpen = Boolean(open);

    const shell = document.querySelector(
        ".chat-shell",
    );

    shell?.classList.toggle(
        "history-collapsed",
        !state.chat.historyOpen,
    );

    const scrim = byId(
        "chat-history-scrim",
    );

    if (scrim) {
        scrim.hidden = !state.chat.historyOpen;
    }

    const button = byId(
        "chat-history-button",
    );

    if (button) {
        button.setAttribute(
            "aria-expanded",
            String(state.chat.historyOpen),
        );
    }
}

function v6OpenModelCommand() {
    if (
        state.chat.generating
        || state.chat.switchingModel
    ) {
        return;
    }

    v6UiState.modelCommandOpen = true;
    v6UiState.selectedRegistryId = "";
    v6UiState.modelSearch = "";

    const overlay = byId(
        "model-command-overlay",
    );

    overlay.hidden = false;

    byId(
        "chat-model-trigger",
    ).setAttribute(
        "aria-expanded",
        "true",
    );

    const search = byId(
        "chat-model-search",
    );

    search.value = "";

    v6RenderModelCommand();

    window.setTimeout(
        () => search.focus(),
        0,
    );
}

function v6CloseModelCommand() {
    v6UiState.modelCommandOpen = false;
    v6UiState.selectedRegistryId = "";
    v6UiState.modelLaunchBusy = false;

    byId(
        "model-command-overlay",
    ).hidden = true;

    byId(
        "chat-model-trigger",
    ).setAttribute(
        "aria-expanded",
        "false",
    );
}

function v6RunningModelMarkup(model) {
    const registry = v6RegistryModelForActive(
        model,
    );

    const name = (
        v6ModelDisplayName(registry)
        || model.id
    );

    const gpuCount = Array.isArray(
        model.mgai?.gpu_devices,
    )
        ? model.mgai.gpu_devices.length
        : 0;

    const selected = (
        model.id === state.chat.modelId
    );

    const meta = [
        model.quantization
        || registry?.quantization,
        `${gpuCount} GPU${
            gpuCount === 1 ? "" : "s"
        }`,
    ]
        .filter(Boolean)
        .join(" · ");

    return `
        <button
            class="
                model-command-item
                ${selected ? "selected" : ""}
            "
            data-v6-running-model="${escapeHtml(
                model.id,
            )}"
            type="button"
        >
            <span class="model-command-item-icon">
                ${escapeHtml(
                    v6ModelInitials(name),
                )}
            </span>

            <span class="model-command-item-copy">
                <strong>
                    ${escapeHtml(name)}
                </strong>

                <small>
                    ${escapeHtml(
                        meta || model.id,
                    )}
                </small>
            </span>

            <span class="model-command-item-status running">
                ${selected ? "Selected" : "Running"}
            </span>
        </button>
    `;
}

function v6AvailableModelMarkup(model) {
    const selected = (
        model.model_id
        === v6UiState.selectedRegistryId
    );

    const meta = [
        model.quantization || "unknown",
        formatBytes(model.size_bytes),
        formatContext(model.context_length),
    ]
        .filter(Boolean)
        .join(" · ");

    return `
        <button
            class="
                model-command-item
                ${selected ? "selected" : ""}
            "
            data-v6-registry-model="${escapeHtml(
                model.model_id,
            )}"
            type="button"
        >
            <span class="model-command-item-icon">
                ${escapeHtml(
                    v6ModelInitials(
                        v6ModelDisplayName(model),
                    ),
                )}
            </span>

            <span class="model-command-item-copy">
                <strong>
                    ${escapeHtml(
                        v6ModelDisplayName(model),
                    )}
                </strong>

                <small>
                    ${escapeHtml(meta)}
                </small>
            </span>

            <span class="model-command-item-status">
                Available
            </span>
        </button>
    `;
}

function v6RenderModelCommand() {
    if (!v6UiState.modelCommandOpen) {
        return;
    }

    const target = byId(
        "chat-model-command-list",
    );

    const query = v6UiState.modelSearch
        .trim()
        .toLowerCase();

    const running = state.chatModels.filter(
        (model) => {
            if (!query) {
                return true;
            }

            const registry = (
                v6RegistryModelForActive(model)
            );

            return [
                model.id,
                registry?.name,
                registry?.file_name,
                registry?.quantization,
            ]
                .filter(Boolean)
                .join(" ")
                .toLowerCase()
                .includes(query);
        },
    );

    const available = state.models.filter(
        (registryModel) => {
            if (
                registryModel.status !== "available"
                || state.chatModels.some(
                    (activeModel) =>
                        chatModelMatchesRegistry(
                            activeModel,
                            registryModel,
                        ),
                )
            ) {
                return false;
            }

            if (!query) {
                return true;
            }

            return [
                registryModel.name,
                registryModel.file_name,
                registryModel.architecture,
                registryModel.quantization,
            ]
                .filter(Boolean)
                .join(" ")
                .toLowerCase()
                .includes(query);
        },
    );

    const sections = [];

    if (running.length) {
        sections.push(`
            <section class="model-command-section">
                <div class="model-command-section-title">
                    <span>Running</span>
                    <span>${running.length}</span>
                </div>

                ${running.map(
                    v6RunningModelMarkup,
                ).join("")}
            </section>
        `);
    }

    if (available.length) {
        sections.push(`
            <section class="model-command-section">
                <div class="model-command-section-title">
                    <span>Available</span>
                    <span>${available.length}</span>
                </div>

                ${available.map(
                    v6AvailableModelMarkup,
                ).join("")}
            </section>
        `);
    }

    target.innerHTML = sections.length
        ? sections.join("")
        : `
            <div class="model-command-empty">
                No matching models.
            </div>
        `;

    const selected = state.models.find(
        (model) =>
            model.model_id
            === v6UiState.selectedRegistryId,
    );

    const confirm = byId(
        "chat-model-confirm",
    );

    confirm.hidden = !selected;

    if (selected) {
        byId(
            "chat-model-confirm-name",
        ).textContent = (
            v6ModelDisplayName(selected)
        );

        byId(
            "chat-model-confirm-meta",
        ).textContent = [
            selected.quantization || "unknown",
            formatBytes(selected.size_bytes),
            "Automatic balanced plan",
        ].join(" · ");
    }

    const autoLaunch = byId(
        "chat-model-auto-launch",
    );

    const configure = byId(
        "chat-model-configure",
    );

    autoLaunch.disabled = (
        !selected
        || v6UiState.modelLaunchBusy
    );

    configure.disabled = (
        !selected
        || v6UiState.modelLaunchBusy
    );

    autoLaunch.textContent = (
        v6UiState.modelLaunchBusy
            ? "Launching…"
            : "Launch automatically"
    );
}

function v6SelectRunningModel(modelId) {
    if (
        state.chat.generating
        || state.chat.switchingModel
    ) {
        return;
    }

    const model = state.chatModels.find(
        (item) => item.id === modelId,
    );

    if (!model) {
        showToast(
            "Model unavailable",
            "The selected runtime is no longer active.",
            "error",
        );

        return;
    }

    state.chat.modelId = model.id;
    v6SyncSessionModel(model.id);

    loadChatConversation();
    renderChatModels();
    renderChatModelSummary();
    renderChatMessages();
    updateChatButtons();

    v6CloseModelCommand();

    byId("chat-input").focus();
}

async function v6LaunchSelectedModel() {
    const registryModel = state.models.find(
        (model) =>
            model.model_id
            === v6UiState.selectedRegistryId,
    );

    if (
        !registryModel
        || v6UiState.modelLaunchBusy
    ) {
        return;
    }

    const displayName = (
        v6ModelDisplayName(registryModel)
    );

    v6UiState.modelLaunchBusy = true;
    state.chat.switchingModel = true;
    state.chat.pendingRegistryId = (
        registryModel.model_id
    );

    v6RenderModelCommand();
    renderChatModelSummary();
    v6RenderModelTrigger();
    updateChatButtons();

    try {
        await fetchJson(
            "/api/v1/launch",
            {
                method: "POST",
                body: JSON.stringify({
                    model_id: (
                        registryModel.model_id
                    ),
                    goal: "balanced",
                    gpu_mode: "auto",
                    conflict_policy: "coexist",
                }),
            },
            300000,
        );

        const active = await v42WaitForChatModel(
            registryModel,
        );

        state.chat.modelId = active.id;
        v6SyncSessionModel(active.id);

        loadChatConversation();

        await loadData({
            silent: true,
        });

        showToast(
            "Model ready",
            `${displayName} is ready for Chat.`,
        );

        v6CloseModelCommand();
        byId("chat-input").focus();
    } catch (error) {
        showToast(
            "Model launch failed",
            error.message,
            "error",
        );
    } finally {
        v6UiState.modelLaunchBusy = false;
        state.chat.switchingModel = false;
        state.chat.pendingRegistryId = "";

        renderChatModels();
        renderChatModelSummary();
        renderChatMessages();
        updateChatButtons();
        v6RenderModelCommand();
    }
}

function v6ConfigureSelectedModel() {
    const modelId = (
        v6UiState.selectedRegistryId
    );

    if (!modelId) {
        return;
    }

    state.launch.modelId = modelId;
    state.launch.plan = null;

    renderLaunchModelOptions();
    renderPlan();

    v6CloseModelCommand();
    navigate("launch");

    window.setTimeout(
        () => byId("launch-model").focus(),
        0,
    );
}

function v6StartConversationModel() {
    const identity = (
        v6CurrentConversationIdentity()
    );

    const registry = (
        v6RegistryModelForIdentity(identity)
    );

    v6OpenModelCommand();

    if (registry) {
        v6UiState.selectedRegistryId = (
            registry.model_id
        );

        v6RenderModelCommand();
    }
}

function v6RenderModelTrigger() {
    const trigger = byId(
        "chat-model-trigger",
    );

    const dot = byId(
        "chat-model-trigger-dot",
    );

    const label = byId(
        "chat-model-trigger-label",
    );

    const meta = byId(
        "chat-model-trigger-meta",
    );

    trigger.disabled = (
        state.chat.generating
        || state.chat.switchingModel
    );

    if (state.chat.switchingModel) {
        const pending = state.models.find(
            (model) =>
                model.model_id
                === state.chat.pendingRegistryId,
        );

        dot.className = (
            "model-trigger-dot loading"
        );

        label.textContent = (
            v6ModelDisplayName(pending)
            || "Loading model"
        );

        meta.textContent = (
            "Planner is loading the model"
        );

        return;
    }

    const live = v6CurrentLiveModel();

    if (live) {
        const registry = (
            v6RegistryModelForActive(live)
        );

        const gpuCount = Array.isArray(
            live.mgai?.gpu_devices,
        )
            ? live.mgai.gpu_devices.length
            : 0;

        dot.className = (
            "model-trigger-dot online"
        );

        label.textContent = (
            v6ModelDisplayName(registry)
            || live.id
        );

        meta.textContent = [
            "Running",
            `${
                gpuCount
            } GPU${
                gpuCount === 1 ? "" : "s"
            }`,
            live.quantization
            || registry?.quantization,
        ]
            .filter(Boolean)
            .join(" · ");

        return;
    }

    const identity = (
        v6CurrentConversationIdentity()
    );

    if (identity) {
        const registry = (
            v6RegistryModelForIdentity(identity)
        );

        dot.className = (
            "model-trigger-dot offline"
        );

        label.textContent = (
            v6ModelDisplayName(registry)
            || identity
        );

        meta.textContent = (
            "Stopped · click to start or switch"
        );

        return;
    }

    dot.className = (
        "model-trigger-dot idle"
    );

    label.textContent = "Choose a model";
    meta.textContent = (
        state.loaded.models
            ? "Running and available models"
            : "Loading model catalog"
    );
}

/*
 * Preserve the model identity stored on a conversation even
 * after its runtime stops. The hidden native select remains
 * available as a compatibility bridge for the existing logic.
 */
renderChatModels = function renderChatModelsV6() {
    const select = byId(
        "chat-model",
    );

    if (
        !state.loaded.models
        || !state.loaded.chatModels
    ) {
        select.innerHTML = `
            <option value="">
                Loading model catalog…
            </option>
        `;

        select.disabled = true;

        v6RenderModelTrigger();
        renderChatModelSummary();
        updateChatButtons();

        return;
    }

    const running = state.chatModels;
    const available = state.models.filter(
        (model) =>
            model.status === "available"
            && !running.some(
                (activeModel) =>
                    chatModelMatchesRegistry(
                        activeModel,
                        model,
                    ),
            ),
    );

    select.innerHTML = [
        '<option value="">Choose a model</option>',
        running.length
            ? `
                <optgroup label="Running">
                    ${running.map(
                        (model) => `
                            <option value="${escapeHtml(
                                model.id,
                            )}">
                                ${escapeHtml(model.id)}
                            </option>
                        `,
                    ).join("")}
                </optgroup>
            `
            : "",
        available.length
            ? `
                <optgroup label="Available">
                    ${available.map(
                        (model) => `
                            <option value="__load__:${escapeHtml(
                                model.model_id,
                            )}">
                                ${escapeHtml(
                                    v6ModelDisplayName(model),
                                )}
                            </option>
                        `,
                    ).join("")}
                </optgroup>
            `
            : "",
    ].join("");

    const session = currentChatSession();

    let identity = (
        state.chat.modelId
        || session?.modelId
        || ""
    );

    const identityIsRunning = running.some(
        (model) => model.id === identity,
    );

    if (
        !identity
        && running.length
    ) {
        identity = running[0].id;
        state.chat.modelId = identity;

        if (session) {
            session.modelId = identity;
        }

        loadChatConversation();
    } else {
        state.chat.modelId = identity;
    }

    select.value = identityIsRunning
        ? identity
        : "";

    select.disabled = (
        state.chat.generating
        || state.chat.switchingModel
    );

    v6RenderModelTrigger();
    renderChatModelSummary();
    updateChatButtons();
    v6RenderModelCommand();
};

renderChatModelSummary = function renderChatModelSummaryV6() {
    const target = byId(
        "chat-model-summary",
    );

    if (state.chat.switchingModel) {
        const pending = state.models.find(
            (model) =>
                model.model_id
                === state.chat.pendingRegistryId,
        );

        target.hidden = false;

        target.innerHTML = `
            <div class="chat-model-loading">
                Loading
                <strong>
                    ${escapeHtml(
                        v6ModelDisplayName(pending)
                        || "selected model",
                    )}
                </strong>
                through the automatic planner.
            </div>
        `;

        return;
    }

    if (v6CurrentLiveModel()) {
        target.hidden = true;
        target.innerHTML = "";
        return;
    }

    const identity = (
        v6CurrentConversationIdentity()
    );

    if (!identity) {
        target.hidden = true;
        target.innerHTML = "";
        return;
    }

    const registry = (
        v6RegistryModelForIdentity(identity)
    );

    target.hidden = false;

    target.innerHTML = `
        <div class="chat-model-unavailable">
            <span>
                This conversation used
                <strong>
                    ${escapeHtml(
                        v6ModelDisplayName(registry)
                        || identity,
                    )}
                </strong>,
                which is currently stopped.
            </span>

            <button
                class="text-button"
                data-v6-start-model
                type="button"
            >
                Start model
            </button>
        </div>
    `;
};

const v6BaseRenderChatMessages = (
    renderChatMessages
);

renderChatMessages = function renderChatMessagesV6() {
    const target = byId(
        "chat-messages",
    );

    if (state.chat.messages.length) {
        v6BaseRenderChatMessages();
        return;
    }

    if (state.chat.switchingModel) {
        target.innerHTML = `
            <div class="chat-empty-state">
                <div class="chat-empty-mark">
                    ◌
                </div>

                <strong>
                    Preparing your model
                </strong>

                <p>
                    The planner is selecting the safest runtime,
                    GPU layout, and memory configuration.
                </p>
            </div>
        `;

        return;
    }

    const live = v6CurrentLiveModel();
    const identity = (
        v6CurrentConversationIdentity()
    );

    if (live) {
        const registry = (
            v6RegistryModelForActive(live)
        );

        target.innerHTML = `
            <div class="chat-empty-state">
                <div class="chat-empty-mark">
                    ${escapeHtml(
                        v6ModelInitials(
                            v6ModelDisplayName(registry)
                            || live.id,
                        ),
                    )}
                </div>

                <strong>
                    ${escapeHtml(
                        v6ModelDisplayName(registry)
                        || live.id,
                    )}
                    is ready
                </strong>

                <p>
                    Start a conversation. Messages stream locally
                    through the template-aware compatibility layer.
                </p>
            </div>
        `;

        return;
    }

    if (identity) {
        const registry = (
            v6RegistryModelForIdentity(identity)
        );

        target.innerHTML = `
            <div class="chat-empty-state">
                <div class="chat-empty-mark">
                    ${escapeHtml(
                        v6ModelInitials(
                            v6ModelDisplayName(registry)
                            || identity,
                        ),
                    )}
                </div>

                <strong>
                    Model is stopped
                </strong>

                <p>
                    This conversation remembers
                    ${escapeHtml(
                        v6ModelDisplayName(registry)
                        || identity,
                    )}.
                    Start it again or choose another model.
                </p>

                <div class="chat-empty-actions">
                    <button
                        class="button primary"
                        data-v6-start-model
                        type="button"
                    >
                        Start model
                    </button>

                    <button
                        class="button secondary"
                        data-v6-choose-model
                        type="button"
                    >
                        Choose another
                    </button>
                </div>
            </div>
        `;

        return;
    }

    target.innerHTML = `
        <div class="chat-empty-state">
            <div class="chat-empty-mark">
                MG
            </div>

            <strong>
                Your local models, ready when you are
            </strong>

            <p>
                Choose a running model or launch one automatically.
                Advanced GPU and runtime controls stay out of the way
                until you need them.
            </p>

            <div class="chat-empty-actions">
                <button
                    class="button primary"
                    data-v6-choose-model
                    type="button"
                >
                    Choose a model
                </button>
            </div>
        </div>
    `;
};

updateChatButtons = function updateChatButtonsV6() {
    const send = byId(
        "chat-send-button",
    );

    const stop = byId(
        "chat-stop-button",
    );

    const input = byId(
        "chat-input",
    );

    const modelSelect = byId(
        "chat-model",
    );

    const live = Boolean(
        v6CurrentLiveModel(),
    );

    send.classList.remove(
        "primary",
        "secondary",
        "danger",
    );

    if (state.chat.switchingModel) {
        send.disabled = true;
        send.classList.remove("stop-mode");
        send.innerHTML = `
            <span>Loading…</span>
        `;

        stop.hidden = true;
        input.disabled = false;
        input.placeholder = (
            "Model is loading…"
        );

        modelSelect.disabled = true;
        v6RenderModelTrigger();
        return;
    }

    if (state.chat.generating) {
        send.disabled = false;
        send.classList.add("stop-mode");
        send.innerHTML = `
            <span>Stop</span>
        `;

        stop.hidden = false;
        stop.disabled = false;
        stop.textContent = "Stop";

        input.disabled = true;
        modelSelect.disabled = true;

        v6RenderModelTrigger();
        return;
    }

    send.classList.remove("stop-mode");
    send.innerHTML = `
        <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="m4 4 16 8-16 8 3-8-3-8Z"></path>
            <path d="M7 12h13"></path>
        </svg>
        <span>Send</span>
    `;

    send.disabled = (
        !live
        || !input.value.trim()
    );

    stop.hidden = true;
    stop.disabled = false;
    stop.textContent = "Stop";

    input.disabled = false;
    input.placeholder = live
        ? "Message the active model"
        : "Choose a model to start chatting";

    modelSelect.disabled = false;

    v6RenderModelTrigger();
};

const v6BaseSendChatMessage = (
    sendChatMessage
);

sendChatMessage = async function sendChatMessageV6() {
    if (!v6CurrentLiveModel()) {
        v6OpenModelCommand();
        return;
    }

    return await v6BaseSendChatMessage();
};

selectChatSession = function selectChatSessionV6(
    sessionId,
) {
    const session = state.chat.sessions.find(
        (item) => item.id === sessionId,
    );

    if (!session) {
        return;
    }

    if (state.chat.generating) {
        stopChatGeneration();
    }

    state.chat.activeSessionId = session.id;
    state.chat.messages = session.messages.map(
        (message) => ({
            ...message,
        }),
    );

    state.chat.modelId = (
        session.modelId || ""
    );

    persistChatHistory();
    renderChatModels();
    renderChatModelSummary();
    renderChatMessages();
    updateChatButtons();

    v6SetHistoryOpen(false);

    byId("chat-input").focus();
};

const v6BaseDeleteChatSession = (
    deleteChatSession
);

deleteChatSession = function deleteChatSessionV6(
    sessionId,
) {
    v6BaseDeleteChatSession(sessionId);

    const session = currentChatSession();

    state.chat.modelId = (
        session?.modelId || ""
    );

    renderChatModels();
    renderChatModelSummary();
    renderChatMessages();
    updateChatButtons();
};

function v6ResizeComposer() {
    const input = byId("chat-input");

    input.style.height = "auto";

    input.style.height = `${
        Math.min(
            180,
            Math.max(
                54,
                input.scrollHeight,
            ),
        )
    }px`;
}

function v6InitializeInterface() {
    state.chat.historyOpen = false;

    v6SetHistoryOpen(false);
    v6ResizeComposer();

    renderChatModels();
    renderChatModelSummary();
    renderChatMessages();
    updateChatButtons();
    v6RenderModelTrigger();
}

byId("chat-history-button").addEventListener(
    "click",
    (event) => {
        event.preventDefault();
        event.stopImmediatePropagation();

        v6SetHistoryOpen(
            !state.chat.historyOpen,
        );
    },
    true,
);

byId("chat-history-scrim").addEventListener(
    "click",
    () => v6SetHistoryOpen(false),
);

byId("new-chat-button").addEventListener(
    "click",
    () => {
        window.setTimeout(
            () => v6SetHistoryOpen(false),
            0,
        );
    },
);

byId("chat-model-trigger").addEventListener(
    "click",
    v6OpenModelCommand,
);

byId("model-command-close").addEventListener(
    "click",
    v6CloseModelCommand,
);

byId("model-command-overlay").addEventListener(
    "click",
    (event) => {
        if (
            event.target.id
            === "model-command-overlay"
        ) {
            v6CloseModelCommand();
        }
    },
);

byId("chat-model-search").addEventListener(
    "input",
    (event) => {
        v6UiState.modelSearch = (
            event.target.value
        );

        v6RenderModelCommand();
    },
);

byId("chat-model-auto-launch").addEventListener(
    "click",
    v6LaunchSelectedModel,
);

byId("chat-model-configure").addEventListener(
    "click",
    v6ConfigureSelectedModel,
);

byId("chat-input").addEventListener(
    "input",
    () => {
        v6ResizeComposer();
        updateChatButtons();
    },
);

document.addEventListener(
    "click",
    (event) => {
        const runningButton = event.target.closest(
            "[data-v6-running-model]",
        );

        if (runningButton) {
            v6SelectRunningModel(
                runningButton.dataset
                    .v6RunningModel,
            );

            return;
        }

        const registryButton = event.target.closest(
            "[data-v6-registry-model]",
        );

        if (registryButton) {
            v6UiState.selectedRegistryId = (
                registryButton.dataset
                    .v6RegistryModel
            );

            v6RenderModelCommand();
            return;
        }

        if (
            event.target.closest(
                "[data-v6-start-model]",
            )
        ) {
            v6StartConversationModel();
            return;
        }

        if (
            event.target.closest(
                "[data-v6-choose-model]",
            )
        ) {
            v6OpenModelCommand();
            return;
        }

        if (
            event.target.closest(
                "[data-open-chat-settings]",
            )
        ) {
            openChatSettings();
        }
    },
);

document.addEventListener(
    "keydown",
    (event) => {
        if (
            event.key === "Escape"
            && v6UiState.modelCommandOpen
        ) {
            event.preventDefault();
            event.stopImmediatePropagation();

            v6CloseModelCommand();
            return;
        }

        if (
            event.key === "Escape"
            && state.chat.historyOpen
        ) {
            event.preventDefault();
            event.stopImmediatePropagation();

            v6SetHistoryOpen(false);
        }
    },
    true,
);

window.setTimeout(
    v6InitializeInterface,
    0,
);

/* PREMIUM_HF_V6_2_CONTROLLER START */

const v62State = {
    hubOpen: false,
    repository: null,
    downloads: [],
    pollTimer: null,
    completedSeen: new Set(),
};

function v62NormalizePath(value) {
    return String(value || "")
        .replaceAll("\\", "/")
        .replace(/\/+/g, "/")
        .toLowerCase()
        .replace(/\.gguf$/i, "");
}

function v62Basename(value) {
    return v62NormalizePath(value)
        .split("/")
        .filter(Boolean)
        .at(-1)
        || "";
}

/*
 * Strict identity matching fixes the catalog bug where
 * one running model could accidentally hide unrelated
 * registry models.
 */
chatModelMatchesRegistry = function
chatModelMatchesRegistryV62(
    chatModel,
    registryModel,
) {
    if (!chatModel || !registryModel) {
        return false;
    }

    const activeRegistryId = String(
        chatModel.registry_model_id
        || chatModel.mgai?.registry_model_id
        || "",
    );

    if (
        activeRegistryId
        && activeRegistryId
        === String(
            registryModel.model_id
            || ""
        )
    ) {
        return true;
    }

    const activePaths = [
        chatModel.mgai?.model_path,
        chatModel.root,
    ]
        .map(v62NormalizePath)
        .filter(Boolean);

    const registryPaths = [
        registryModel.path,
        registryModel.runtime_model_path,
    ]
        .map(v62NormalizePath)
        .filter(Boolean);

    if (
        activePaths.some(
            (activePath) =>
                registryPaths.includes(
                    activePath,
                ),
        )
    ) {
        return true;
    }

    const activeNames = new Set(
        [
            chatModel.id,
            chatModel.mgai?.model_name,
            chatModel.mgai?.model_path,
            chatModel.root,
        ]
            .map(v62Basename)
            .filter(Boolean),
    );

    const registryNames = [
        registryModel.file_name,
        registryModel.path,
        registryModel.runtime_model_path,
        registryModel.name,
    ]
        .map(v62Basename)
        .filter(Boolean);

    return registryNames.some(
        (name) =>
            activeNames.has(name),
    );
};

v6RegistryModelForActive = function
v6RegistryModelForActiveV62(
    activeModel,
) {
    if (!activeModel) {
        return null;
    }

    return state.models.find(
        (registryModel) =>
            chatModelMatchesRegistry(
                activeModel,
                registryModel,
            ),
    ) || null;
};

function v62UnavailableModelMarkup(
    model,
) {
    const status = String(
        model.status || "missing",
    ).toLowerCase();

    const meta = [
        model.quantization || "unknown",
        formatBytes(model.size_bytes),
        status,
    ]
        .filter(Boolean)
        .join(" · ");

    return `
        <div
            class="
                model-command-item
                unavailable
            "
        >
            <span class="model-command-item-icon">
                ${escapeHtml(
                    v6ModelInitials(
                        v6ModelDisplayName(
                            model,
                        ),
                    ),
                )}
            </span>

            <span class="model-command-item-copy">
                <strong>
                    ${escapeHtml(
                        v6ModelDisplayName(
                            model,
                        ),
                    )}
                </strong>

                <small>
                    ${escapeHtml(meta)}
                </small>
            </span>

            <span
                class="
                    model-command-item-status
                    ${escapeHtml(status)}
                "
            >
                ${escapeHtml(status)}
            </span>
        </div>
    `;
}

v6AvailableModelMarkup = function
v6AvailableModelMarkupV62(
    model,
) {
    const selected = (
        model.model_id
        === v6UiState.selectedRegistryId
    );

    const meta = [
        model.quantization || "unknown",
        formatBytes(model.size_bytes),
        formatContext(
            model.context_length,
        ),
    ]
        .filter(Boolean)
        .join(" · ");

    return `
        <button
            class="
                model-command-item
                ${selected ? "selected" : ""}
            "
            data-v6-registry-model="${escapeHtml(
                model.model_id,
            )}"
            type="button"
        >
            <span class="model-command-item-icon">
                ${escapeHtml(
                    v6ModelInitials(
                        v6ModelDisplayName(
                            model,
                        ),
                    ),
                )}
            </span>

            <span class="model-command-item-copy">
                <strong>
                    ${escapeHtml(
                        v6ModelDisplayName(
                            model,
                        ),
                    )}
                </strong>

                <small>
                    ${escapeHtml(meta)}
                </small>
            </span>

            <span class="model-command-item-status">
                Local
            </span>
        </button>
    `;
};

v6RenderModelCommand = function
v6RenderModelCommandV62() {
    if (!v6UiState.modelCommandOpen) {
        return;
    }

    const target = byId(
        "chat-model-command-list",
    );

    const query = v6UiState.modelSearch
        .trim()
        .toLowerCase();

    const includesQuery = (
        values,
    ) => (
        !query
        || values
            .filter(Boolean)
            .join(" ")
            .toLowerCase()
            .includes(query)
    );

    const running = state.chatModels.filter(
        (model) => {
            const registry = (
                v6RegistryModelForActive(
                    model,
                )
            );

            return includesQuery(
                [
                    model.id,
                    registry?.name,
                    registry?.file_name,
                    registry?.quantization,
                ],
            );
        },
    );

    const matchedRegistryIds = new Set(
        running
            .map(
                (model) =>
                    v6RegistryModelForActive(
                        model,
                    )?.model_id,
            )
            .filter(Boolean),
    );

    const local = state.models.filter(
        (model) =>
            !matchedRegistryIds.has(
                model.model_id,
            )
            && includesQuery(
                [
                    model.name,
                    model.file_name,
                    model.architecture,
                    model.quantization,
                    model.status,
                ],
            ),
    );

    const available = local.filter(
        (model) =>
            String(
                model.status,
            ).toLowerCase()
            === "available",
    );

    const unavailable = local.filter(
        (model) =>
            String(
                model.status,
            ).toLowerCase()
            !== "available",
    );

    const sections = [];

    if (running.length) {
        sections.push(`
            <section class="model-command-section">
                <div class="model-command-section-title">
                    <span>Running</span>
                    <span>${running.length}</span>
                </div>

                ${running.map(
                    v6RunningModelMarkup,
                ).join("")}
            </section>
        `);
    }

    if (available.length) {
        sections.push(`
            <section class="model-command-section">
                <div class="model-command-section-title">
                    <span>Local models</span>
                    <span>${available.length}</span>
                </div>

                ${available.map(
                    v6AvailableModelMarkup,
                ).join("")}
            </section>
        `);
    }

    if (unavailable.length) {
        sections.push(`
            <section class="model-command-section">
                <div class="model-command-section-title">
                    <span>Unavailable</span>
                    <span>${unavailable.length}</span>
                </div>

                ${unavailable.map(
                    v62UnavailableModelMarkup,
                ).join("")}
            </section>
        `);
    }

    target.innerHTML = sections.length
        ? sections.join("")
        : `
            <div class="model-command-empty">
                No matching local models.
            </div>
        `;

    const selected = state.models.find(
        (model) =>
            model.model_id
            === v6UiState.selectedRegistryId,
    );

    const confirm = byId(
        "chat-model-confirm",
    );

    confirm.hidden = !selected;

    if (selected) {
        byId(
            "chat-model-confirm-name",
        ).textContent = (
            v6ModelDisplayName(
                selected,
            )
        );

        byId(
            "chat-model-confirm-meta",
        ).textContent = [
            selected.quantization
            || "unknown",
            formatBytes(
                selected.size_bytes,
            ),
            "Automatic balanced plan",
        ].join(" · ");
    }

    const autoLaunch = byId(
        "chat-model-auto-launch",
    );

    const configure = byId(
        "chat-model-configure",
    );

    autoLaunch.disabled = (
        !selected
        || v6UiState.modelLaunchBusy
    );

    configure.disabled = (
        !selected
        || v6UiState.modelLaunchBusy
    );

    autoLaunch.textContent = (
        v6UiState.modelLaunchBusy
            ? "Launching…"
            : "Launch automatically"
    );
};


/* Premium Chat renderer */

const v62EmptyChatRenderer = (
    renderChatMessages
);

function v62AssistantName() {
    const live = v6CurrentLiveModel();

    const registry = live
        ? v6RegistryModelForActive(
            live,
        )
        : v6RegistryModelForIdentity(
            v6CurrentConversationIdentity(),
        );

    return (
        v6ModelDisplayName(registry)
        || live?.id
        || "Assistant"
    );
}

renderChatMessages = function
renderChatMessagesV62() {
    const target = byId(
        "chat-messages",
    );

    if (!state.chat.messages.length) {
        v62EmptyChatRenderer();
        return;
    }

    const assistantName = (
        v62AssistantName()
    );

    target.innerHTML = (
        state.chat.messages.map(
            (message) => {
                if (
                    message.role
                    === "user"
                ) {
                    return `
                        <article
                            class="
                                premium-message
                                user
                            "
                            data-message-id="${escapeHtml(
                                message.id,
                            )}"
                        >
                            <div class="premium-user-bubble">
                                <div class="message-content">${escapeHtml(
                                    message.content,
                                )}</div>
                            </div>
                        </article>
                    `;
                }

                return `
                    <article
                        class="
                            premium-message
                            assistant
                        "
                        data-message-id="${escapeHtml(
                            message.id,
                        )}"
                    >
                        <div class="premium-assistant-avatar">
                            ${escapeHtml(
                                v6ModelInitials(
                                    assistantName,
                                ),
                            )}
                        </div>

                        <div class="premium-assistant-content">
                            <div class="premium-message-header">
                                <strong>
                                    ${escapeHtml(
                                        assistantName,
                                    )}
                                </strong>

                                ${
                                    message.content
                                        ? `
                                            <button
                                                class="premium-copy-button"
                                                data-copy-message="${escapeHtml(
                                                    message.id,
                                                )}"
                                                type="button"
                                            >
                                                Copy
                                            </button>
                                        `
                                        : ""
                                }
                            </div>

                            <div class="message-content">${renderMarkdown(
                                message.content
                                || "Generating…",
                            )}</div>
                        </div>
                    </article>
                `;
            },
        ).join("")
    );

    requestAnimationFrame(
        () => {
            target.scrollTop = (
                target.scrollHeight
            );
        },
    );
};


/* Hugging Face dialog */

function v62OpenHub() {
    if (v6UiState.modelCommandOpen) {
        v6CloseModelCommand();
    }

    v62State.hubOpen = true;

    byId(
        "huggingface-overlay",
    ).hidden = false;

    v62LoadDownloads();

    window.setTimeout(
        () => byId(
            "huggingface-repository",
        ).focus(),
        0,
    );
}

function v62CloseHub() {
    v62State.hubOpen = false;

    byId(
        "huggingface-overlay",
    ).hidden = true;
}

function v62RepositoryFileMarkup(
    file,
) {
    const parts = String(
        file.path,
    ).split("/");

    const name = (
        parts.at(-1)
        || file.path
    );

    const meta = [
        file.sharded
            ? `${
                file.shard_count
            }-file shard set`
            : "Single GGUF",
        file.size_bytes
            ? formatBytes(
                file.size_bytes,
            )
            : "Size unavailable",
    ].join(" · ");

    return `
        <article class="huggingface-file">
            <div class="huggingface-file-copy">
                <strong title="${escapeHtml(
                    file.path,
                )}">
                    ${escapeHtml(name)}
                </strong>

                <small>
                    ${escapeHtml(meta)}
                </small>
            </div>

            <span class="huggingface-file-size">
                ${escapeHtml(
                    file.size_bytes
                        ? formatBytes(
                            file.size_bytes,
                        )
                        : "—",
                )}
            </span>

            <button
                class="button primary"
                data-huggingface-download="${escapeHtml(
                    file.path,
                )}"
                type="button"
            >
                Download
            </button>
        </article>
    `;
}

function v62RenderRepository() {
    const repository = (
        v62State.repository
    );

    const section = byId(
        "huggingface-repository-result",
    );

    if (!repository) {
        section.hidden = true;
        return;
    }

    section.hidden = false;

    byId(
        "huggingface-result-name",
    ).textContent = (
        `${repository.repo_id}`
        + ` · ${repository.revision}`
    );

    byId(
        "huggingface-result-count",
    ).textContent = (
        `${repository.files.length}`
        + ` GGUF file${
            repository.files.length
            === 1
                ? ""
                : "s"
        }`
    );

    const authNote = byId(
        "huggingface-auth-note",
    );

    authNote.classList.toggle(
        "authenticated",
        Boolean(
            repository.token_configured,
        ),
    );

    authNote.innerHTML = (
        repository.token_configured
            ? `
                Server authentication is configured.
                Private or gated repositories can be
                accessed when your token has permission.
            `
            : `
                Public repositories work immediately.
                Set <code>HF_TOKEN</code> in
                <code>.env</code> for private or
                gated models.
            `
    );

    byId(
        "huggingface-file-list",
    ).innerHTML = (
        repository.files.length
            ? repository.files.map(
                v62RepositoryFileMarkup,
            ).join("")
            : `
                <div class="huggingface-empty">
                    This repository does not expose
                    any GGUF files.
                </div>
            `
    );
}

async function v62InspectRepository(
    event,
) {
    event.preventDefault();

    const repoId = byId(
        "huggingface-repository",
    ).value.trim();

    const revision = byId(
        "huggingface-revision",
    ).value.trim()
        || "main";

    if (!repoId) {
        return;
    }

    const button = byId(
        "huggingface-inspect",
    );

    button.disabled = true;
    button.textContent = (
        "Inspecting…"
    );

    try {
        const query = (
            new URLSearchParams({
                repo_id: repoId,
                revision,
            })
        );

        v62State.repository = (
            await fetchJson(
                `/api/v1/huggingface/repository?${
                    query.toString()
                }`,
                {},
                60000,
            )
        );

        v62RenderRepository();

        showToast(
            "Repository ready",
            `${
                v62State.repository
                    .files.length
            } GGUF files found.`,
        );
    } catch (error) {
        v62State.repository = null;
        v62RenderRepository();

        showToast(
            "Repository inspection failed",
            error.message,
            "error",
        );
    } finally {
        button.disabled = false;
        button.textContent = (
            "Inspect repository"
        );
    }
}

async function v62StartDownload(
    filename,
) {
    const repository = (
        v62State.repository
    );

    if (!repository) {
        return;
    }

    try {
        await fetchJson(
            "/api/v1/huggingface/downloads",
            {
                method: "POST",
                body: JSON.stringify({
                    repo_id:
                        repository.repo_id,
                    revision:
                        repository.revision,
                    filename,
                    overwrite: false,
                }),
            },
            90000,
        );

        showToast(
            "Download started",
            String(filename)
                .split("/")
                .at(-1),
        );

        await v62LoadDownloads();
    } catch (error) {
        showToast(
            "Download failed to start",
            error.message,
            "error",
        );
    }
}

function v62DownloadStatusBadge(
    status,
) {
    const normalized = String(
        status || "unknown",
    ).toLowerCase();

    const variant = (
        normalized === "completed"
            ? "success"
            : [
                "error",
                "cancelled",
                "interrupted",
            ].includes(normalized)
                ? "danger"
                : "accent"
    );

    return `
        <span class="badge ${variant}">
            ${escapeHtml(normalized)}
        </span>
    `;
}

function v62RenderDownloads() {
    const target = byId(
        "huggingface-download-list",
    );

    if (!v62State.downloads.length) {
        target.innerHTML = `
            <div class="huggingface-empty">
                No Hugging Face downloads yet.
            </div>
        `;

        return;
    }

    target.innerHTML = (
        v62State.downloads.map(
            (task) => {
                const progress = Math.max(
                    0,
                    Math.min(
                        100,
                        Number(
                            task.progress_percent
                            || 0,
                        ),
                    ),
                );

                const cancellable = [
                    "queued",
                    "downloading",
                    "cancelling",
                ].includes(
                    String(
                        task.status,
                    ).toLowerCase(),
                );

                const displayFile = (
                    task.current_file
                    || task.files?.[0]
                    || task.repo_id
                );

                return `
                    <article
                        class="
                            huggingface-download
                            ${escapeHtml(
                                task.status,
                            )}
                        "
                    >
                        <div class="huggingface-download-header">
                            <div>
                                <strong>
                                    ${escapeHtml(
                                        String(
                                            displayFile,
                                        )
                                        .split("/")
                                        .at(-1),
                                    )}
                                </strong>

                                <small>
                                    ${escapeHtml(
                                        task.repo_id,
                                    )}
                                    ·
                                    ${escapeHtml(
                                        task.revision,
                                    )}
                                </small>
                            </div>

                            ${v62DownloadStatusBadge(
                                task.status,
                            )}
                        </div>

                        <div class="huggingface-progress">
                            <span
                                style="width:${
                                    progress
                                }%"
                            ></span>
                        </div>

                        <div class="huggingface-download-footer">
                            <span>
                                ${
                                    formatBytes(
                                        task.bytes_downloaded,
                                    )
                                }
                                ${
                                    task.bytes_total
                                        ? `of ${
                                            formatBytes(
                                                task.bytes_total,
                                            )
                                        }`
                                        : ""
                                }
                                ·
                                ${progress.toFixed(1)}%
                            </span>

                            ${
                                cancellable
                                    ? `
                                        <button
                                            class="text-button"
                                            data-huggingface-cancel="${escapeHtml(
                                                task.task_id,
                                            )}"
                                            type="button"
                                        >
                                            Cancel
                                        </button>
                                    `
                                    : ""
                            }
                        </div>

                        ${
                            task.error
                                ? `
                                    <div class="huggingface-download-error">
                                        ${escapeHtml(
                                            task.error,
                                        )}
                                    </div>
                                `
                                : ""
                        }
                    </article>
                `;
            },
        ).join("")
    );
}

async function v62LoadDownloads() {
    try {
        const payload = await fetchJson(
            "/api/v1/huggingface/downloads",
            {},
            15000,
        );

        v62State.downloads = (
            Array.isArray(
                payload.downloads,
            )
                ? payload.downloads
                : []
        );

        let newlyCompleted = false;

        for (
            const task
            of v62State.downloads
        ) {
            if (
                task.status
                === "completed"
                && !v62State
                    .completedSeen
                    .has(
                        task.task_id,
                    )
            ) {
                v62State
                    .completedSeen
                    .add(
                        task.task_id,
                    );

                newlyCompleted = true;

                showToast(
                    "Model added",
                    "The GGUF file is now "
                    + "available in the local library.",
                );
            }
        }

        v62RenderDownloads();

        if (newlyCompleted) {
            await loadData({
                silent: true,
            });

            v6RenderModelCommand();
        }

        const active = (
            v62State.downloads.some(
                (task) =>
                    [
                        "queued",
                        "downloading",
                        "cancelling",
                    ].includes(
                        task.status,
                    ),
            )
        );

        window.clearTimeout(
            v62State.pollTimer,
        );

        if (active) {
            v62State.pollTimer = (
                window.setTimeout(
                    v62LoadDownloads,
                    1000,
                )
            );
        }
    } catch (error) {
        if (v62State.hubOpen) {
            showToast(
                "Download queue unavailable",
                error.message,
                "error",
            );
        }
    }
}

async function v62CancelDownload(
    taskId,
) {
    try {
        await fetchJson(
            `/api/v1/huggingface/downloads/${
                encodeURIComponent(
                    taskId,
                )
            }/cancel`,
            {
                method: "POST",
                body: JSON.stringify({}),
            },
            15000,
        );

        await v62LoadDownloads();
    } catch (error) {
        showToast(
            "Cancellation failed",
            error.message,
            "error",
        );
    }
}

byId("huggingface-button")
    .addEventListener(
        "click",
        v62OpenHub,
    );

byId("chat-huggingface-button")
    .addEventListener(
        "click",
        v62OpenHub,
    );

byId("huggingface-close")
    .addEventListener(
        "click",
        v62CloseHub,
    );

byId("huggingface-overlay")
    .addEventListener(
        "click",
        (event) => {
            if (
                event.target.id
                === "huggingface-overlay"
            ) {
                v62CloseHub();
            }
        },
    );

byId("huggingface-repository-form")
    .addEventListener(
        "submit",
        v62InspectRepository,
    );

byId("huggingface-refresh-downloads")
    .addEventListener(
        "click",
        v62LoadDownloads,
    );

document.addEventListener(
    "click",
    (event) => {
        const download = (
            event.target.closest(
                "[data-huggingface-download]",
            )
        );

        if (download) {
            v62StartDownload(
                download.dataset
                    .huggingfaceDownload,
            );

            return;
        }

        const cancel = (
            event.target.closest(
                "[data-huggingface-cancel]",
            )
        );

        if (cancel) {
            v62CancelDownload(
                cancel.dataset
                    .huggingfaceCancel,
            );
        }
    },
);

document.addEventListener(
    "keydown",
    (event) => {
        if (
            event.key === "Escape"
            && v62State.hubOpen
        ) {
            event.preventDefault();
            event.stopImmediatePropagation();

            v62CloseHub();
        }
    },
    true,
);

window.setTimeout(
    () => {
        renderChatMessages();
        v62LoadDownloads();
    },
    0,
);

/* PREMIUM_HF_V6_2_CONTROLLER END */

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

/* CHAT_POLISH_V6_4_CONTROLLER START */

function v64ResizeComposer() {
    const input = byId(
        "chat-input",
    );

    if (!input) {
        return;
    }

    input.style.height = "55px";

    if (!input.value.trim()) {
        return;
    }

    const nextHeight = Math.min(
        180,
        Math.max(
            55,
            input.scrollHeight,
        ),
    );

    input.style.height = (
        `${nextHeight}px`
    );
}

byId("chat-input")
    .addEventListener(
        "input",
        v64ResizeComposer,
    );

byId("chat-input")
    .addEventListener(
        "keydown",
        () => {
            window.setTimeout(
                v64ResizeComposer,
                0,
            );
        },
    );

byId("chat-send-button")
    .addEventListener(
        "click",
        () => {
            window.setTimeout(
                v64ResizeComposer,
                0,
            );
        },
    );

window.setTimeout(
    v64ResizeComposer,
    0,
);

/* CHAT_POLISH_V6_4_CONTROLLER END */

/* CHAT_FLOW_V6_5_CONTROLLER START */

const v65ChatFlowState = {
    frame: null,
};

function v65FollowLatestMessage() {
    const messages = byId(
        "chat-messages",
    );

    if (!messages) {
        return;
    }

    if (v65ChatFlowState.frame !== null) {
        return;
    }

    v65ChatFlowState.frame = (
        window.requestAnimationFrame(
            () => {
                v65ChatFlowState.frame = null;

                messages.scrollTop = (
                    messages.scrollHeight
                );
            },
        )
    );
}

/*
 * Replace the original per-token direct scroll write.
 * Rendering and scrolling now happen once per animation
 * frame, preventing visible jumping at high token speeds.
 */

updateChatMessage = function
updateChatMessageV65(
    message,
) {
    const element = document.querySelector(
        `[data-message-id="${message.id}"]`,
    );

    if (!element) {
        renderChatMessages();
        v65FollowLatestMessage();
        return;
    }

    const content = element.querySelector(
        ".message-content",
    );

    if (!content) {
        return;
    }

    content.innerHTML = renderMarkdown(
        message.content || "Generating…",
    );

    /*
     * Always follow active generation. The newest tokens
     * stay above the composer while older text moves up.
     */
    v65FollowLatestMessage();
};

/*
 * After a complete render—sending, completion, stopping,
 * history selection or page restoration—keep the newest
 * conversation turn visible.
 */

const v65RenderChatMessagesBase = (
    renderChatMessages
);

renderChatMessages = function
renderChatMessagesV65() {
    v65RenderChatMessagesBase();

    if (state.chat.messages.length) {
        v65FollowLatestMessage();
    }
};

window.addEventListener(
    "resize",
    () => {
        if (
            state.chat.generating
            || state.chat.messages.length
        ) {
            v65FollowLatestMessage();
        }
    },
);

window.setTimeout(
    v65FollowLatestMessage,
    0,
);

/* CHAT_FLOW_V6_5_CONTROLLER END */

/* RUNTIME_PACKS_V7_1_UI_CONTROLLER START */

pageInformation["runtime-packs"] = {
    context: "Infrastructure",
    title: "Runtime packs",
};

const v71RuntimePacksState = {
    host: null,
    packs: [],
    tasks: [],
    loading: false,
    loaded: false,
    showIncompatible: false,
    pollTimer: null,
};

function v71RuntimeTaskIsActive(task) {
    return [
        "queued",
        "pulling",
        "removing",
    ].includes(
        String(task?.status || "")
            .toLowerCase(),
    );
}

function v71LatestTaskForPack(packId) {
    return v71RuntimePacksState.tasks
        .filter(
            (task) => task.pack_id === packId,
        )
        .sort(
            (left, right) => String(
                right.updated_at || "",
            ).localeCompare(
                String(left.updated_at || ""),
            ),
        )[0] || null;
}

function v71RuntimePlatformLabel(value) {
    const labels = {
        "windows-wsl": "Windows WSL",
        linux: "Linux",
        macos: "macOS",
    };

    return labels[value] || String(value || "Unknown");
}

function v71RuntimeVendorLabel(vendors) {
    const labels = {
        nvidia: "NVIDIA",
        amd: "AMD",
        intel: "Intel",
        apple: "Apple Silicon",
        cpu: "CPU",
    };

    const values = (vendors || []).map(
        (vendor) => labels[vendor] || vendor,
    );

    return values.join(" + ") || "CPU";
}

function v71RuntimeStatusLabel(pack) {
    if (pack.installed) {
        return "Ready";
    }

    const labels = {
        not_installed: "Not installed",
        incompatible: "Incompatible",
        docker_unavailable: "Docker unavailable",
        native_worker_required: "Native worker",
    };

    return labels[pack.status]
        || String(pack.status || "Unknown");
}

function v71RuntimePackTaskMarkup(task) {
    if (!task) {
        return "";
    }

    const status = String(
        task.status || "unknown",
    ).toLowerCase();

    const active = v71RuntimeTaskIsActive(task);
    const error = status === "error";
    const progress = Math.max(
        0,
        Math.min(
            100,
            Number(task.progress_percent || 0),
        ),
    );

    if (!active && !error && status !== "interrupted") {
        return "";
    }

    const detail = task.error
        || task.message
        || "Runtime operation in progress.";

    return `
        <div class="runtime-pack-task ${
            error || status === "interrupted"
                ? "error"
                : ""
        }">
            <div class="runtime-pack-task-copy">
                <strong>${escapeHtml(status)}</strong>
                <span title="${escapeHtml(detail)}">
                    ${escapeHtml(detail)}
                </span>
            </div>

            ${
                active
                    ? `
                        <div class="runtime-pack-progress">
                            <span style="width: ${progress}%"></span>
                        </div>
                    `
                    : ""
            }
        </div>
    `;
}

function v71RuntimePackActions(pack, task) {
    const active = v71RuntimeTaskIsActive(task);

    if (!pack.compatible) {
        return `
            <button
                class="button secondary"
                type="button"
                disabled
            >
                Unavailable here
            </button>

            <span class="runtime-pack-actions-note">
                No files will be downloaded
            </span>
        `;
    }

    if (pack.install_mode === "native_worker") {
        return `
            <button
                class="button secondary"
                type="button"
                disabled
            >
                Native worker required
            </button>

            <span class="runtime-pack-actions-note">
                Separate macOS installer
            </span>
        `;
    }

    if (!pack.installable && !pack.installed) {
        return `
            <button
                class="button secondary"
                type="button"
                disabled
            >
                Docker unavailable
            </button>
        `;
    }

    if (pack.installed) {
        return `
            <button
                class="button secondary"
                data-runtime-pack-action="update"
                data-runtime-pack-id="${escapeHtml(pack.pack_id)}"
                type="button"
                ${active ? "disabled" : ""}
            >
                ${active ? "Working…" : "Update"}
            </button>

            <button
                class="button danger"
                data-runtime-pack-action="remove"
                data-runtime-pack-id="${escapeHtml(pack.pack_id)}"
                type="button"
                ${active ? "disabled" : ""}
            >
                Remove
            </button>

            <span class="runtime-pack-actions-note">
                Active containers are protected
            </span>
        `;
    }

    return `
        <button
            class="button primary"
            data-runtime-pack-action="install"
            data-runtime-pack-id="${escapeHtml(pack.pack_id)}"
            type="button"
            ${active ? "disabled" : ""}
        >
            ${active ? "Installing…" : "Install"}
        </button>

        <span class="runtime-pack-actions-note">
            Pulls only this runtime image
        </span>
    `;
}

function v71RuntimePackCard(pack) {
    const task = v71LatestTaskForPack(
        pack.pack_id,
    );

    const stage = String(
        pack.release_stage || "unknown",
    ).toLowerCase();

    const backend = String(
        pack.backend || "runtime",
    );

    const installedSize = pack.installed_size_bytes
        ? formatBytes(pack.installed_size_bytes)
        : pack.installed
            ? "Installed"
            : "On demand";

    const imageName = pack.image
        ? String(pack.image).split("/").at(-1)
        : "Native worker";

    const compatibility = pack.recommended
        ? pack.recommendation_reason
            || pack.compatibility_reason
        : pack.compatibility_reason;

    return `
        <article class="runtime-pack-card ${
            pack.recommended ? "recommended" : ""
        } ${
            pack.compatible ? "" : "incompatible"
        }">
            <header class="runtime-pack-card-header">
                <div class="runtime-pack-engine-icon">
                    ${escapeHtml(backend.slice(0, 5))}
                </div>

                <div class="runtime-pack-title">
                    <div class="runtime-pack-eyebrow">
                        ${escapeHtml(pack.engine)} · ${escapeHtml(pack.backend)}
                    </div>

                    <h4>${escapeHtml(pack.display_name)}</h4>

                    <p>${escapeHtml(pack.description)}</p>
                </div>

                <div class="runtime-pack-badges">
                    ${
                        pack.recommended
                            ? '<span class="runtime-pack-badge recommended">Recommended</span>'
                            : ""
                    }

                    <span class="runtime-pack-badge ${
                        pack.installed ? "ready" : ""
                    }">
                        ${escapeHtml(v71RuntimeStatusLabel(pack))}
                    </span>

                    <span class="runtime-pack-badge ${escapeHtml(stage)}">
                        ${escapeHtml(stage)}
                    </span>
                </div>
            </header>

            <div class="runtime-pack-formats">
                ${(pack.supported_model_formats || [])
                    .map(
                        (format) => `
                            <span class="runtime-pack-format">
                                ${escapeHtml(format)}
                            </span>
                        `,
                    )
                    .join("")}
            </div>

            <div class="runtime-pack-meta">
                <div>
                    <span>Storage</span>
                    <strong>${escapeHtml(installedSize)}</strong>
                </div>

                <div>
                    <span>Install mode</span>
                    <strong>${escapeHtml(
                        pack.install_mode === "docker_image"
                            ? "Docker image"
                            : "Native worker",
                    )}</strong>
                </div>

                <div title="${escapeHtml(pack.image || "Native worker")}">
                    <span>Artifact</span>
                    <strong>${escapeHtml(imageName)}</strong>
                </div>
            </div>

            <div class="runtime-pack-compatibility">
                ${escapeHtml(compatibility)}
            </div>

            ${v71RuntimePackTaskMarkup(task)}

            <footer class="runtime-pack-actions">
                ${v71RuntimePackActions(pack, task)}
            </footer>
        </article>
    `;
}

function v71RuntimePackSection(
    title,
    description,
    packs,
    className = "",
) {
    if (!packs.length) {
        return "";
    }

    return `
        <section class="runtime-pack-section">
            <header class="runtime-pack-section-header">
                <div>
                    <h3>${escapeHtml(title)}</h3>
                    <p>${escapeHtml(description)}</p>
                </div>

                <span class="runtime-pack-section-count">
                    ${packs.length} ${packs.length === 1 ? "pack" : "packs"}
                </span>
            </header>

            <div class="runtime-pack-grid ${escapeHtml(className)}">
                ${packs.map(v71RuntimePackCard).join("")}
            </div>
        </section>
    `;
}

function v71RenderRuntimeTaskStrip() {
    const strip = byId(
        "runtime-pack-task-strip",
    );

    if (!strip) {
        return;
    }

    const active = v71RuntimePacksState.tasks.find(
        v71RuntimeTaskIsActive,
    );

    const recentError = v71RuntimePacksState.tasks.find(
        (task) => [
            "error",
            "interrupted",
        ].includes(
            String(task.status || "").toLowerCase(),
        ),
    );

    const task = active || recentError;

    if (!task) {
        strip.hidden = true;
        strip.className = "runtime-pack-task-strip";
        strip.innerHTML = "";
        return;
    }

    const pack = v71RuntimePacksState.packs.find(
        (item) => item.pack_id === task.pack_id,
    );

    const error = [
        "error",
        "interrupted",
    ].includes(
        String(task.status || "").toLowerCase(),
    );

    const progress = Math.max(
        0,
        Math.min(
            100,
            Number(task.progress_percent || 0),
        ),
    );

    strip.hidden = false;
    strip.className = (
        `runtime-pack-task-strip ${error ? "error" : ""}`
    );

    strip.innerHTML = `
        <div class="runtime-pack-task-strip-header">
            <strong>
                ${escapeHtml(pack?.display_name || task.pack_id)}
                · ${escapeHtml(task.action)}
            </strong>

            <span>
                ${escapeHtml(task.error || task.message || task.status)}
            </span>
        </div>

        ${
            v71RuntimeTaskIsActive(task)
                ? `
                    <div class="runtime-pack-progress">
                        <span style="width: ${progress}%"></span>
                    </div>
                `
                : ""
        }
    `;
}

function v71RenderRuntimePacks() {
    const content = byId(
        "runtime-packs-content",
    );

    if (!content) {
        return;
    }

    if (
        v71RuntimePacksState.loading
        && !v71RuntimePacksState.loaded
    ) {
        content.innerHTML = `
            <div class="runtime-packs-loading">
                <span></span>
                Reading the runtime catalog…
            </div>
        `;
        return;
    }

    const host = v71RuntimePacksState.host;
    const packs = v71RuntimePacksState.packs;

    if (!host || !packs.length) {
        content.innerHTML = `
            <div class="runtime-packs-empty">
                Runtime-pack information is unavailable.
                Use Refresh to try again.
            </div>
        `;
        return;
    }

    const installed = packs.filter(
        (pack) => pack.installed,
    );

    const compatible = packs.filter(
        (pack) => pack.compatible,
    );

    const recommended = packs.filter(
        (pack) => pack.recommended,
    );

    const optional = packs.filter(
        (pack) => pack.compatible && !pack.recommended,
    );

    const incompatible = packs.filter(
        (pack) => !pack.compatible,
    );

    byId("runtime-host-name").textContent = (
        `${v71RuntimeVendorLabel(host.vendors)} on `
        + `${v71RuntimePlatformLabel(host.host_platform)}`
    );

    byId("runtime-host-detail").textContent = (
        `${String(host.architecture || "unknown").toUpperCase()}`
        + ` · Docker ${host.docker_available ? "ready" : "unavailable"}`
        + ` · Detection: ${host.platform_source || "runtime"}`
    );

    byId("runtime-pack-installed-count").textContent = (
        String(installed.length)
    );

    byId("runtime-pack-storage").textContent = (
        installed.length
            ? formatBytes(
                installed.reduce(
                    (total, pack) => total + Number(
                        pack.installed_size_bytes || 0,
                    ),
                    0,
                ),
            )
            : "0 B"
    );

    byId("runtime-pack-compatible-count").textContent = (
        String(compatible.length)
    );

    const primary = byId(
        "runtime-packs-primary-action",
    );

    const recommendedPack = recommended[0];
    const recommendedTask = recommendedPack
        ? v71LatestTaskForPack(recommendedPack.pack_id)
        : null;

    if (!recommendedPack) {
        primary.innerHTML = `
            <button class="button secondary" type="button" disabled>
                No automatic recommendation
            </button>
        `;
    } else if (recommendedPack.installed) {
        primary.innerHTML = `
            <button class="button secondary" type="button" disabled>
                Recommended runtime ready
            </button>
        `;
    } else if (recommendedPack.installable) {
        primary.innerHTML = `
            <button
                class="button primary"
                data-runtime-pack-action="install"
                data-runtime-pack-id="${escapeHtml(recommendedPack.pack_id)}"
                type="button"
                ${v71RuntimeTaskIsActive(recommendedTask) ? "disabled" : ""}
            >
                ${
                    v71RuntimeTaskIsActive(recommendedTask)
                        ? "Installing recommended…"
                        : `Install ${escapeHtml(recommendedPack.display_name)}`
                }
            </button>
        `;
    } else {
        primary.innerHTML = `
            <button class="button secondary" type="button" disabled>
                Host prerequisite required
            </button>
        `;
    }

    const toggle = byId(
        "runtime-packs-toggle-incompatible",
    );

    toggle.textContent = v71RuntimePacksState.showIncompatible
        ? "Hide other systems"
        : `Show other systems (${incompatible.length})`;

    toggle.setAttribute(
        "aria-pressed",
        String(v71RuntimePacksState.showIncompatible),
    );

    content.innerHTML = [
        v71RuntimePackSection(
            "Recommended for this machine",
            "The smallest sensible default for the detected hardware and local-model workflow.",
            recommended,
            "recommended",
        ),
        v71RuntimePackSection(
            "Compatible optional packs",
            "Install these only when a model format or serving goal requires them.",
            optional,
        ),
        v71RuntimePacksState.showIncompatible
            ? v71RuntimePackSection(
                "Other hardware platforms",
                "Visible for planning and remote workers; unavailable packs cannot be installed on this host.",
                incompatible,
            )
            : incompatible.length
                ? `
                    <div class="runtime-pack-hidden-note">
                        ${incompatible.length} packs for other hardware platforms are hidden.
                        No incompatible image has been downloaded.
                    </div>
                `
                : "",
    ].join("");

    v71RenderRuntimeTaskStrip();
}

function v71ScheduleRuntimePackPoll() {
    if (v71RuntimePacksState.pollTimer !== null) {
        window.clearTimeout(
            v71RuntimePacksState.pollTimer,
        );
    }

    const active = v71RuntimePacksState.tasks.some(
        v71RuntimeTaskIsActive,
    );

    const delay = active
        ? 900
        : state.page === "runtime-packs"
            ? 12000
            : 30000;

    v71RuntimePacksState.pollTimer = window.setTimeout(
        () => {
            v71LoadRuntimePacks({
                silent: true,
            });
        },
        delay,
    );
}

async function v71LoadRuntimePacks({
    silent = false,
} = {}) {
    if (v71RuntimePacksState.loading) {
        return;
    }

    v71RuntimePacksState.loading = true;

    if (!silent) {
        v71RenderRuntimePacks();
    }

    const refresh = byId(
        "runtime-packs-refresh",
    );

    if (refresh) {
        refresh.disabled = true;
        refresh.textContent = "Refreshing…";
    }

    try {
        const [catalog, tasks] = await Promise.all([
            fetchJson(
                "/api/v1/runtime-packs",
                {},
                20000,
            ),
            fetchJson(
                "/api/v1/runtime-packs/tasks",
                {},
                20000,
            ),
        ]);

        v71RuntimePacksState.host = catalog.host || null;
        v71RuntimePacksState.packs = normalizeList(
            catalog,
            ["packs", "items", "data"],
        );
        v71RuntimePacksState.tasks = normalizeList(
            tasks,
            ["tasks", "items", "data"],
        ).sort(
            (left, right) => String(
                right.updated_at || "",
            ).localeCompare(
                String(left.updated_at || ""),
            ),
        );

        v71RuntimePacksState.loaded = true;
        v71RenderRuntimePacks();
    } catch (error) {
        console.error(
            "Runtime packs failed:",
            error,
        );

        if (!silent) {
            showToast(
                "Runtime packs unavailable",
                error.message,
                "error",
            );
        }

        v71RenderRuntimePacks();
    } finally {
        v71RuntimePacksState.loading = false;

        if (refresh) {
            refresh.disabled = false;
            refresh.textContent = "Refresh";
        }

        v71ScheduleRuntimePackPoll();
    }
}

async function v71RuntimePackAction(
    packId,
    action,
) {
    const pack = v71RuntimePacksState.packs.find(
        (item) => item.pack_id === packId,
    );

    if (!pack) {
        return;
    }

    const prompts = {
        install:
            `Install ${pack.display_name}?\n\n`
            + "Only this runtime image will be pulled. "
            + "No other accelerator stack will be installed.",
        update:
            `Update ${pack.display_name}?\n\n`
            + "The latest configured image will be pulled. "
            + "Existing model containers are not stopped.",
        remove:
            `Remove ${pack.display_name}?\n\n`
            + "Models, conversations, and control-plane data remain untouched. "
            + "Removal is blocked while a container uses the image.",
    };

    if (!window.confirm(prompts[action])) {
        return;
    }

    const method = action === "remove"
        ? "DELETE"
        : "POST";

    const endpoint = action === "remove"
        ? `/api/v1/runtime-packs/${encodeURIComponent(packId)}`
        : `/api/v1/runtime-packs/${encodeURIComponent(packId)}/${action}`;

    try {
        const task = await fetchJson(
            endpoint,
            { method },
            30000,
        );

        v71RuntimePacksState.tasks = [
            task,
            ...v71RuntimePacksState.tasks.filter(
                (item) => item.task_id !== task.task_id,
            ),
        ];

        v71RenderRuntimePacks();
        v71ScheduleRuntimePackPoll();

        showToast(
            "Runtime operation accepted",
            `${pack.display_name}: ${task.message}`,
        );
    } catch (error) {
        showToast(
            `${action} failed`,
            error.message,
            "error",
        );
    }
}

document.addEventListener(
    "click",
    (event) => {
        const actionButton = event.target.closest(
            "[data-runtime-pack-action]",
        );

        if (!actionButton) {
            return;
        }

        v71RuntimePackAction(
            actionButton.dataset.runtimePackId,
            actionButton.dataset.runtimePackAction,
        );
    },
);

byId("runtime-packs-refresh").addEventListener(
    "click",
    () => v71LoadRuntimePacks(),
);

byId("runtime-packs-toggle-incompatible")
    .addEventListener(
        "click",
        () => {
            v71RuntimePacksState.showIncompatible = (
                !v71RuntimePacksState.showIncompatible
            );

            v71RenderRuntimePacks();
        },
    );

const v71RuntimeNavButton = document.querySelector(
    '[data-page="runtime-packs"]',
);

v71RuntimeNavButton.addEventListener(
    "click",
    () => {
        v71LoadRuntimePacks({
            silent: v71RuntimePacksState.loaded,
        });
    },
);

byId("refresh-button").addEventListener(
    "click",
    () => {
        if (state.page === "runtime-packs") {
            v71LoadRuntimePacks({
                silent: true,
            });
        }
    },
);

window.addEventListener(
    "hashchange",
    () => {
        if (
            window.location.hash === "#runtime-packs"
        ) {
            v71LoadRuntimePacks({
                silent: v71RuntimePacksState.loaded,
            });
        }
    },
);

window.setTimeout(
    () => {
        if (
            window.location.hash === "#runtime-packs"
        ) {
            navigate("runtime-packs");
        }

        v71LoadRuntimePacks();
    },
    0,
);

/* RUNTIME_PACKS_V7_1_UI_CONTROLLER END */

/* RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER START */

const v72RuntimeState = {
    cache: new Map(),
    pending: null,
    task: null,
    bypassChat: false,
    bypassForm: false,
};

function v72EnsurePanels() {
    if (!byId("chat-runtime-recommendation")) {
        const panel = document.createElement("div");
        panel.id = "chat-runtime-recommendation";
        panel.hidden = true;

        const button = byId("chat-model-auto-launch");
        const actions = button?.parentElement;
        if (actions?.parentElement) {
            actions.parentElement.insertBefore(panel, actions);
        }
    }

    if (!byId("launch-runtime-recommendation")) {
        const panel = document.createElement("div");
        panel.id = "launch-runtime-recommendation";
        panel.className = "runtime-aware-launch-section";
        panel.hidden = true;

        const section = byId("launch-model")?.closest(".form-section");
        section?.insertAdjacentElement("afterend", panel);
    }
}

function v72Goal() {
    return (
        state.launch?.goal
        || document.querySelector("[data-goal].active")?.dataset.goal
        || "balanced"
    );
}

function v72Key(modelId, goal) {
    return `${modelId || ""}:${goal || "balanced"}`;
}

async function v72Recommend(modelId, goal, force = false) {
    if (!modelId) return null;

    const key = v72Key(modelId, goal);
    if (!force && v72RuntimeState.cache.has(key)) {
        return v72RuntimeState.cache.get(key);
    }

    const value = await fetchJson(
        "/api/v1/runtime-selection/recommend",
        {
            method: "POST",
            body: JSON.stringify({
                model_id: modelId,
                goal,
            }),
        },
        20000,
    );

    v72RuntimeState.cache.set(key, value);
    return value;
}

function v72Status(value) {
    return {
        ready: "Ready",
        install_required: "Install required",
        provider_adapter_required: "Provider staged",
        incompatible: "Incompatible",
        no_compatible_provider: "No provider",
        unknown_model_format: "Unknown format",
    }[value?.action] || "Unavailable";
}

function v72Description(value) {
    if (value?.ready) {
        return (
            `${String(value.model_format || "").toUpperCase()} · `
            + "Installed and launch-ready"
        );
    }
    if (value?.install_required) {
        return (
            "Separate confirmation required. "
            + "Nothing downloads automatically."
        );
    }
    return (
        value?.warning
        || value?.reasons?.at(-1)
        || "Runtime is not ready."
    );
}

function v72Markup(value) {
    if (!value) {
        return `
            <div class="runtime-recommendation-card">
                <span class="runtime-recommendation-symbol">RT</span>
                <span class="runtime-recommendation-copy">
                    <span>Runtime selection</span>
                    <strong>Checking requirements…</strong>
                    <small>Matching the model to this host.</small>
                </span>
                <span class="runtime-recommendation-status">Checking</span>
            </div>
        `;
    }

    const pack = value.pack;
    const className = (
        value.ready
            ? "ready"
            : value.install_required
                ? "install-required"
                : "blocked"
    );

    const task = v72RuntimeState.task;
    const installing = Boolean(
        task
        && task.pack_id === pack?.pack_id
        && ["queued", "pulling"].includes(
            String(task.status || "").toLowerCase(),
        )
    );

    const action = (
        value.install_required
        && pack?.installable
        && !installing
            ? `
                <button
                    class="button primary runtime-recommendation-action"
                    data-v72-install-pack="${escapeHtml(pack.pack_id)}"
                    type="button"
                >
                    Install ${escapeHtml(pack.display_name)}
                </button>
            `
            : `
                <span class="runtime-recommendation-status">
                    ${escapeHtml(installing ? "Installing" : v72Status(value))}
                </span>
            `
    );

    const progress = installing
        ? `
            <div class="runtime-recommendation-progress">
                <span style="--runtime-progress:${
                    Math.max(
                        0,
                        Math.min(
                            100,
                            Number(task.progress_percent || 0),
                        ),
                    )
                }%"></span>
            </div>
        `
        : "";

    return `
        <div class="runtime-recommendation-card ${className}">
            <span class="runtime-recommendation-symbol">
                ${escapeHtml(
                    String(pack?.backend || value.model_format || "RT")
                        .slice(0, 3)
                        .toUpperCase(),
                )}
            </span>
            <span class="runtime-recommendation-copy">
                <span>Selected runtime</span>
                <strong>
                    ${escapeHtml(pack?.display_name || "No compatible runtime")}
                </strong>
                <small>${escapeHtml(v72Description(value))}</small>
            </span>
            ${action}
            ${progress}
        </div>
    `;
}

function v72Render(targetId, value) {
    const target = byId(targetId);
    if (!target) return;
    target.hidden = false;
    target.innerHTML = v72Markup(value);
}

async function v72RefreshChat(force = false) {
    v72EnsurePanels();
    const modelId = v6UiState.selectedRegistryId;

    if (!modelId) {
        const target = byId("chat-runtime-recommendation");
        if (target) target.hidden = true;
        return null;
    }

    v72Render("chat-runtime-recommendation", null);
    try {
        const value = await v72Recommend(modelId, "balanced", force);
        if (modelId === v6UiState.selectedRegistryId) {
            v72Render("chat-runtime-recommendation", value);
        }
        return value;
    } catch (error) {
        showToast("Runtime check failed", error.message, "error");
        return null;
    }
}

async function v72RefreshLaunch(force = false) {
    v72EnsurePanels();
    const modelId = byId("launch-model")?.value;

    if (!modelId) {
        const target = byId("launch-runtime-recommendation");
        if (target) target.hidden = true;
        return null;
    }

    v72Render("launch-runtime-recommendation", null);
    try {
        const value = await v72Recommend(modelId, v72Goal(), force);
        if (modelId === byId("launch-model")?.value) {
            v72Render("launch-runtime-recommendation", value);
        }
        return value;
    } catch (error) {
        showToast("Runtime check failed", error.message, "error");
        return null;
    }
}

function v72Blocked(value) {
    if (value?.install_required) {
        return (
            `${value.pack?.display_name || "The required runtime"} `
            + "must be installed explicitly first."
        );
    }
    return value?.warning || "This launch provider is not ready yet.";
}

async function v72GateChat(event) {
    if (v72RuntimeState.bypassChat) {
        v72RuntimeState.bypassChat = false;
        return;
    }

    const modelId = v6UiState.selectedRegistryId;
    if (!modelId) return;

    event.preventDefault();
    event.stopImmediatePropagation();

    const value = await v72RefreshChat(true);
    if (value?.ready && value.launch_supported) {
        v72RuntimeState.bypassChat = true;
        byId("chat-model-auto-launch").click();
        return;
    }

    v72RuntimeState.pending = {type: "chat", modelId};
    showToast(
        value?.install_required
            ? "Runtime installation required"
            : "Launch provider unavailable",
        v72Blocked(value),
        value?.install_required ? "warning" : "error",
    );
}

async function v72GateForm(event) {
    if (v72RuntimeState.bypassForm) {
        v72RuntimeState.bypassForm = false;
        return;
    }

    const modelId = byId("launch-model")?.value;
    if (!modelId) return;

    event.preventDefault();
    event.stopImmediatePropagation();

    const value = await v72RefreshLaunch(true);
    if (value?.ready && value.launch_supported) {
        v72RuntimeState.bypassForm = true;
        byId("launch-form").requestSubmit();
        return;
    }

    v72RuntimeState.pending = {type: "launch", modelId};
    showToast(
        value?.install_required
            ? "Runtime installation required"
            : "Launch provider unavailable",
        v72Blocked(value),
        value?.install_required ? "warning" : "error",
    );
}

async function v72Install(packId) {
    const accepted = window.confirm(
        `Install ${packId}?\n\n`
        + "Only this isolated runtime pack will be pulled. "
        + "No other accelerator stack will be installed.",
    );
    if (!accepted) return;

    try {
        let task = await fetchJson(
            `/api/v1/runtime-packs/${encodeURIComponent(packId)}/install`,
            {method: "POST", body: JSON.stringify({})},
            20000,
        );

        v72RuntimeState.task = task;
        showToast(
            "Runtime installation started",
            "The selected isolated runtime image is being pulled.",
        );

        while (true) {
            task = await fetchJson(
                `/api/v1/runtime-packs/tasks/${
                    encodeURIComponent(task.task_id)
                }`,
                {},
                20000,
            );
            v72RuntimeState.task = task;

            await v72RefreshChat(true);
            await v72RefreshLaunch(true);

            const status = String(task.status || "").toLowerCase();
            if (["completed", "error", "cancelled", "interrupted"].includes(status)) {
                break;
            }

            await new Promise(
                (resolve) => window.setTimeout(resolve, 850),
            );
        }

        if (String(task.status).toLowerCase() !== "completed") {
            throw new Error(
                task.error || task.message || "Runtime installation failed.",
            );
        }

        v72RuntimeState.cache.clear();
        v72RuntimeState.task = null;

        const chatValue = await v72RefreshChat(true);
        const launchValue = await v72RefreshLaunch(true);

        showToast("Runtime ready", `${packId} was installed successfully.`);

        const pending = v72RuntimeState.pending;
        v72RuntimeState.pending = null;

        if (
            pending?.type === "chat"
            && pending.modelId === v6UiState.selectedRegistryId
            && chatValue?.ready
        ) {
            v72RuntimeState.bypassChat = true;
            byId("chat-model-auto-launch").click();
        }

        if (
            pending?.type === "launch"
            && pending.modelId === byId("launch-model")?.value
            && launchValue?.ready
        ) {
            v72RuntimeState.bypassForm = true;
            byId("launch-form").requestSubmit();
        }
    } catch (error) {
        v72RuntimeState.task = null;
        showToast("Runtime installation failed", error.message, "error");
        await v72RefreshChat(true);
        await v72RefreshLaunch(true);
    }
}

const v72ModelRenderBase = v6RenderModelCommand;
v6RenderModelCommand = function v6RenderModelCommandV72() {
    v72ModelRenderBase();
    window.setTimeout(() => v72RefreshChat(), 0);
};

const v72LaunchRenderBase = renderLaunchControls;
renderLaunchControls = function renderLaunchControlsV72() {
    v72LaunchRenderBase();
    window.setTimeout(() => v72RefreshLaunch(), 0);
};

document.addEventListener("click", (event) => {
    if (event.target.closest("[data-v6-registry-model]")) {
        window.setTimeout(() => v72RefreshChat(), 0);
    }

    const install = event.target.closest("[data-v72-install-pack]");
    if (install) {
        event.preventDefault();
        event.stopPropagation();
        v72Install(install.dataset.v72InstallPack);
    }
});

byId("chat-model-auto-launch")
    .addEventListener("click", v72GateChat, true);

byId("launch-form")
    .addEventListener("submit", v72GateForm, true);

byId("launch-model")
    .addEventListener("change", () => v72RefreshLaunch(true));

document.querySelectorAll("[data-goal]").forEach(
    (button) => button.addEventListener(
        "click",
        () => window.setTimeout(() => v72RefreshLaunch(true), 0),
    ),
);

window.setTimeout(() => {
    v72EnsurePanels();
    v72RefreshChat();
    v72RefreshLaunch();
}, 0);

/* RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER END */

/* GUIDED_SETUP_V7_3_CONTROLLER START */

const v73GuidedState = {
    runtimeCatalog: null,
    loadingRuntime: false,
    redirectedOnce: false,
    pollTimer: null,
};

function v73AvailableModels() {
    return state.models.filter(
        (model) => String(
            model?.status || "",
        ).toLowerCase() === "available",
    );
}

function v73RecommendedRuntime() {
    const packs = (
        v73GuidedState.runtimeCatalog?.packs
        || []
    );

    return (
        packs.find(
            (pack) => pack.recommended && pack.compatible,
        )
        || packs.find(
            (pack) => pack.recommended,
        )
        || null
    );
}

function v73RuntimeTask(packId) {
    if (
        typeof v71RuntimePacksState === "undefined"
        || !packId
    ) {
        return null;
    }

    return (
        (v71RuntimePacksState.tasks || [])
            .find(
                (task) => (
                    task.pack_id === packId
                    && [
                        "queued",
                        "pulling",
                        "removing",
                    ].includes(
                        String(task.status || "")
                            .toLowerCase(),
                    )
                ),
            )
        || null
    );
}

function v73RuntimeIsReady(pack) {
    if (!pack || !pack.compatible) {
        return false;
    }

    if (pack.installed) {
        return true;
    }

    return (
        pack.install_mode === "native_worker"
        && [
            "ready",
            "running",
        ].includes(
            String(pack.status || "")
                .toLowerCase(),
        )
    );
}

function v73InventorySummary() {
    if (!state.loaded.inventory) {
        return "Hardware check pending";
    }

    const devices = state.inventory || [];
    if (!devices.length) {
        const vendors = (
            v73GuidedState.runtimeCatalog?.host?.vendors
            || []
        );

        return vendors.length
            ? `${vendors.map(
                (vendor) => String(vendor).toUpperCase(),
            ).join(" + ")} host detected`
            : "CPU host detected";
    }

    const totalMb = devices.reduce(
        (sum, device) => (
            sum + Number(device.total_vram_mb || 0)
        ),
        0,
    );

    const memory = totalMb > 0
        ? ` · ${(totalMb / 1024).toFixed(
            Number.isInteger(totalMb / 1024) ? 0 : 1,
        )} GiB VRAM`
        : "";

    return `${devices.length} GPU${
        devices.length === 1 ? "" : "s"
    }${memory}`;
}

function v73Snapshot() {
    const host = v73GuidedState.runtimeCatalog?.host || null;
    const runtime = v73RecommendedRuntime();
    const runtimeReady = v73RuntimeIsReady(runtime);
    const availableModels = v73AvailableModels();
    const modelReady = availableModels.length > 0;
    const runningCount = state.chatModels.length;
    const chatReady = runningCount > 0;

    const hardwareKnown = Boolean(
        host
        && (
            host.operating_system
            || host.host_platform
            || (host.vendors || []).length
        ),
    );

    const offline = state.connection === "offline";

    return {
        host,
        runtime,
        runtimeReady,
        availableModels,
        modelReady,
        runningCount,
        chatReady,
        hardwareKnown,
        offline,
        ready: (
            !offline
            && hardwareKnown
            && runtimeReady
            && modelReady
        ),
    };
}

function v73StepMarkup({
    title,
    detail,
    complete,
    current,
}) {
    const stateClass = complete
        ? "complete"
        : current
            ? "current"
            : "pending";

    return `
        <div class="guided-step ${stateClass}">
            <span class="guided-step-status">
                ${complete ? "✓" : current ? "•" : ""}
            </span>
            <span class="guided-step-copy">
                <strong>${escapeHtml(title)}</strong>
                <small>${escapeHtml(detail)}</small>
            </span>
        </div>
    `;
}

function v73ActionMarkup(snapshot) {
    if (snapshot.offline) {
        return `
            <button
                class="button primary"
                data-v73-action="retry"
                type="button"
            >
                Check again
            </button>
        `;
    }

    const runtime = snapshot.runtime;
    const task = v73RuntimeTask(runtime?.pack_id);

    if (!snapshot.runtimeReady) {
        if (task) {
            return `
                <button class="button primary" type="button" disabled>
                    Installing runtime…
                </button>
                <button
                    class="button secondary"
                    data-v73-action="open-runtimes"
                    type="button"
                >
                    View progress
                </button>
            `;
        }

        if (
            runtime?.compatible
            && runtime?.installable
            && runtime?.install_mode === "docker_image"
        ) {
            return `
                <button
                    class="button primary"
                    data-v73-action="install-runtime"
                    data-v73-pack-id="${escapeHtml(runtime.pack_id)}"
                    type="button"
                >
                    Install recommended runtime
                </button>
                <button
                    class="button secondary"
                    data-v73-action="open-runtimes"
                    type="button"
                >
                    Runtime details
                </button>
            `;
        }

        return `
            <button
                class="button primary"
                data-v73-action="open-runtimes"
                type="button"
            >
                Review runtime options
            </button>
        `;
    }

    if (!snapshot.modelReady) {
        return `
            <button
                class="button primary"
                data-v73-action="download-model"
                type="button"
            >
                Download a model
            </button>
            <button
                class="button secondary"
                data-v73-action="scan-models"
                type="button"
            >
                Scan folders
            </button>
        `;
    }

    if (snapshot.chatReady) {
        return `
            <button
                class="button primary"
                data-v73-action="open-chat"
                type="button"
            >
                Open Chat
            </button>
        `;
    }

    return `
        <button
            class="button primary"
            data-v73-action="choose-model"
            type="button"
        >
            Choose a model
        </button>
        <button
            class="button secondary"
            data-v73-action="download-model"
            type="button"
        >
            Add another model
        </button>
    `;
}

function v73Title(snapshot) {
    if (snapshot.offline) {
        return "Control plane needs attention";
    }

    if (!snapshot.hardwareKnown) {
        return "Checking this machine";
    }

    if (!snapshot.runtimeReady) {
        return "One runtime away from ready";
    }

    if (!snapshot.modelReady) {
        return "Add your first local model";
    }

    if (snapshot.chatReady) {
        return "Your system is ready";
    }

    return "Ready to launch a model";
}

function v73Description(snapshot) {
    if (snapshot.offline) {
        return (
            "The local control plane could not be reached. "
            + "Retry the health and hardware checks before changing anything."
        );
    }

    if (!snapshot.runtimeReady) {
        const runtimeName = snapshot.runtime?.display_name;
        return runtimeName
            ? `${runtimeName} is the recommended engine for this host. `
                + "Installation stays explicit and isolated."
            : "Choose a compatible inference runtime for this host.";
    }

    if (!snapshot.modelReady) {
        return (
            "The inference engine is ready. Download a GGUF model "
            + "or scan folders you already use."
        );
    }

    if (snapshot.chatReady) {
        return (
            `${snapshot.runningCount} model${
                snapshot.runningCount === 1 ? " is" : "s are"
            } serving now. Everything required for local chat is available.`
        );
    }

    return (
        `${snapshot.availableModels.length} local model${
            snapshot.availableModels.length === 1 ? " is" : "s are"
        } ready. Pick one and the planner will handle the launch details.`
    );
}

function v73PanelClass(snapshot) {
    if (snapshot.offline) {
        return "error";
    }

    if (snapshot.ready) {
        return "ready";
    }

    return "attention";
}

function v73RenderGuidedSetup() {
    const panel = byId("guided-setup-panel");
    if (!panel) return;

    if (!v73GuidedState.runtimeCatalog) {
        panel.className = "guided-setup-panel checking";
        panel.innerHTML = `
            <div class="guided-setup-loading">
                <span aria-hidden="true"></span>
                Checking system readiness…
            </div>
        `;
        return;
    }

    const snapshot = v73Snapshot();
    const runtime = snapshot.runtime;
    const task = v73RuntimeTask(runtime?.pack_id);

    const runtimeDetail = runtime
        ? `${runtime.display_name} · ${
            snapshot.runtimeReady
                ? "Ready"
                : task
                    ? "Installing"
                    : runtime.compatible
                        ? "Not installed"
                        : "Unavailable"
        }`
        : "No recommendation yet";

    const modelDetail = snapshot.modelReady
        ? `${snapshot.availableModels.length} local model${
            snapshot.availableModels.length === 1 ? "" : "s"
        }`
        : "No local model yet";

    const chatDetail = snapshot.chatReady
        ? `${snapshot.runningCount} serving`
        : snapshot.modelReady
            ? "Ready to launch"
            : "Waiting for a model";

    const steps = [
        {
            title: "Hardware",
            detail: v73InventorySummary(),
            complete: snapshot.hardwareKnown,
            current: !snapshot.hardwareKnown,
        },
        {
            title: "Runtime",
            detail: runtimeDetail,
            complete: snapshot.runtimeReady,
            current: (
                snapshot.hardwareKnown
                && !snapshot.runtimeReady
            ),
        },
        {
            title: "Model",
            detail: modelDetail,
            complete: snapshot.modelReady,
            current: (
                snapshot.runtimeReady
                && !snapshot.modelReady
            ),
        },
        {
            title: "Chat",
            detail: chatDetail,
            complete: snapshot.chatReady,
            current: (
                snapshot.runtimeReady
                && snapshot.modelReady
                && !snapshot.chatReady
            ),
        },
    ];

    const progress = task
        ? `
            <div class="guided-setup-runtime-progress">
                <span style="--guided-progress:${Math.max(
                    0,
                    Math.min(
                        100,
                        Number(task.progress_percent || 0),
                    ),
                )}%"></span>
            </div>
        `
        : "";

    panel.className = (
        `guided-setup-panel ${v73PanelClass(snapshot)}`
    );

    panel.innerHTML = `
        <div class="guided-setup-main">
            <div class="guided-setup-mark" aria-hidden="true">
                ${snapshot.ready ? "✓" : "MG"}
            </div>

            <div class="guided-setup-copy">
                <span>${
                    snapshot.ready
                        ? "Local inference"
                        : "Guided setup"
                }</span>
                <h2>${escapeHtml(v73Title(snapshot))}</h2>
                <p>${escapeHtml(v73Description(snapshot))}</p>
            </div>

            <div class="guided-setup-actions">
                ${v73ActionMarkup(snapshot)}
            </div>
        </div>

        ${progress}

        <div class="guided-setup-steps">
            ${steps.map(v73StepMarkup).join("")}
        </div>
    `;

    v73MaybeGuideFirstRun(snapshot);
    v73ScheduleRuntimePoll(snapshot);
}

async function v73LoadRuntimeCatalog({
    force = false,
} = {}) {
    if (v73GuidedState.loadingRuntime) {
        return;
    }

    v73GuidedState.loadingRuntime = true;

    try {
        if (
            !force
            && typeof v71RuntimePacksState !== "undefined"
            && v71RuntimePacksState.loaded
        ) {
            v73GuidedState.runtimeCatalog = {
                host: v71RuntimePacksState.host,
                packs: v71RuntimePacksState.packs,
            };
        } else {
            const catalog = await fetchJson(
                "/api/v1/runtime-packs",
                {},
                20000,
            );

            v73GuidedState.runtimeCatalog = {
                host: catalog.host || null,
                packs: normalizeList(
                    catalog,
                    ["packs", "items", "data"],
                ),
            };
        }
    } catch (error) {
        console.error(
            "Guided setup runtime check failed:",
            error,
        );

        if (!v73GuidedState.runtimeCatalog) {
            v73GuidedState.runtimeCatalog = {
                host: null,
                packs: [],
            };
        }
    } finally {
        v73GuidedState.loadingRuntime = false;
        v73RenderGuidedSetup();
    }
}

function v73MaybeGuideFirstRun(snapshot) {
    if (
        v73GuidedState.redirectedOnce
        || snapshot.offline
        || (
            snapshot.runtimeReady
            && snapshot.modelReady
        )
    ) {
        return;
    }

    v73GuidedState.redirectedOnce = true;

    if (state.page === "chat") {
        navigate("dashboard");
    }
}

function v73ScheduleRuntimePoll(snapshot) {
    window.clearTimeout(v73GuidedState.pollTimer);
    v73GuidedState.pollTimer = null;

    const task = v73RuntimeTask(
        snapshot.runtime?.pack_id,
    );

    if (!task) {
        return;
    }

    v73GuidedState.pollTimer = window.setTimeout(
        async () => {
            try {
                if (
                    typeof v71LoadRuntimePacks === "function"
                ) {
                    await v71LoadRuntimePacks({
                        silent: true,
                    });
                }
            } finally {
                await v73LoadRuntimeCatalog({
                    force: true,
                });
            }
        },
        1300,
    );
}

async function v73InstallRecommended(packId) {
    if (
        typeof v71RuntimePackAction !== "function"
    ) {
        navigate("runtime-packs");
        return;
    }

    await v71RuntimePackAction(
        packId,
        "install",
    );

    if (
        typeof v71LoadRuntimePacks === "function"
    ) {
        await v71LoadRuntimePacks({
            silent: true,
        });
    }

    await v73LoadRuntimeCatalog({
        force: true,
    });
}

async function v73ScanModels() {
    if (typeof scanModels !== "function") {
        navigate("models");
        return;
    }

    await scanModels();
    v73RenderGuidedSetup();
}

function v73OpenHub() {
    if (typeof v62OpenHub === "function") {
        v62OpenHub();
        return;
    }

    const button = byId("huggingface-button");
    if (button) {
        button.click();
        return;
    }

    navigate("models");
}

async function v73HandleAction(button) {
    const action = button.dataset.v73Action;

    if (action === "retry") {
        await loadData();
        await v73LoadRuntimeCatalog({
            force: true,
        });
        return;
    }

    if (action === "open-runtimes") {
        navigate("runtime-packs");
        return;
    }

    if (action === "install-runtime") {
        await v73InstallRecommended(
            button.dataset.v73PackId,
        );
        return;
    }

    if (action === "download-model") {
        v73OpenHub();
        return;
    }

    if (action === "scan-models") {
        await v73ScanModels();
        return;
    }

    if (action === "choose-model") {
        navigate("models");
        return;
    }

    if (action === "open-chat") {
        navigate("chat");
    }
}

const v73RenderDashboardBase = renderDashboard;
renderDashboard = function renderDashboardV73() {
    v73RenderDashboardBase();
    v73RenderGuidedSetup();
};

document.addEventListener(
    "click",
    (event) => {
        const button = event.target.closest(
            "[data-v73-action]",
        );

        if (!button) {
            return;
        }

        event.preventDefault();
        event.stopPropagation();

        v73HandleAction(button).catch(
            (error) => {
                showToast(
                    "Setup action failed",
                    error.message,
                    "error",
                );
            },
        );
    },
);

byId("refresh-button").addEventListener(
    "click",
    () => {
        window.setTimeout(
            () => v73LoadRuntimeCatalog({
                force: true,
            }),
            0,
        );
    },
);

window.setTimeout(
    async () => {
        await v73LoadRuntimeCatalog();
        v73RenderGuidedSetup();
    },
    0,
);

/* GUIDED_SETUP_V7_3_CONTROLLER END */

/* MODEL_DISCOVERY_V7_4_CONTROLLER START */

const v74DiscoveryState = {
    overview: null,
    open: false,
    scanning: false,
};

function v74EnsureDiscoveryUi() {
    const scan = byId(
        "scan-models-button",
    );

    if (
        scan
        && !byId(
            "model-sources-button",
        )
    ) {
        const button = document.createElement(
            "button",
        );

        button.id = (
            "model-sources-button"
        );

        button.className = (
            "button secondary"
        );

        button.type = "button";
        button.textContent = (
            "Model sources"
        );

        scan.parentElement.insertBefore(
            button,
            scan,
        );
    }

    const modelList = byId(
        "model-list",
    );

    if (
        modelList
        && !byId(
            "model-discovery-summary",
        )
    ) {
        const summary = (
            document.createElement(
                "div",
            )
        );

        summary.id = (
            "model-discovery-summary"
        );

        summary.className = (
            "model-discovery-summary"
        );

        modelList.parentElement.insertBefore(
            summary,
            modelList,
        );
    }

    if (
        !byId(
            "model-source-overlay",
        )
    ) {
        const overlay = (
            document.createElement(
                "div",
            )
        );

        overlay.id = (
            "model-source-overlay"
        );

        overlay.className = (
            "model-source-overlay"
        );

        overlay.hidden = true;

        overlay.innerHTML = `
            <section
                class="model-source-dialog"
                role="dialog"
                aria-modal="true"
                aria-labelledby="model-source-title"
            >
                <header
                    class="model-source-dialog-header"
                >
                    <div>
                        <span>
                            Local discovery
                        </span>

                        <h2 id="model-source-title">
                            Model sources
                        </h2>
                    </div>

                    <button
                        id="model-source-close"
                        class="icon-button"
                        type="button"
                        aria-label="Close model sources"
                    >
                        ×
                    </button>
                </header>

                <div
                    id="model-source-dialog-body"
                    class="model-source-dialog-body"
                ></div>

                <footer class="model-source-footer">
                    <small>
                        Read-only model folders only.
                        Nothing is moved or copied.
                    </small>

                    <button
                        id="model-source-scan-all"
                        class="button primary"
                        type="button"
                    >
                        Scan all sources
                    </button>
                </footer>
            </section>
        `;

        document.body.appendChild(
            overlay,
        );
    }
}

function v74SourceOriginLabel(
    origin,
) {
    const labels = {
        configured: "Configured",
        downloads: "MGAI",
        detected: "Detected",
        custom: "Custom",
    };

    return labels[origin]
        || String(origin || "Source");
}

function v74SourceMarkup(
    source,
) {
    return `
        <article class="model-source-item">
            <span class="model-source-icon">
                ${
                    source.exists
                        ? "DIR"
                        : "!"
                }
            </span>

            <div class="model-source-copy">
                <strong>
                    ${escapeHtml(
                        source.label,
                    )}
                </strong>

                <small
                    title="${escapeHtml(
                        source.path,
                    )}"
                >
                    ${escapeHtml(
                        source.path,
                    )}
                    ${
                        source.exists
                            ? ""
                            : " · unavailable"
                    }
                </small>
            </div>

            <span class="model-source-origin">
                ${escapeHtml(
                    v74SourceOriginLabel(
                        source.origin,
                    ),
                )}
            </span>

            ${
                source.removable
                    ? `
                        <button
                            class="text-button"
                            data-v74-remove-source="${escapeHtml(
                                source.source_id,
                            )}"
                            type="button"
                        >
                            Remove
                        </button>
                    `
                    : ""
            }
        </article>
    `;
}

function v74RenderDiscovery() {
    v74EnsureDiscoveryUi();

    const overview = (
        v74DiscoveryState.overview
    );

    const summary = byId(
        "model-discovery-summary",
    );

    if (summary) {
        if (!overview) {
            summary.innerHTML = (
                "Checking local model sources…"
            );
        } else {
            const registered = (
                state.models.filter(
                    (model) =>
                        String(
                            model.status
                            || ""
                        ).toLowerCase()
                        === "available",
                ).length
            );

            summary.innerHTML = `
                <strong>
                    ${registered}
                    runnable model${
                        registered === 1
                            ? ""
                            : "s"
                    }
                </strong>

                <span
                    class="model-discovery-summary-dot"
                ></span>

                ${
                    overview.sources.length
                } source${
                    overview.sources.length
                    === 1
                        ? ""
                        : "s"
                }

                <span
                    class="model-discovery-summary-dot"
                ></span>

                ${
                    overview.auxiliary_files
                    + overview.metadata_files
                    + overview.partial_files
                } auxiliary/temporary
                file${
                    (
                        overview.auxiliary_files
                        + overview.metadata_files
                        + overview.partial_files
                    ) === 1
                        ? ""
                        : "s"
                } ignored
            `;
        }
    }

    if (
        !v74DiscoveryState.open
        || !overview
    ) {
        return;
    }

    const target = byId(
        "model-source-dialog-body",
    );

    target.innerHTML = `
        <div class="model-source-stats">
            <div class="model-source-stat">
                <span>Runnable GGUF</span>
                <strong>
                    ${overview.standalone_files}
                </strong>
            </div>

            <div class="model-source-stat">
                <span>Sources</span>
                <strong>
                    ${overview.sources.length}
                </strong>
            </div>

            <div class="model-source-stat">
                <span>Auxiliary ignored</span>
                <strong>
                    ${
                        overview.auxiliary_files
                        + overview.metadata_files
                    }
                </strong>
            </div>

            <div class="model-source-stat">
                <span>Transformers staged</span>
                <strong>
                    ${overview.transformers_files}
                </strong>
            </div>
        </div>

        <div class="model-source-list">
            ${
                overview.sources.length
                    ? overview.sources.map(
                        v74SourceMarkup,
                    ).join("")
                    : `
                        <div class="empty-state">
                            No model sources detected.
                        </div>
                    `
            }
        </div>

        <form
            id="model-source-add-form"
            class="model-source-add"
        >
            <input
                id="model-source-path"
                type="text"
                placeholder="/mnt/g/My Models"
                autocomplete="off"
                spellcheck="false"
            >

            <button
                class="button secondary"
                type="submit"
            >
                Add folder
            </button>
        </form>
    `;
}

async function v74LoadSources({
    silent = false,
} = {}) {
    try {
        v74DiscoveryState.overview = (
            await fetchJson(
                "/api/v1/model-discovery/sources",
                {},
                30000,
            )
        );

        v74RenderDiscovery();
    } catch (error) {
        if (!silent) {
            showToast(
                "Model sources unavailable",
                error.message,
                "error",
            );
        }
    }
}

function v74OpenSources() {
    v74EnsureDiscoveryUi();

    v74DiscoveryState.open = true;

    byId(
        "model-source-overlay",
    ).hidden = false;

    v74LoadSources();
}

function v74CloseSources() {
    v74DiscoveryState.open = false;

    byId(
        "model-source-overlay",
    ).hidden = true;
}

async function v74ScanAll() {
    if (v74DiscoveryState.scanning) {
        return;
    }

    v74DiscoveryState.scanning = true;

    const scanButtons = [
        byId("scan-models-button"),
        byId("model-source-scan-all"),
    ].filter(Boolean);

    for (const button of scanButtons) {
        button.disabled = true;
    }

    const originalText = (
        byId("scan-models-button")
            ?.textContent
    );

    if (byId("scan-models-button")) {
        byId(
            "scan-models-button",
        ).textContent = (
            "Scanning…"
        );
    }

    try {
        const result = await fetchJson(
            "/api/v1/model-discovery/scan",
            {
                method: "POST",
                body: JSON.stringify({}),
            },
            120000,
        );

        await loadData({
            silent: true,
        });

        if (
            typeof v6RenderModelCommand
            === "function"
        ) {
            v6RenderModelCommand();
        }

        if (
            typeof renderModels
            === "function"
        ) {
            renderModels();
        }

        if (
            typeof v73RenderGuidedSetup
            === "function"
        ) {
            v73RenderGuidedSetup();
        }

        await v74LoadSources({
            silent: true,
        });

        showToast(
            "Model discovery complete",
            `${result.registry_after} runnable `
            + `model${
                result.registry_after === 1
                    ? ""
                    : "s"
            } registered · `
            + `${result.auxiliary_ignored
                + result.metadata_ignored
                + result.partial_ignored}`
            + " auxiliary/temporary files ignored.",
        );

        if (
            result.errors
            && result.errors.length
        ) {
            console.warn(
                "Model discovery scan warnings:",
                result.errors,
            );
        }

        return result;
    } catch (error) {
        showToast(
            "Model discovery failed",
            error.message,
            "error",
        );

        throw error;
    } finally {
        v74DiscoveryState.scanning = false;

        for (const button of scanButtons) {
            button.disabled = false;
        }

        if (
            byId("scan-models-button")
            && originalText
        ) {
            byId(
                "scan-models-button",
            ).textContent = (
                originalText
            );
        }
    }
}

async function v74AddSource(
    event,
) {
    event.preventDefault();

    const input = byId(
        "model-source-path",
    );

    const path = String(
        input?.value || "",
    ).trim();

    if (!path) {
        return;
    }

    try {
        await fetchJson(
            "/api/v1/model-discovery/sources",
            {
                method: "POST",
                body: JSON.stringify({
                    path,
                }),
            },
            30000,
        );

        input.value = "";

        await v74LoadSources();

        showToast(
            "Model folder added",
            "The folder will be included in "
            + "future model discovery scans.",
        );
    } catch (error) {
        showToast(
            "Could not add model folder",
            error.message,
            "error",
        );
    }
}

async function v74RemoveSource(
    sourceId,
) {
    try {
        await fetchJson(
            `/api/v1/model-discovery/sources/${
                encodeURIComponent(
                    sourceId,
                )
            }`,
            {
                method: "DELETE",
            },
            30000,
        );

        await v74LoadSources();

        showToast(
            "Model folder removed",
            "Existing registered models are "
            + "not deleted automatically.",
        );
    } catch (error) {
        showToast(
            "Could not remove model folder",
            error.message,
            "error",
        );
    }
}

/*
 * Guided Setup already calls scanModels(). Redirect that
 * high-level action into the new multi-source scanner.
 */
scanModels = async function
scanModelsV74() {
    return v74ScanAll();
};

document.addEventListener(
    "click",
    (event) => {
        if (
            event.target.closest(
                "#model-sources-button",
            )
        ) {
            event.preventDefault();
            v74OpenSources();
            return;
        }

        if (
            event.target.closest(
                "#model-source-close",
            )
        ) {
            event.preventDefault();
            v74CloseSources();
            return;
        }

        if (
            event.target
            === byId(
                "model-source-overlay",
            )
        ) {
            v74CloseSources();
            return;
        }

        if (
            event.target.closest(
                "#model-source-scan-all",
            )
        ) {
            event.preventDefault();

            v74ScanAll().catch(
                () => {},
            );

            return;
        }

        const remove = (
            event.target.closest(
                "[data-v74-remove-source]",
            )
        );

        if (remove) {
            event.preventDefault();

            v74RemoveSource(
                remove.dataset
                    .v74RemoveSource,
            );
        }
    },
);

/*
 * Capture the old Scan folders button before its legacy
 * listener. This prevents a duplicate narrow registry scan.
 */
byId("scan-models-button")
    .addEventListener(
        "click",
        (event) => {
            event.preventDefault();
            event.stopImmediatePropagation();

            v74ScanAll().catch(
                () => {},
            );
        },
        true,
    );

document.addEventListener(
    "submit",
    (event) => {
        if (
            event.target?.id
            === "model-source-add-form"
        ) {
            v74AddSource(
                event
            );
        }
    },
);

const v74RenderModelsBase = (
    renderModels
);

renderModels = function
renderModelsV74() {
    v74RenderModelsBase();
    v74RenderDiscovery();
};

window.setTimeout(
    async () => {
        v74EnsureDiscoveryUi();
        await v74LoadSources({
            silent: true,
        });
        v74RenderDiscovery();
    },
    0,
);

/* MODEL_DISCOVERY_V7_4_CONTROLLER END */

/* CHAT_EXPERIENCE_V7_4_1_CONTROLLER START */

const v741ChatExperience = {
    phase: "idle",
    modelName: "",
    detail: "",
    hideTimer: null,

    followLatest: true,
    lastScrollTop: 0,
    programmaticScroll: false,
    wasGenerating: false,
};

function v741EnsureChatUi() {
    const messages = byId(
        "chat-messages",
    );

    if (!messages) {
        return;
    }

    if (
        !byId(
            "chat-lifecycle-status",
        )
    ) {
        const status = (
            document.createElement(
                "div",
            )
        );

        status.id = (
            "chat-lifecycle-status"
        );

        status.className = (
            "chat-lifecycle-status"
        );

        status.hidden = true;

        messages.parentElement.insertBefore(
            status,
            messages,
        );
    }

    if (
        !byId(
            "chat-latest-button",
        )
    ) {
        const button = (
            document.createElement(
                "button",
            )
        );

        button.id = (
            "chat-latest-button"
        );

        button.className = (
            "chat-latest-button"
        );

        button.type = "button";
        button.hidden = true;

        button.innerHTML = `
            <span aria-hidden="true">↓</span>
            Latest
        `;

        /*
         * Put the control beside the scroll surface rather
         * than inside it, so message rerenders cannot destroy it.
         */
        messages.parentElement.appendChild(
            button,
        );
    }
}

function v741PendingModel() {
    const registryId = (
        state.chat?.pendingRegistryId
        || (
            typeof v6UiState !== "undefined"
                ? v6UiState.selectedRegistryId
                : ""
        )
        || ""
    );

    const registry = (
        state.models.find(
            (model) =>
                model.model_id
                === registryId,
        )
    );

    if (registry) {
        return (
            registry.name
            || registry.file_name
            || "Selected model"
        );
    }

    const active = (
        typeof activeChatModel
        === "function"
            ? activeChatModel()
            : null
    );

    return (
        active?.mgai?.model_name
        || active?.id
        || "Model"
    );
}

function v741PhasePresentation(
    phase,
    modelName,
    detail,
) {
    const model = (
        modelName
        || v741PendingModel()
    );

    const values = {
        planning: {
            title:
                `Preparing ${model}`,
            detail:
                detail
                || "Selecting the runtime, GPUs, and balanced launch plan.",
            label:
                "Planning",
        },

        loading: {
            title:
                `Loading ${model}`,
            detail:
                detail
                || "Runtime started. Waiting for the model server to become ready.",
            label:
                "Loading model",
        },

        preparing: {
            title:
                "Preparing inference",
            detail:
                detail
                || `${model} is ready. Waiting for the first generated token.`,
            label:
                "Starting",
        },

        generating: {
            title:
                "Generating response",
            detail:
                detail
                || "Scroll anywhere while generation continues. Auto-follow resumes at the bottom.",
            label:
                "Generating",
        },

        ready: {
            title:
                `${model} is ready`,
            detail:
                detail
                || "Model loading finished and Chat is ready.",
            label:
                "Ready",
        },

        error: {
            title:
                `Could not load ${model}`,
            detail:
                detail
                || "Open runtime details for the underlying error.",
            label:
                "Error",
        },
    };

    return values[phase] || null;
}

function v741RenderLifecycle() {
    v741EnsureChatUi();

    const target = byId(
        "chat-lifecycle-status",
    );

    if (!target) {
        return;
    }

    const presentation = (
        v741PhasePresentation(
            v741ChatExperience.phase,
            v741ChatExperience.modelName,
            v741ChatExperience.detail,
        )
    );

    if (!presentation) {
        target.hidden = true;
        target.innerHTML = "";
        target.className = (
            "chat-lifecycle-status"
        );

        return;
    }

    target.hidden = false;

    target.className = [
        "chat-lifecycle-status",
        v741ChatExperience.phase,
    ].join(" ");

    target.innerHTML = `
        <span
            class="chat-lifecycle-indicator"
            aria-hidden="true"
        ></span>

        <span class="chat-lifecycle-copy">
            <strong>
                ${escapeHtml(
                    presentation.title,
                )}
            </strong>

            <small>
                ${escapeHtml(
                    presentation.detail,
                )}
            </small>
        </span>

        <span class="chat-lifecycle-phase">
            ${escapeHtml(
                presentation.label,
            )}
        </span>
    `;
}

function v741SetLifecycle(
    phase,
    {
        modelName = "",
        detail = "",
        autoHideMs = 0,
    } = {},
) {
    window.clearTimeout(
        v741ChatExperience.hideTimer,
    );

    v741ChatExperience.phase = (
        phase || "idle"
    );

    if (modelName) {
        v741ChatExperience.modelName = (
            modelName
        );
    }

    v741ChatExperience.detail = (
        detail || ""
    );

    v741RenderLifecycle();

    if (autoHideMs > 0) {
        v741ChatExperience.hideTimer = (
            window.setTimeout(
                () => {
                    if (
                        v741ChatExperience.phase
                        === phase
                    ) {
                        v741ChatExperience.phase = (
                            "idle"
                        );

                        v741RenderLifecycle();
                    }
                },
                autoHideMs,
            )
        );
    }
}

function v741DistanceFromBottom() {
    const target = byId(
        "chat-messages",
    );

    if (!target) {
        return 0;
    }

    return Math.max(
        0,
        target.scrollHeight
        - target.scrollTop
        - target.clientHeight,
    );
}

function v741IsNearBottom(
    threshold = 44,
) {
    return (
        v741DistanceFromBottom()
        <= threshold
    );
}

function v741RenderLatestButton() {
    v741EnsureChatUi();

    const button = byId(
        "chat-latest-button",
    );

    if (!button) {
        return;
    }

    /*
     * Keep the control useful after generation too:
     * if the user is reading older content, one click returns
     * to the newest response.
     */
    button.hidden = (
        v741IsNearBottom(22)
    );
}

function v741ScrollToLatest({
    smooth = false,
    resume = true,
} = {}) {
    const target = byId(
        "chat-messages",
    );

    if (!target) {
        return;
    }

    if (resume) {
        v741ChatExperience.followLatest = (
            true
        );
    }

    v741ChatExperience.programmaticScroll = (
        true
    );

    target.scrollTo({
        top: target.scrollHeight,
        behavior:
            smooth
                ? "smooth"
                : "auto",
    });

    window.requestAnimationFrame(
        () => {
            v741ChatExperience.programmaticScroll = (
                false
            );

            v741ChatExperience.lastScrollTop = (
                target.scrollTop
            );

            v741RenderLatestButton();
        },
    );
}

function v741HandleMessageScroll() {
    const target = byId(
        "chat-messages",
    );

    if (!target) {
        return;
    }

    const current = (
        target.scrollTop
    );

    if (
        !v741ChatExperience
            .programmaticScroll
    ) {
        const movedUp = (
            current
            < (
                v741ChatExperience
                    .lastScrollTop
                - 2
            )
        );

        /*
         * Any deliberate upward movement detaches the viewport,
         * even if the user only moved a little.
         */
        if (
            state.chat?.generating
            && movedUp
        ) {
            v741ChatExperience.followLatest = (
                false
            );
        } else if (
            v741IsNearBottom(28)
        ) {
            /*
             * Scrolling back to the newest text opts into
             * sticky follow again automatically.
             */
            v741ChatExperience.followLatest = (
                true
            );
        }
    }

    v741ChatExperience.lastScrollTop = (
        current
    );

    v741RenderLatestButton();
}

function v741InstallScrollHandlers() {
    v741EnsureChatUi();

    const target = byId(
        "chat-messages",
    );

    if (
        !target
        || target.dataset
            .v741ScrollInstalled
    ) {
        return;
    }

    target.dataset.v741ScrollInstalled = (
        "true"
    );

    v741ChatExperience.lastScrollTop = (
        target.scrollTop
    );

    target.addEventListener(
        "scroll",
        v741HandleMessageScroll,
        {
            passive: true,
        },
    );

    byId(
        "chat-latest-button",
    )?.addEventListener(
        "click",
        () => {
            v741ScrollToLatest({
                smooth: true,
                resume: true,
            });
        },
    );
}

/*
 * Replace the final streaming updater.
 *
 * Older versions forced `scrollTop = scrollHeight` on every token.
 * That made it impossible to read earlier content during generation.
 */
updateChatMessage = function
updateChatMessageV741(
    message,
) {
    const element = document.querySelector(
        `[data-message-id="${message.id}"]`,
    );

    if (!element) {
        renderChatMessages();

        return;
    }

    const content = (
        element.querySelector(
            ".message-content",
        )
    );

    if (content) {
        content.innerHTML = (
            renderMarkdown(
                message.content
                || "Generating…",
            )
        );
    }

    if (
        message.role === "assistant"
        && message.content
    ) {
        v741SetLifecycle(
            "generating",
            {
                modelName:
                    v741ChatExperience
                        .modelName
                    || v741PendingModel(),
            },
        );
    }

    if (
        v741ChatExperience.followLatest
    ) {
        window.requestAnimationFrame(
            () => {
                if (
                    v741ChatExperience
                        .followLatest
                ) {
                    v741ScrollToLatest({
                        smooth: false,
                        resume: false,
                    });
                }
            },
        );
    } else {
        v741RenderLatestButton();
    }
};

/*
 * Full-message rerenders used to schedule their own forced bottom jump.
 * Preserve the user's reading position when detached.
 */
const v741RenderMessagesBase = (
    renderChatMessages
);

renderChatMessages = function
renderChatMessagesV741() {
    v741EnsureChatUi();
    v741InstallScrollHandlers();

    const target = byId(
        "chat-messages",
    );

    const preserve = Boolean(
        target
        && !v741ChatExperience
            .followLatest
    );

    const savedTop = (
        target?.scrollTop
        || 0
    );

    v741RenderMessagesBase();

    window.requestAnimationFrame(
        () => {
            window.requestAnimationFrame(
                () => {
                    const current = byId(
                        "chat-messages",
                    );

                    if (!current) {
                        return;
                    }

                    if (preserve) {
                        v741ChatExperience
                            .programmaticScroll = true;

                        current.scrollTop = (
                            savedTop
                        );

                        window.requestAnimationFrame(
                            () => {
                                v741ChatExperience
                                    .programmaticScroll = false;

                                v741ChatExperience
                                    .lastScrollTop = (
                                        current.scrollTop
                                    );

                                v741RenderLatestButton();
                            },
                        );
                    } else if (
                        v741ChatExperience
                            .followLatest
                    ) {
                        v741ScrollToLatest({
                            smooth: false,
                            resume: false,
                        });
                    }
                },
            );
        },
    );
};

/*
 * The compatibility gateway only lists a model once it is healthy
 * enough to serve. So this is a truthful "loading model / waiting
 * for readiness" state without depending on fragile log parsing.
 */
const v741WaitForChatModelBase = (
    waitForChatModel
);

waitForChatModel = async function
waitForChatModelV741(
    registryModel,
    timeoutMs = 300000,
) {
    const modelName = (
        registryModel?.name
        || registryModel?.file_name
        || "Selected model"
    );

    v741SetLifecycle(
        "loading",
        {
            modelName,
        },
    );

    try {
        const active = (
            await v741WaitForChatModelBase(
                registryModel,
                timeoutMs,
            )
        );

        v741SetLifecycle(
            "ready",
            {
                modelName,
                autoHideMs: 1800,
            },
        );

        return active;
    } catch (error) {
        v741SetLifecycle(
            "error",
            {
                modelName,
                detail: error.message,
                autoHideMs: 7000,
            },
        );

        throw error;
    }
};

const v741V42WaitForChatModelBase = (
    v42WaitForChatModel
);

v42WaitForChatModel = async function
v42WaitForChatModelV741(
    registryModel,
    timeoutMs = 300000,
) {
    const modelName = (
        registryModel?.name
        || registryModel?.file_name
        || "Selected model"
    );

    v741SetLifecycle(
        "loading",
        {
            modelName,
        },
    );

    try {
        const active = (
            await v741V42WaitForChatModelBase(
                registryModel,
                timeoutMs,
            )
        );

        v741SetLifecycle(
            "ready",
            {
                modelName,
                autoHideMs: 1800,
            },
        );

        return active;
    } catch (error) {
        v741SetLifecycle(
            "error",
            {
                modelName,
                detail: error.message,
                autoHideMs: 7000,
            },
        );

        throw error;
    }
};

/*
 * Keep lifecycle state synchronized with existing Chat state,
 * including the time before the first SSE token arrives.
 */
const v741UpdateChatButtonsBase = (
    updateChatButtons
);

updateChatButtons = function
updateChatButtonsV741() {
    const generating = Boolean(
        state.chat?.generating
    );

    if (
        generating
        && !v741ChatExperience
            .wasGenerating
    ) {
        /*
         * Sending a new message starts at the newest turn,
         * matching ChatGPT. The user can immediately detach
         * again by scrolling upward.
         */
        v741ChatExperience.followLatest = (
            true
        );

        window.requestAnimationFrame(
            () => {
                v741ScrollToLatest({
                    smooth: false,
                    resume: true,
                });
            },
        );
    }

    v741UpdateChatButtonsBase();

    if (
        state.chat?.switchingModel
    ) {
        v741SetLifecycle(
            "loading",
            {
                modelName:
                    v741PendingModel(),
            },
        );
    } else if (generating) {
        if (
            state.chat?.firstTokenAt
            === null
        ) {
            v741SetLifecycle(
                "preparing",
                {
                    modelName:
                        v741PendingModel(),
                },
            );
        } else {
            v741SetLifecycle(
                "generating",
                {
                    modelName:
                        v741PendingModel(),
                },
            );
        }
    } else if (
        v741ChatExperience.phase
        === "preparing"
        || v741ChatExperience.phase
        === "generating"
    ) {
        v741SetLifecycle(
            "idle"
        );
    }

    v741ChatExperience.wasGenerating = (
        generating
    );

    v741RenderLatestButton();
};

/*
 * Document capture runs before the existing runtime gate attached
 * directly to the Launch button, so users receive immediate feedback
 * even while runtime compatibility is being checked.
 */
document.addEventListener(
    "click",
    (event) => {
        if (
            event.target.closest(
                "#chat-model-auto-launch",
            )
        ) {
            const selected = (
                state.models.find(
                    (model) =>
                        model.model_id
                        === (
                            typeof v6UiState
                            !== "undefined"
                                ? v6UiState
                                    .selectedRegistryId
                                : ""
                        ),
                )
            );

            const modelName = (
                selected?.name
                || selected?.file_name
                || "Selected model"
            );

            v741SetLifecycle(
                "planning",
                {
                    modelName,
                },
            );
        }
    },
    true,
);

/*
 * Legacy "load:model-id" selector path gets the same loading UX.
 */
byId("chat-model")?.addEventListener(
    "change",
    (event) => {
        const value = String(
            event.target.value || "",
        );

        if (
            value.startsWith(
                "load:",
            )
        ) {
            const modelId = (
                value.slice(5)
            );

            const selected = (
                state.models.find(
                    (model) =>
                        model.model_id
                        === modelId,
                )
            );

            v741SetLifecycle(
                "planning",
                {
                    modelName:
                        selected?.name
                        || selected?.file_name
                        || "Selected model",
                },
            );
        }
    },
    true,
);

window.setTimeout(
    () => {
        v741EnsureChatUi();
        v741InstallScrollHandlers();
        v741RenderLifecycle();
        v741RenderLatestButton();
    },
    0,
);

/* CHAT_EXPERIENCE_V7_4_1_CONTROLLER END */

/* CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER START */

const v742PickerState = {
    sources: [],
    launching: new Set(),
};

function v742FileName(model) {
    return String(
        model?.file_name
        || model?.name
        || model?.path
        || ""
    )
        .split("/")
        .pop()
        .split("\\")
        .pop();
}

function v742IsPrimaryRunnableModel(
    model,
) {
    if (!model) {
        return false;
    }

    if (
        String(
            model.status || ""
        ).toLowerCase()
        !== "available"
    ) {
        return false;
    }

    const name = (
        v742FileName(model)
    );

    const lower = (
        name.toLowerCase()
    );

    if (
        !lower.endsWith(
            ".gguf"
        )
    ) {
        return false;
    }

    if (
        name.startsWith("._")
        || lower.startsWith("mmproj")
        || lower.includes("-mmproj")
        || lower.includes("mmproj-")
    ) {
        return false;
    }

    const shard = name.match(
        /^(.+)-([0-9]{5})-of-([0-9]{5})\.gguf$/i
    );

    if (
        shard
        && Number(shard[2]) !== 1
    ) {
        return false;
    }

    return true;
}

function v742LogicalModelKey(
    model,
) {
    const name = (
        v742FileName(model)
            .toLowerCase()
            .trim()
    );

    const size = Number(
        model?.size_bytes
        || model?.file_size_bytes
        || model?.size
        || 0
    );

    /*
     * Same filename + same byte size is a very strong
     * duplicate signal without hashing 10-30 GB files.
     *
     * If the registry does not expose size yet, filename
     * remains the logical identity.
     */
    return `${name}|${size || "unknown"}`;
}

function v742RunningEntries() {
    const candidates = [
        state?.chatModels,
        state?.chat?.models,
        state?.chat?.availableModels,
        state?.chat?.chatModels,
    ];

    return candidates
        .filter(Array.isArray)
        .flat();
}

function v742ModelIsRunning(
    model,
) {
    const entries = (
        v742RunningEntries()
    );

    const modelId = String(
        model?.model_id || ""
    );

    const path = String(
        model?.path || ""
    );

    const fileName = (
        v742FileName(model)
    );

    /*
     * Prefer precise registry ID/path matching.
     */
    for (const entry of entries) {
        const payload = (
            entry?.mgai
            || entry
            || {}
        );

        const values = JSON.stringify(
            payload
        );

        if (
            modelId
            && values.includes(modelId)
        ) {
            return true;
        }

        if (
            path
            && values.includes(path)
        ) {
            return true;
        }
    }

    /*
     * Some older compatibility responses expose only
     * model names. Use filename as the final fallback.
     */
    for (const entry of entries) {
        const text = JSON.stringify(
            entry || {}
        );

        if (
            fileName
            && text.includes(fileName)
        ) {
            return true;
        }
    }

    return false;
}

function v742SourceForModel(
    model,
) {
    const modelPath = String(
        model?.path || ""
    );

    let winner = null;

    for (
        const source
        of v742PickerState.sources
    ) {
        const root = String(
            source?.path || ""
        );

        if (!root) {
            continue;
        }

        if (
            modelPath === root
            || modelPath.startsWith(
                `${root}/`
            )
        ) {
            /*
             * Prefer the most specific matching source.
             */
            if (
                !winner
                || root.length
                    > String(
                        winner.path || ""
                    ).length
            ) {
                winner = source;
            }
        }
    }

    return winner;
}

function v742SourcePriority(
    model,
) {
    if (
        v742ModelIsRunning(
            model
        )
    ) {
        return -1000;
    }

    const source = (
        v742SourceForModel(
            model
        )
    );

    const origin = String(
        source?.origin || ""
    );

    const ranking = {
        configured: 10,
        downloads: 20,
        custom: 30,
        detected: 40,
    };

    return (
        ranking[origin]
        ?? 100
    );
}

function v742LogicalGroups() {
    const groups = new Map();

    for (
        const model
        of state.models || []
    ) {
        if (
            !v742IsPrimaryRunnableModel(
                model
            )
        ) {
            continue;
        }

        const key = (
            v742LogicalModelKey(
                model
            )
        );

        if (!groups.has(key)) {
            groups.set(
                key,
                []
            );
        }

        groups.get(key).push(
            model
        );
    }

    return groups;
}

function v742PreferredModel(
    models,
) {
    return [...models].sort(
        (left, right) => {
            const difference = (
                v742SourcePriority(left)
                - v742SourcePriority(right)
            );

            if (difference) {
                return difference;
            }

            return String(
                left.path || ""
            ).localeCompare(
                String(
                    right.path || ""
                )
            );
        },
    )[0];
}

function v742FindStatusElement(
    card,
) {
    const known = card.querySelector(
        [
            "[data-v6-model-status]",
            ".model-command-status",
            ".model-status",
            ".model-source",
        ].join(",")
    );

    if (known) {
        return known;
    }

    const leaves = [
        ...card.querySelectorAll(
            "span, small, div"
        ),
    ].filter(
        (element) =>
            element.children.length === 0
    );

    return leaves.find(
        (element) => {
            const text = (
                element.textContent
                    .trim()
                    .toLowerCase()
            );

            return [
                "local",
                "available",
                "running",
                "ready",
                "ready to launch",
            ].includes(text);
        },
    ) || null;
}

function v742SetCardStatus(
    card,
    model,
    copies,
) {
    const running = (
        v742ModelIsRunning(
            model
        )
    );

    const launching = (
        v742PickerState.launching.has(
            model.model_id
        )
    );

    let status = (
        v742FindStatusElement(
            card
        )
    );

    if (!status) {
        status = (
            document.createElement(
                "span"
            )
        );

        card.appendChild(
            status
        );
    }

    status.className = (
        "v742-model-status "
        + (
            launching
                ? "launching"
                : running
                    ? "running"
                    : "ready"
        )
    );

    status.textContent = (
        launching
            ? "Launching"
            : running
                ? "Running"
                : "Ready to launch"
    );

    card.classList.toggle(
        "v742-launching-model",
        launching
    );

    const oldBadge = (
        card.querySelector(
            ".v742-copy-badge"
        )
    );

    if (oldBadge) {
        oldBadge.remove();
    }

    if (copies > 1) {
        const badge = (
            document.createElement(
                "span"
            )
        );

        badge.className = (
            "v742-copy-badge"
        );

        badge.textContent = (
            `${copies} locations`
        );

        status.insertAdjacentElement(
            "afterend",
            badge
        );
    }

    card.dataset.v742Running = (
        running
            ? "true"
            : "false"
    );

    card.dataset.v742PreferredModelId = (
        model.model_id
    );

    card.title = (
        running
            ? "Switch to this running model"
            : (
                "Launch this model with the "
                + "recommended runtime and planner settings"
            )
    );
}

function v742CleanModelPicker() {
    const cards = [
        ...document.querySelectorAll(
            "[data-v6-registry-model]"
        ),
    ];

    if (!cards.length) {
        return;
    }

    const cardById = new Map();

    for (const card of cards) {
        const modelId = (
            card.dataset
                .v6RegistryModel
        );

        cardById.set(
            modelId,
            card
        );

        /*
         * Start hidden. Valid logical representatives
         * are enabled below.
         */
        card.hidden = true;
        card.style.display = "none";
    }

    const groups = (
        v742LogicalGroups()
    );

    for (
        const models
        of groups.values()
    ) {
        const preferred = (
            v742PreferredModel(
                models
            )
        );

        /*
         * If the preferred physical copy does not have a
         * rendered card for some reason, fall back to any
         * rendered copy in the group.
         */
        let visibleModel = preferred;
        let card = cardById.get(
            preferred.model_id
        );

        if (!card) {
            visibleModel = models.find(
                (model) =>
                    cardById.has(
                        model.model_id
                    )
            );

            card = visibleModel
                ? cardById.get(
                    visibleModel.model_id
                )
                : null;
        }

        if (!card) {
            continue;
        }

        card.hidden = false;
        card.style.display = "";

        card.dataset.v742LogicalKey = (
            v742LogicalModelKey(
                visibleModel
            )
        );

        v742SetCardStatus(
            card,
            visibleModel,
            models.length,
        );
    }
}

async function v742LoadSourcePriority() {
    try {
        const overview = await fetchJson(
            "/api/v1/model-discovery/sources",
            {},
            30000,
        );

        v742PickerState.sources = (
            overview.sources || []
        );

        v742CleanModelPicker();
    } catch (error) {
        /*
         * Picker remains functional even if discovery
         * metadata is temporarily unavailable.
         */
        console.warn(
            "Model source priority unavailable:",
            error,
        );

        v742CleanModelPicker();
    }
}

function v742CloseModelPicker(
    card,
) {
    const dialog = (
        card?.closest(
            '[role="dialog"]'
        )
    );

    const closeButton = (
        dialog?.querySelector(
            [
                'button[aria-label*="close" i]',
                'button[id*="close" i]',
                '.modal-close',
            ].join(",")
        )
    );

    if (closeButton) {
        window.setTimeout(
            () => closeButton.click(),
            60,
        );
    }
}

function v742SelectRegistryModel(
    model,
) {
    if (
        typeof v6UiState
        !== "undefined"
    ) {
        v6UiState.selectedRegistryId = (
            model.model_id
        );
    }

    const legacy = byId(
        "chat-model"
    );

    if (legacy) {
        const optionValue = (
            `load:${model.model_id}`
        );

        const option = [
            ...legacy.options,
        ].find(
            (item) =>
                item.value
                === optionValue
        );

        if (option) {
            legacy.value = (
                optionValue
            );
        }
    }
}

function v742LaunchFromPicker(
    model,
    card,
) {
    if (
        v742PickerState.launching.has(
            model.model_id
        )
    ) {
        return;
    }

    v742PickerState.launching.add(
        model.model_id
    );

    v742SelectRegistryModel(
        model
    );

    v742CleanModelPicker();

    /*
     * Reuse the EXISTING Chat launch button.
     *
     * This is important:
     * V7.2 runtime checks, explicit runtime installation,
     * planner selection, launch, readiness polling, and
     * V7.4.1 loading states all remain authoritative.
     */
    if (
        typeof v6RenderModelCommand
        === "function"
    ) {
        v6RenderModelCommand();
    }

    window.setTimeout(
        () => {
            const launchButton = byId(
                "chat-model-auto-launch"
            );

            if (!launchButton) {
                v742PickerState
                    .launching
                    .delete(
                        model.model_id
                    );

                v742CleanModelPicker();

                showToast(
                    "Could not launch model",
                    "The Chat launch control is unavailable.",
                    "error",
                );

                return;
            }

            showToast(
                "Launching model",
                `${
                    model.name
                    || model.file_name
                    || "Selected model"
                } will use the recommended planner configuration.`,
            );

            launchButton.click();

            v742CloseModelPicker(
                card
            );

            /*
             * Existing Chat lifecycle code becomes
             * authoritative after this point.
             */
            window.setTimeout(
                () => {
                    v742PickerState
                        .launching
                        .delete(
                            model.model_id
                        );

                    v742CleanModelPicker();
                },
                2500,
            );
        },
        0,
    );
}

/*
 * Wrap the FINAL model-picker renderer.
 * Every search/rerender receives dedupe + clean statuses.
 */
const v742RenderModelCommandBase = (
    v6RenderModelCommand
);

v6RenderModelCommand = function
v6RenderModelCommandV742() {
    v742RenderModelCommandBase();

    window.requestAnimationFrame(
        () => {
            v742CleanModelPicker();
        },
    );
};

/*
 * Direct click behavior:
 *
 * Running model:
 *   existing switch behavior remains untouched.
 *
 * Local model:
 *   planner/runtime launch starts immediately.
 */
document.addEventListener(
    "click",
    (event) => {
        const card = (
            event.target.closest(
                "[data-v6-registry-model]"
            )
        );

        if (
            !card
            || card.hidden
        ) {
            return;
        }

        const requestedId = (
            card.dataset
                .v6RegistryModel
        );

        const requestedModel = (
            state.models.find(
                (model) =>
                    model.model_id
                    === requestedId
            )
        );

        if (
            !v742IsPrimaryRunnableModel(
                requestedModel
            )
        ) {
            event.preventDefault();
            event.stopImmediatePropagation();

            return;
        }

        const key = (
            v742LogicalModelKey(
                requestedModel
            )
        );

        const group = (
            v742LogicalGroups()
                .get(key)
            || [requestedModel]
        );

        const model = (
            v742PreferredModel(
                group
            )
        );

        /*
         * Running models keep the existing instant-switch
         * handler. Only non-running models are intercepted.
         */
        if (
            v742ModelIsRunning(
                model
            )
        ) {
            return;
        }

        event.preventDefault();
        event.stopImmediatePropagation();

        v742LaunchFromPicker(
            model,
            card,
        );
    },
    true,
);

window.setTimeout(
    () => {
        v742LoadSourcePriority();

        v742CleanModelPicker();
    },
    0,
);

/* CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER END */

/* UNIFIED_UI_STATE_V7_4_7_CONTROLLER START */

const v747State = {
    instances: [],
    chatModels: [],

    instancesLoaded: false,
    chatLoaded: false,

    pendingModels: new Map(),

    refreshing: false,
    timer: null,
};


/*
 * CANONICAL USER-FACING STATES
 *
 * no live instance        -> stopped
 * launch just requested   -> preparing
 * instance starting       -> starting
 * container running,
 * absent from /chat/models -> loading
 * present in /chat/models -> ready
 * local request streaming -> generating
 * runtime stopping        -> stopping
 * failure                 -> error
 */


function v747String(value) {
    return String(
        value ?? ""
    ).trim();
}


function v747Lower(value) {
    return v747String(
        value
    ).toLowerCase();
}


function v747Basename(value) {
    return v747String(
        value
    )
        .replaceAll("\\", "/")
        .split("/")
        .filter(Boolean)
        .at(-1)
        ?.toLowerCase()
        || "";
}


function v747PayloadArray(
    payload,
    keys,
) {
    if (Array.isArray(payload)) {
        return payload;
    }

    for (const key of keys) {
        if (
            Array.isArray(
                payload?.[key]
            )
        ) {
            return payload[key];
        }
    }

    return [];
}


function v747InstanceId(
    instance,
) {
    return v747String(
        instance?.instance_id
        || instance?.id
    );
}


function v747ModelId(
    model,
) {
    return v747String(
        model?.model_id
        || model?.id
    );
}


function v747ModelNames(
    model,
) {
    return new Set(
        [
            model?.file_name,
            model?.name,
            model?.path,
            model?.runtime_model_path,
        ]
            .map(v747Basename)
            .filter(Boolean)
    );
}


function v747EntryMatchesModel(
    entry,
    model,
) {
    if (!entry || !model) {
        return false;
    }

    const blob = (
        JSON.stringify(
            entry
        ).toLowerCase()
    );

    const modelId = (
        v747Lower(
            model.model_id
        )
    );

    if (
        modelId
        && blob.includes(
            modelId
        )
    ) {
        return true;
    }

    const names = (
        v747ModelNames(
            model
        )
    );

    for (const name of names) {
        if (
            name.length > 4
            && blob.includes(
                name
            )
        ) {
            return true;
        }
    }

    return false;
}


function v747EntryMatchesInstance(
    entry,
    instance,
) {
    if (!entry || !instance) {
        return false;
    }

    const blob = (
        JSON.stringify(
            entry
        ).toLowerCase()
    );

    const instanceId = (
        v747Lower(
            instance.instance_id
        )
    );

    if (
        instanceId
        && blob.includes(
            instanceId
        )
    ) {
        return true;
    }

    const registryId = (
        v747Lower(
            instance?.metadata
                ?.registry_model_id
        )
    );

    if (
        registryId
        && blob.includes(
            registryId
        )
    ) {
        return true;
    }

    const filename = (
        v747Basename(
            instance.model_name
            || instance.model_path
        )
    );

    return Boolean(
        filename
        && blob.includes(
            filename
        )
    );
}


function v747ChatReadyModel(
    model,
) {
    if (!v747State.chatLoaded) {
        return false;
    }

    return (
        v747State.chatModels
            .some(
                (entry) =>
                    v747EntryMatchesModel(
                        entry,
                        model,
                    )
            )
    );
}


function v747ChatReadyInstance(
    instance,
) {
    if (!v747State.chatLoaded) {
        return false;
    }

    return (
        v747State.chatModels
            .some(
                (entry) =>
                    v747EntryMatchesInstance(
                        entry,
                        instance,
                    )
            )
    );
}


function v747Timestamp(
    instance,
) {
    const raw = (
        instance?.updated_at
        || instance?.created_at
    );

    const parsed = Date.parse(
        raw || ""
    );

    return Number.isFinite(
        parsed
    )
        ? parsed
        : 0;
}


function v747StaleCreated(
    instance,
) {
    const status = (
        v747Lower(
            instance?.status
        )
    );

    if (
        ![
            "created",
            "pending",
            "provisioning",
        ].includes(status)
    ) {
        return false;
    }

    if (
        instance?.container_id
        || instance?.started_at
    ) {
        return false;
    }

    const timestamp = (
        v747Timestamp(
            instance
        )
    );

    if (!timestamp) {
        return false;
    }

    return (
        Date.now()
        - timestamp
        > 5 * 60 * 1000
    );
}


function v747InstancePhase(
    instance,
) {
    if (!instance) {
        return "stopped";
    }

    const status = (
        v747Lower(
            instance.status
            || instance.state
        )
    );

    const health = (
        v747Lower(
            instance.health
        )
    );

    if (
        instance.error
        || [
            "error",
            "failed",
            "crashed",
        ].includes(status)
        || [
            "error",
            "failed",
            "unhealthy",
        ].includes(health)
    ) {
        return "error";
    }

    if (
        [
            "stopping",
            "removing",
            "deleting",
        ].includes(status)
    ) {
        return "stopping";
    }

    if (
        [
            "stopped",
            "exited",
            "removed",
        ].includes(status)
        || v747StaleCreated(
            instance
        )
    ) {
        return "stopped";
    }

    if (
        v747ChatReadyInstance(
            instance
        )
    ) {
        return "ready";
    }

    if (
        status === "running"
        || health === "healthy"
    ) {
        return "loading";
    }

    if (
        [
            "starting",
            "launching",
        ].includes(status)
    ) {
        return "starting";
    }

    if (
        [
            "created",
            "creating",
            "pending",
            "queued",
            "provisioning",
        ].includes(status)
    ) {
        return "preparing";
    }

    return "stopped";
}


function v747InstancesForModel(
    model,
) {
    return (
        v747State.instances
            .filter(
                (instance) =>
                    v747EntryMatchesModel(
                        instance,
                        model,
                    )
            )
    );
}


function v747PhaseRank(
    phase,
) {
    return {
        error: 100,
        ready: 90,
        loading: 80,
        starting: 70,
        preparing: 60,
        stopping: 50,
        stopped: 10,
    }[phase] || 0;
}


function v747ModelPhase(
    model,
) {
    if (!model) {
        return "stopped";
    }

    if (
        state.chat?.generating
        && v747ChatReadyModel(
            model
        )
    ) {
        return "generating";
    }

    if (
        v747ChatReadyModel(
            model
        )
    ) {
        v747State.pendingModels.delete(
            v747ModelId(
                model
            )
        );

        return "ready";
    }

    const instances = (
        v747InstancesForModel(
            model
        )
    );

    if (instances.length) {
        const phases = (
            instances.map(
                v747InstancePhase
            )
        );

        return phases.sort(
            (left, right) =>
                v747PhaseRank(right)
                - v747PhaseRank(left)
        )[0];
    }

    const pendingAt = (
        v747State.pendingModels.get(
            v747ModelId(
                model
            )
        )
    );

    if (
        pendingAt
        && Date.now() - pendingAt
            < 5 * 60 * 1000
    ) {
        return "preparing";
    }

    if (pendingAt) {
        v747State.pendingModels.delete(
            v747ModelId(
                model
            )
        );
    }

    return "stopped";
}


function v747Label(
    phase,
) {
    return {
        preparing:
            "Preparing runtime",

        starting:
            "Starting",

        loading:
            "Loading model",

        ready:
            "Ready",

        generating:
            "Generating",

        stopping:
            "Stopping",

        stopped:
            "Stopped",

        error:
            "Error",
    }[phase] || "Stopped";
}


function v747PickerLabel(
    phase,
) {
    return {
        preparing:
            "Preparing runtime",

        starting:
            "Starting",

        loading:
            "Loading model",

        ready:
            "Running",

        generating:
            "Generating",

        stopping:
            "Stopping",

        stopped:
            "Ready to launch",

        error:
            "Error",
    }[phase] || "Ready to launch";
}


function v747StateMarkup(
    phase,
    label = "",
) {
    return `
        <span
            class="
                v747-state
                ${escapeHtml(
                    phase
                )}
            "
        >
            ${escapeHtml(
                label
                || v747Label(
                    phase
                )
            )}
        </span>
    `;
}


/*
 * MODEL PICKER
 */


function v747PickerStatusElement(
    card,
) {
    const existing = (
        card.querySelector(
            ".v747-state"
        )
    );

    if (existing) {
        return existing;
    }

    const legacy = (
        card.querySelector(
            ".v742-model-status"
        )
    );

    if (legacy) {
        legacy.className = (
            "v747-state"
        );

        return legacy;
    }

    const candidate = [
        ...card.querySelectorAll(
            "span, small, div"
        ),
    ].find(
        (element) => {
            if (
                element.children.length
            ) {
                return false;
            }

            const text = (
                v747Lower(
                    element.textContent
                )
            );

            return [
                "local",
                "available",
                "running",
                "launching",
                "starting runtime",
                "starting",
                "loading model",
                "ready to launch",
            ].includes(text);
        },
    );

    if (candidate) {
        candidate.className = (
            "v747-state"
        );

        return candidate;
    }

    const created = (
        document.createElement(
            "span"
        )
    );

    created.className = (
        "v747-state"
    );

    card.appendChild(
        created
    );

    return created;
}


function v747ApplyPicker() {
    const cards = [
        ...document.querySelectorAll(
            "[data-v6-registry-model]"
        ),
    ];

    if (!cards.length) {
        return;
    }

    for (const card of cards) {
        /*
         * Remove every status except one.
         */
        const statusElements = [
            ...card.querySelectorAll(
                ".v742-model-status, .v747-state"
            ),
        ];

        for (
            const extra
            of statusElements.slice(1)
        ) {
            extra.remove();
        }

        const modelId = (
            card.dataset
                .v6RegistryModel
        );

        const model = (
            state.models.find(
                (candidate) =>
                    candidate.model_id
                    === modelId
            )
        );

        if (!model) {
            continue;
        }

        const phase = (
            v747ModelPhase(
                model
            )
        );

        const status = (
            v747PickerStatusElement(
                card
            )
        );

        status.className = (
            `v747-state ${phase}`
        );

        status.textContent = (
            v747PickerLabel(
                phase
            )
        );

        card.dataset
            .v747Phase = phase;

        /*
         * The Running section already shows a ready model.
         * Do not show the same logical model again below.
         */
        card.classList.remove(
            "v747-running-local-copy"
        );

        if (
            phase === "ready"
            && card.closest(
                '[role="dialog"]'
            )
        ) {
            const dialog = (
                card.closest(
                    '[role="dialog"]'
                )
            );

            const hasRunningHeader = [
                ...dialog.querySelectorAll(
                    "span, div, small"
                ),
            ].some(
                (element) =>
                    element.children.length
                        === 0
                    && v747String(
                        element.textContent
                    ).toUpperCase()
                        === "RUNNING"
            );

            if (hasRunningHeader) {
                card.classList.add(
                    "v747-running-local-copy"
                );
            }
        }
    }
}


/*
 * Make V7.4.2's click logic use live readiness too.
 */

v742ModelIsRunning = function
v742ModelIsRunningV747(
    model,
) {
    return (
        v747ModelPhase(
            model
        )
        === "ready"
    );
};


/*
 * INSTANCES
 */


function v747InstanceForCard(
    card,
    index,
) {
    const explicitId = (
        card.dataset
            .instanceId
        || card.dataset
            .runtimeInstanceId
        || ""
    );

    if (explicitId) {
        const found = (
            v747State.instances.find(
                (instance) =>
                    v747InstanceId(
                        instance
                    )
                    === explicitId
            )
        );

        if (found) {
            return found;
        }
    }

    const text = (
        card.textContent
        || ""
    );

    const foundByText = (
        v747State.instances.find(
            (instance) => {
                const id = (
                    v747InstanceId(
                        instance
                    )
                );

                const name = (
                    v747String(
                        instance.model_name
                    )
                );

                return (
                    (
                        id
                        && text.includes(id)
                    )
                    || (
                        name
                        && text.includes(name)
                    )
                );
            },
        )
    );

    if (foundByText) {
        return foundByText;
    }

    return (
        v747State.instances[
            index
        ]
        || null
    );
}


function v747ApplyInstances() {
    const root = (
        byId(
            "instance-list"
        )
        || document.querySelector(
            "#page-instances"
        )
    );

    if (!root) {
        return;
    }

    const cards = [
        ...root.querySelectorAll(
            ".instance-item"
        ),
    ];

    cards.forEach(
        (card, index) => {
            const instance = (
                v747InstanceForCard(
                    card,
                    index
                )
            );

            if (!instance) {
                return;
            }

            const phase = (
                v747InstancePhase(
                    instance
                )
            );

            const badgeContainer = (
                card.querySelector(
                    ".instance-badges"
                )
            );

            if (badgeContainer) {
                /*
                 * This kills:
                 * starting starting
                 * running healthy
                 * etc.
                 */
                badgeContainer.innerHTML = (
                    v747StateMarkup(
                        phase
                    )
                );
            }

            card.dataset
                .v747Phase = phase;
        },
    );
}


/*
 * CHAT
 */


function v747SelectedModel() {
    const pendingId = (
        v747String(
            state.chat
                ?.pendingRegistryId
        )
    );

    if (pendingId) {
        const pending = (
            state.models.find(
                (model) =>
                    model.model_id
                    === pendingId
            )
        );

        if (pending) {
            return pending;
        }
    }

    const selectedId = (
        typeof v6UiState
        !== "undefined"
            ? v747String(
                v6UiState
                    .selectedRegistryId
            )
            : ""
    );

    if (selectedId) {
        const selected = (
            state.models.find(
                (model) =>
                    model.model_id
                    === selectedId
            )
        );

        if (selected) {
            return selected;
        }
    }

    try {
        const active = (
            typeof activeChatModel
            === "function"
                ? activeChatModel()
                : null
        );

        if (
            active
            && typeof
                v6RegistryModelForActive
                === "function"
        ) {
            return (
                v6RegistryModelForActive(
                    active
                )
                || null
            );
        }
    } catch (_) {
        // Non-fatal UI reconciliation.
    }

    return null;
}


function v747ApplyChat() {
    const model = (
        v747SelectedModel()
    );

    if (!model) {
        return;
    }

    const phase = (
        v747ModelPhase(
            model
        )
    );

    const modelName = (
        model.name
        || model.file_name
        || "Model"
    );

    /*
     * Top header.
     */
    const header = (
        document.querySelector(
            "#page-chat .chat-header"
        )
    );

    if (header) {
        const leaves = [
            ...header.querySelectorAll(
                "small, span, div, p"
            ),
        ].filter(
            (element) =>
                element.children.length
                    === 0
        );

        const status = (
            leaves.find(
                (element) =>
                    /^(running|ready|loading|starting|preparing|generating|stopping|stopped|error)\b/i
                        .test(
                            v747String(
                                element.textContent
                            )
                        )
            )
        );

        if (status) {
            if (
                !status.dataset
                    .v747Suffix
            ) {
                const text = (
                    v747String(
                        status.textContent
                    )
                );

                const position = (
                    text.indexOf("·")
                );

                status.dataset
                    .v747Suffix = (
                        position >= 0
                            ? text.slice(
                                position
                            )
                            : ""
                    );
            }

            status.textContent = (
                `${v747Label(
                    phase
                )}`
                + (
                    status.dataset
                        .v747Suffix
                        ? ` ${status.dataset.v747Suffix}`
                        : ""
                )
            );

            status.className = (
                `${status.className
                    .split(" ")
                    .filter(
                        (name) =>
                            !name.startsWith(
                                "v747-"
                            )
                    )
                    .join(" ")}
                 v747-${phase}`
            ).trim();
        }
    }

    /*
     * Existing V7.4.1 informative loading strip.
     */
    if (
        typeof v741ChatExperience
        !== "undefined"
        && typeof
            v741RenderLifecycle
            === "function"
    ) {
        if (
            [
                "preparing",
                "starting",
            ].includes(phase)
        ) {
            v741ChatExperience.phase = (
                "planning"
            );

            v741ChatExperience.modelName = (
                modelName
            );

            v741ChatExperience.detail = (
                "Preparing the runtime and GPU configuration."
            );
        } else if (
            phase === "loading"
        ) {
            v741ChatExperience.phase = (
                "loading"
            );

            v741ChatExperience.modelName = (
                modelName
            );

            v741ChatExperience.detail = (
                "Runtime started. Waiting for the model server to become ready."
            );
        } else if (
            phase === "generating"
        ) {
            v741ChatExperience.phase = (
                "generating"
            );

            v741ChatExperience.modelName = (
                modelName
            );

            v741ChatExperience.detail = (
                "Streaming the response locally."
            );
        } else if (
            phase === "error"
        ) {
            v741ChatExperience.phase = (
                "error"
            );

            v741ChatExperience.modelName = (
                modelName
            );
        } else {
            /*
             * Ready means the temporary loading strip disappears.
             */
            v741ChatExperience.phase = (
                "idle"
            );
        }

        v741RenderLifecycle();
    }

    /*
     * Empty-state center text.
     */
    const messages = (
        byId(
            "chat-messages"
        )
    );

    if (
        messages
        && !state.chat
            ?.messages
            ?.length
    ) {
        const heading = (
            messages.querySelector(
                ".chat-empty-state strong"
            )
            || messages.querySelector(
                ".empty-state strong"
            )
        );

        const paragraph = (
            messages.querySelector(
                ".chat-empty-state p"
            )
            || messages.querySelector(
                ".empty-state p"
            )
        );

        if (heading) {
            if (
                phase === "preparing"
            ) {
                heading.textContent = (
                    `Preparing ${modelName}`
                );
            } else if (
                phase === "starting"
            ) {
                heading.textContent = (
                    `Starting ${modelName}`
                );
            } else if (
                phase === "loading"
            ) {
                heading.textContent = (
                    `${modelName} is loading`
                );
            } else if (
                phase === "ready"
            ) {
                heading.textContent = (
                    `${modelName} is ready`
                );
            } else if (
                phase === "error"
            ) {
                heading.textContent = (
                    `${modelName} failed to start`
                );
            }
        }

        if (paragraph) {
            if (
                phase === "loading"
            ) {
                paragraph.textContent = (
                    "Waiting for the model to become available to Chat."
                );
            } else if (
                phase === "ready"
            ) {
                paragraph.textContent = (
                    "Start a conversation. Messages stream locally through the compatibility layer."
                );
            }
        }
    }
}


/*
 * LAUNCH
 */


function v747EnsureLaunchState() {
    if (
        byId(
            "v747-launch-state"
        )
    ) {
        return;
    }

    const form = (
        byId(
            "launch-form"
        )
    );

    if (!form) {
        return;
    }

    const actions = (
        form.querySelector(
            ".form-actions"
        )
        || form.lastElementChild
    );

    const panel = (
        document.createElement(
            "div"
        )
    );

    panel.id = (
        "v747-launch-state"
    );

    panel.className = (
        "v747-launch-state"
    );

    panel.hidden = true;

    actions.insertAdjacentElement(
        "afterend",
        panel
    );
}


function v747ApplyLaunch() {
    v747EnsureLaunchState();

    const panel = (
        byId(
            "v747-launch-state"
        )
    );

    if (!panel) {
        return;
    }

    const modelId = (
        v747String(
            byId(
                "launch-model"
            )?.value
        )
    );

    const model = (
        state.models.find(
            (candidate) =>
                candidate.model_id
                === modelId
        )
    );

    if (!model) {
        panel.hidden = true;
        return;
    }

    const phase = (
        v747ModelPhase(
            model
        )
    );

    if (
        phase === "stopped"
        && !v747State.pendingModels.has(
            modelId
        )
    ) {
        panel.hidden = true;
        return;
    }

    const effectivePhase = (
        phase === "stopped"
            ? "preparing"
            : phase
    );

    const detail = {
        preparing:
            "The launch request was accepted and the runtime is being prepared.",

        starting:
            "The runtime container is starting.",

        loading:
            "The runtime is alive. Waiting for the model to become Chat-ready.",

        ready:
            "The model is ready for Chat.",

        error:
            "The runtime reported a launch error.",
    }[
        effectivePhase
    ] || "";

    panel.hidden = false;

    panel.innerHTML = `
        ${v747StateMarkup(
            effectivePhase
        )}

        <span
            class="
                v747-launch-copy
            "
        >
            <strong>
                ${escapeHtml(
                    model.name
                    || model.file_name
                    || "Selected model"
                )}
            </strong>

            <small>
                ${escapeHtml(
                    detail
                )}
            </small>
        </span>

        ${
            effectivePhase
            === "ready"
                ? `
                    <button
                        class="button secondary"
                        data-v747-open-chat
                        type="button"
                    >
                        Open Chat
                    </button>
                `
                : ""
        }
    `;
}


/*
 * Replace misleading "Launched" success toast.
 */

const v747ShowToastBase = (
    showToast
);

showToast = function
showToastV747(
    title,
    message,
    type,
) {
    const normalized = (
        v747Lower(
            title
        )
    );

    if (
        normalized === "launched"
        || normalized === "model launched"
        || normalized === "launch successful"
    ) {
        title = (
            "Launch accepted"
        );

        message = (
            "The runtime is starting. "
            + "Readiness will update automatically."
        );
    }

    return v747ShowToastBase(
        title,
        message,
        type,
    );
};


/*
 * When Launch is clicked, mark only a SHORT local transition.
 * Live instance state takes over as soon as it appears.
 */

byId(
    "launch-button"
)?.addEventListener(
    "click",
    () => {
        const modelId = (
            v747String(
                byId(
                    "launch-model"
                )?.value
            )
        );

        if (modelId) {
            v747State.pendingModels.set(
                modelId,
                Date.now(),
            );

            v747ApplyLaunch();
        }
    },
    true,
);


/*
 * Picker one-click launch uses the same pending state.
 */

const v747LaunchFromPickerBase = (
    v742LaunchFromPicker
);

v742LaunchFromPicker = function
v742LaunchFromPickerV747(
    model,
    card,
) {
    const phase = (
        v747ModelPhase(
            model
        )
    );

    if (
        [
            "preparing",
            "starting",
            "loading",
        ].includes(
            phase
        )
    ) {
        showToast(
            phase === "loading"
                ? "Model is loading"
                : "Model is starting",

            `${
                model.name
                || model.file_name
                || "Selected model"
            } already has a launch in progress.`,
        );

        return;
    }

    if (
        phase === "ready"
    ) {
        return;
    }

    v747State.pendingModels.set(
        v747ModelId(
            model
        ),
        Date.now(),
    );

    v747ApplyPicker();

    return v747LaunchFromPickerBase(
        model,
        card,
    );
};


/*
 * Reapply after existing renderers.
 */

const v747RenderInstancesBase = (
    renderInstances
);

renderInstances = function
renderInstancesV747() {
    v747RenderInstancesBase();

    window.requestAnimationFrame(
        v747ApplyInstances
    );
};


const v747RenderModelCommandBase = (
    v6RenderModelCommand
);

v6RenderModelCommand = function
v6RenderModelCommandV747() {
    v747RenderModelCommandBase();

    window.requestAnimationFrame(
        v747ApplyPicker
    );
};


const v747RenderChatMessagesBase = (
    renderChatMessages
);

renderChatMessages = function
renderChatMessagesV747() {
    v747RenderChatMessagesBase();

    window.requestAnimationFrame(
        v747ApplyChat
    );
};


const v747UpdateChatButtonsBase = (
    updateChatButtons
);

updateChatButtons = function
updateChatButtonsV747() {
    v747UpdateChatButtonsBase();

    window.requestAnimationFrame(
        v747ApplyChat
    );
};


/*
 * One refresh loop for every surface.
 */

function v747AnyTransition() {
    if (
        v747State.pendingModels.size
    ) {
        return true;
    }

    return (
        v747State.instances.some(
            (instance) =>
                [
                    "preparing",
                    "starting",
                    "loading",
                    "stopping",
                ].includes(
                    v747InstancePhase(
                        instance
                    )
                )
        )
        || Boolean(
            state.chat?.generating
        )
    );
}


function v747ApplyAll() {
    v747ApplyInstances();
    v747ApplyPicker();
    v747ApplyChat();
    v747ApplyLaunch();
}


async function v747Refresh() {
    if (
        v747State.refreshing
    ) {
        return;
    }

    v747State.refreshing = true;

    try {
        const [
            instancesPayload,
            chatPayload,
        ] = await Promise.all([
            fetchJson(
                "/api/v1/runtime-instances",
                {},
                15000,
            ),

            fetchJson(
                "/api/v1/chat/models",
                {},
                15000,
            ),
        ]);

        v747State.instances = (
            v747PayloadArray(
                instancesPayload,
                [
                    "instances",
                    "items",
                    "data",
                ],
            )
        );

        v747State.chatModels = (
            v747PayloadArray(
                chatPayload,
                [
                    "data",
                    "models",
                    "items",
                ],
            )
        );

        v747State.instancesLoaded = (
            true
        );

        v747State.chatLoaded = (
            true
        );

        /*
         * Live state supersedes local pending flags.
         */
        for (
            const model
            of state.models || []
        ) {
            const id = (
                v747ModelId(
                    model
                )
            );

            if (!id) {
                continue;
            }

            const phase = (
                v747ModelPhase(
                    model
                )
            );

            if (
                phase !== "preparing"
                || v747InstancesForModel(
                    model
                ).length
            ) {
                if (
                    [
                        "starting",
                        "loading",
                        "ready",
                        "error",
                        "stopping",
                    ].includes(
                        phase
                    )
                ) {
                    v747State
                        .pendingModels
                        .delete(
                            id
                        );
                }
            }
        }

        v747ApplyAll();
    } catch (error) {
        console.debug(
            "Unified state refresh skipped:",
            error,
        );
    } finally {
        v747State.refreshing = false;

        window.clearTimeout(
            v747State.timer
        );

        v747State.timer = (
            window.setTimeout(
                v747Refresh,

                v747AnyTransition()
                    ? 850
                    : 2500,
            )
        );
    }
}


document.addEventListener(
    "click",
    (event) => {
        if (
            event.target.closest(
                "[data-v747-open-chat]"
            )
        ) {
            event.preventDefault();

            navigate(
                "chat"
            );
        }
    },
);


window.addEventListener(
    "hashchange",
    () => {
        window.requestAnimationFrame(
            v747ApplyAll
        );
    },
);


window.setTimeout(
    () => {
        v747EnsureLaunchState();

        v747Refresh();
    },
    0,
);

/* V747_RENDERER_AUTHORITY START */

/*
 * V7.4.7 is the single rendering authority for model lifecycle state.
 *
 * Critical invariant:
 *
 * A model may only be presented as Ready when the Chat compatibility
 * gateway currently advertises that exact model.
 *
 * Container state alone can never imply Chat readiness.
 */

function v747AuthorityNormalize(
    value,
) {
    return String(value || "")
        .replaceAll("\\", "/")
        .split("/")
        .filter(Boolean)
        .at(-1)
        ?.toLowerCase()
        ?.replace(/\.gguf$/i, "")
        || "";
}


function v747AuthorityModelKeys(
    model,
) {
    return new Set(
        [
            model?.model_id,
            model?.id,
            model?.name,
            model?.file_name,
            model?.path,
            model?.runtime_model_path,
        ]
            .map(
                v747AuthorityNormalize
            )
            .filter(Boolean)
    );
}


function v747AuthorityInstanceMatchesModel(
    instance,
    model,
) {
    if (!instance || !model) {
        return false;
    }

    const registryId = String(
        model.model_id || ""
    );

    const instanceRegistryId = String(
        instance.metadata
            ?.registry_model_id
        || instance.registry_model_id
        || ""
    );

    if (
        registryId
        && instanceRegistryId
        && registryId
            === instanceRegistryId
    ) {
        return true;
    }

    const modelKeys = (
        v747AuthorityModelKeys(
            model
        )
    );

    const instanceKeys = [
        instance.model_name,
        instance.model_path,
        instance.runtime_model_path,
    ]
        .map(
            v747AuthorityNormalize
        )
        .filter(Boolean);

    return instanceKeys.some(
        (key) =>
            modelKeys.has(key)
    );
}


function v747AuthorityModelForInstance(
    instance,
) {
    if (!instance) {
        return null;
    }

    const registryId = String(
        instance.metadata
            ?.registry_model_id
        || instance.registry_model_id
        || ""
    );

    if (registryId) {
        const direct = (
            state.models.find(
                (model) =>
                    String(
                        model.model_id || ""
                    )
                    === registryId
            )
        );

        if (direct) {
            return direct;
        }
    }

    return (
        state.models.find(
            (model) =>
                v747AuthorityInstanceMatchesModel(
                    instance,
                    model
                )
        )
        || null
    );
}


function v747AuthorityTimestamp(
    instance,
) {
    const raw = (
        instance?.updated_at
        || instance?.stopped_at
        || instance?.started_at
        || instance?.created_at
        || ""
    );

    const parsed = Date.parse(raw);

    return Number.isFinite(parsed)
        ? parsed
        : 0;
}


function v747AuthorityInstancesForModel(
    model,
) {
    return (
        Array.isArray(
            v747State.instances
        )
            ? v747State.instances
            : []
    )
        .filter(
            (instance) =>
                v747AuthorityInstanceMatchesModel(
                    instance,
                    model
                )
        )
        .sort(
            (left, right) =>
                v747AuthorityTimestamp(right)
                - v747AuthorityTimestamp(left)
        );
}


function v747AuthorityLatestInstance(
    model,
) {
    return (
        v747AuthorityInstancesForModel(
            model
        )[0]
        || null
    );
}


function v747AuthorityReadyEntry(
    model,
) {
    if (
        !model
        || !v747State.chatLoaded
    ) {
        return null;
    }

    const entries = (
        Array.isArray(
            v747State.chatModels
        )
            ? v747State.chatModels
            : []
    );

    return (
        entries.find(
            (entry) => {
                if (
                    typeof
                    v747EntryMatchesModel
                    === "function"
                ) {
                    return (
                        v747EntryMatchesModel(
                            entry,
                            model
                        )
                    );
                }

                const entryKeys = new Set(
                    [
                        entry?.id,
                        entry?.root,
                        entry?.mgai
                            ?.model_name,
                        entry?.mgai
                            ?.model_path,
                    ]
                        .map(
                            v747AuthorityNormalize
                        )
                        .filter(Boolean)
                );

                return [
                    model?.name,
                    model?.file_name,
                    model?.path,
                    model?.runtime_model_path,
                ]
                    .map(
                        v747AuthorityNormalize
                    )
                    .filter(Boolean)
                    .some(
                        (key) =>
                            entryKeys.has(key)
                    );
            }
        )
        || null
    );
}


function v747AuthorityConversationModel() {
    if (
        typeof
        v6CurrentConversationIdentity
        !== "function"
        || typeof
        v6RegistryModelForIdentity
        !== "function"
    ) {
        return null;
    }

    try {
        const identity = (
            v6CurrentConversationIdentity()
        );

        return (
            v6RegistryModelForIdentity(
                identity
            )
            || null
        );
    } catch {
        return null;
    }
}


function v747AuthorityPendingModel() {
    const registryId = String(
        state.chat
            ?.pendingRegistryId
        || ""
    );

    if (!registryId) {
        return null;
    }

    return (
        state.models.find(
            (model) =>
                String(
                    model.model_id || ""
                )
                === registryId
        )
        || null
    );
}


function v747AuthoritySignificantInstanceModel() {
    const instances = (
        Array.isArray(
            v747State.instances
        )
            ? [...v747State.instances]
            : []
    )
        .sort(
            (left, right) =>
                v747AuthorityTimestamp(right)
                - v747AuthorityTimestamp(left)
        );

    const significant = (
        instances.find(
            (instance) => {
                const status = String(
                    instance?.status || ""
                ).toLowerCase();

                const health = String(
                    instance?.health || ""
                ).toLowerCase();

                return (
                    [
                        "error",
                        "failed",
                        "crashed",
                        "starting",
                        "creating",
                        "provisioning",
                        "restarting",
                        "running",
                    ].includes(status)
                    || [
                        "unhealthy",
                        "starting",
                    ].includes(health)
                );
            }
        )
    );

    return (
        v747AuthorityModelForInstance(
            significant
        )
        || null
    );
}


function v747AuthoritySelectedModel() {
    /*
     * Prefer the model V7.4.7 already resolved.
     */
    if (
        typeof v747SelectedModel
        === "function"
    ) {
        try {
            const selected = (
                v747SelectedModel()
            );

            if (selected) {
                return selected;
            }
        } catch {
            /*
             * Continue through explicit
             * fallbacks below.
             */
        }
    }

    const pending = (
        v747AuthorityPendingModel()
    );

    if (pending) {
        return pending;
    }

    const activeEntry = (
        Array.isArray(
            v747State.chatModels
        )
            ? v747State.chatModels.find(
                (entry) =>
                    entry?.id
                    === state.chat?.modelId
            )
            : null
    );

    if (
        activeEntry
        && typeof
        v6RegistryModelForActive
        === "function"
    ) {
        const activeRegistry = (
            v6RegistryModelForActive(
                activeEntry
            )
        );

        if (activeRegistry) {
            return activeRegistry;
        }
    }

    const conversation = (
        v747AuthorityConversationModel()
    );

    if (conversation) {
        return conversation;
    }

    return (
        v747AuthoritySignificantInstanceModel()
    );
}


function v747AuthorityPhase(
    model,
) {
    if (!model) {
        return "idle";
    }

    /*
     * This is the only path to Ready.
     */
    const readyEntry = (
        v747AuthorityReadyEntry(
            model
        )
    );

    if (readyEntry) {
        if (
            state.chat?.generating
            && (
                !state.chat.modelId
                || readyEntry.id
                    === state.chat.modelId
            )
        ) {
            return "generating";
        }

        return "ready";
    }

    /*
     * From here downward the model is NOT
     * Chat-ready, regardless of container state.
     */

    const instance = (
        v747AuthorityLatestInstance(
            model
        )
    );

    const status = String(
        instance?.status || ""
    ).toLowerCase();

    const health = String(
        instance?.health || ""
    ).toLowerCase();

    if (
        [
            "error",
            "failed",
            "crashed",
        ].includes(status)
        || [
            "unhealthy",
            "error",
        ].includes(health)
    ) {
        return "error";
    }

    if (
        [
            "running",
            "healthy",
            "up",
        ].includes(status)
        || health === "healthy"
    ) {
        /*
         * Runtime exists, but the gateway
         * still does not advertise the model.
         */
        return "loading";
    }

    if (
        [
            "starting",
            "creating",
            "created",
            "pending",
            "provisioning",
            "restarting",
        ].includes(status)
        || [
            "starting",
            "pending",
        ].includes(health)
    ) {
        return "starting";
    }

    if (
        [
            "stopped",
            "exited",
            "missing",
            "removed",
        ].includes(status)
    ) {
        return "stopped";
    }

    /*
     * Existing V7.4.7 phase information may
     * refine non-ready states, but it is never
     * allowed to manufacture readiness.
     */
    if (
        typeof v747ModelPhase
        === "function"
    ) {
        try {
            const legacy = String(
                v747ModelPhase(model)
                || ""
            ).toLowerCase();

            if (
                [
                    "error",
                    "failed",
                    "crashed",
                    "unhealthy",
                ].includes(legacy)
            ) {
                return "error";
            }

            if (
                [
                    "loading",
                    "running",
                ].includes(legacy)
            ) {
                return "loading";
            }

            if (
                [
                    "starting",
                    "creating",
                    "created",
                    "pending",
                    "planning",
                    "preparing",
                ].includes(legacy)
            ) {
                return "starting";
            }
        } catch {
            /*
             * The local truth table below
             * remains authoritative.
             */
        }
    }

    return "stopped";
}


function v747AuthorityLabel(
    phase,
) {
    const labels = {
        idle:
            "No active model",

        starting:
            "Starting runtime",

        loading:
            "Loading model",

        ready:
            "Ready",

        generating:
            "Generating",

        error:
            "Error",

        stopped:
            "Ready to launch",
    };

    return (
        labels[phase]
        || "Unavailable"
    );
}


function v747AuthorityVariant(
    phase,
) {
    if (
        phase === "ready"
        || phase === "generating"
    ) {
        return "success";
    }

    if (phase === "error") {
        return "danger";
    }

    if (
        phase === "starting"
        || phase === "loading"
        || phase === "stopped"
    ) {
        return "warning";
    }

    return "";
}


function v747AuthorityDisplayName(
    model,
) {
    if (!model) {
        return "Select a model";
    }

    if (
        typeof v6ModelDisplayName
        === "function"
    ) {
        try {
            const value = (
                v6ModelDisplayName(
                    model
                )
            );

            if (value) {
                return value;
            }
        } catch {
            /*
             * Fall through.
             */
        }
    }

    return (
        model.name
        || model.file_name
        || model.id
        || "Selected model"
    );
}


function v747AuthorityGpuCount(
    model,
) {
    const ready = (
        v747AuthorityReadyEntry(
            model
        )
    );

    const instance = (
        v747AuthorityLatestInstance(
            model
        )
    );

    const devices = (
        ready?.mgai?.gpu_devices
        || ready?.gpu_devices
        || instance?.gpu_devices
        || instance?.metadata
            ?.gpu_devices
        || []
    );

    return Array.isArray(devices)
        ? devices.length
        : 0;
}


function v747AuthorityTriggerMeta(
    model,
    phase,
) {
    if (!model) {
        return (
            v747State.chatLoaded
                ? "Choose a local model"
                : "Checking model state…"
        );
    }

    const pieces = [
        v747AuthorityLabel(
            phase
        ),
    ];

    const gpuCount = (
        v747AuthorityGpuCount(
            model
        )
    );

    if (gpuCount > 0) {
        pieces.push(
            `${gpuCount} GPU${
                gpuCount === 1
                    ? ""
                    : "s"
            }`
        );
    }

    const ready = (
        v747AuthorityReadyEntry(
            model
        )
    );

    const quantization = (
        ready?.quantization
        || model.quantization
        || ""
    );

    if (quantization) {
        pieces.push(
            quantization
        );
    }

    return pieces.join(" · ");
}


function v747AuthorityApplyTrigger() {
    const trigger = byId(
        "chat-model-trigger"
    );

    if (!trigger) {
        return;
    }

    const model = (
        v747AuthoritySelectedModel()
    );

    const phase = (
        v747AuthorityPhase(
            model
        )
    );

    const name = (
        v747AuthorityDisplayName(
            model
        )
    );

    const title = (
        trigger.querySelector(
            ".model-trigger-copy strong"
        )
    );

    const subtitle = (
        trigger.querySelector(
            ".model-trigger-copy small"
        )
    );

    if (title) {
        title.textContent = name;
    }

    if (subtitle) {
        subtitle.textContent = (
            v747AuthorityTriggerMeta(
                model,
                phase
            )
        );
    }

    trigger.dataset.v747Phase = (
        phase
    );
}


function v747AuthoritySummaryMarkup(
    model,
    phase,
) {
    if (!model) {
        return `
            <div class="chat-model-summary-content">
                <span class="badge warning">
                    No active model
                </span>
            </div>
        `;
    }

    const pieces = [
        `
            <span
                class="badge ${
                    escapeHtml(
                        v747AuthorityVariant(
                            phase
                        )
                    )
                }"
            >
                ${escapeHtml(
                    v747AuthorityLabel(
                        phase
                    )
                )}
            </span>
        `,
    ];

    if (model.quantization) {
        pieces.push(`
            <span class="badge">
                ${escapeHtml(
                    model.quantization
                )}
            </span>
        `);
    }

    if (model.context_length) {
        pieces.push(`
            <span class="badge">
                ${escapeHtml(
                    formatContext(
                        model.context_length
                    )
                )}
                context
            </span>
        `);
    }

    return `
        <div class="chat-model-summary-content">
            ${pieces.join("")}
        </div>
    `;
}


function v747RenderChatModelSummaryAuthority() {
    const target = byId(
        "chat-model-summary"
    );

    if (!target) {
        return;
    }

    const model = (
        v747AuthoritySelectedModel()
    );

    const phase = (
        v747AuthorityPhase(
            model
        )
    );

    target.innerHTML = (
        v747AuthoritySummaryMarkup(
            model,
            phase
        )
    );

    v747AuthorityApplyTrigger();
}


function v747AuthorityEmptyCopy(
    model,
    phase,
) {
    const name = (
        v747AuthorityDisplayName(
            model
        )
    );

    if (!model) {
        return {
            title:
                "Choose a model to start chatting",

            detail:
                "Select a local model. The orchestrator will handle the runtime and GPU plan.",
        };
    }

    if (phase === "error") {
        return {
            title:
                `${name} could not start`,

            detail:
                "The runtime reported an error. Choose the model again to retry or open Instances for details.",
        };
    }

    if (phase === "starting") {
        return {
            title:
                `Starting ${name}`,

            detail:
                "Preparing the runtime and model. Chat will unlock when the model server becomes ready.",
        };
    }

    if (phase === "loading") {
        return {
            title:
                `Loading ${name}`,

            detail:
                "The runtime is active. Waiting for the model server to become ready for Chat.",
        };
    }

    if (phase === "ready") {
        return {
            title:
                `Chat with ${name}`,

            detail:
                "The model is ready. Send a message below.",
        };
    }

    if (phase === "generating") {
        return {
            title:
                `Generating with ${name}`,

            detail:
                "The response is being generated.",
        };
    }

    return {
        title:
            `${name} is not running`,

        detail:
            "This conversation keeps its model identity. Start the model to continue.",
    };
}


function v747AuthorityApplyEmptyState() {
    const empty = (
        document.querySelector(
            "#page-chat .chat-empty-state"
        )
    );

    if (!empty) {
        return;
    }

    const model = (
        v747AuthoritySelectedModel()
    );

    const phase = (
        v747AuthorityPhase(
            model
        )
    );

    const copy = (
        v747AuthorityEmptyCopy(
            model,
            phase
        )
    );

    const title = (
        empty.querySelector(
            "strong"
        )
        || empty.querySelector(
            "h1, h2, h3"
        )
    );

    const detail = (
        empty.querySelector(
            "p"
        )
    );

    if (title) {
        title.textContent = (
            copy.title
        );
    }

    if (detail) {
        detail.textContent = (
            copy.detail
        );
    }

    empty.dataset.v747Phase = (
        phase
    );
}


function v747AuthoritySyncLifecycle() {
    if (
        typeof v741SetLifecycle
        !== "function"
        || typeof v741ChatExperience
        === "undefined"
        || state.chat?.generating
    ) {
        return;
    }

    const model = (
        v747AuthoritySelectedModel()
    );

    const phase = (
        v747AuthorityPhase(
            model
        )
    );

    const modelName = (
        v747AuthorityDisplayName(
            model
        )
    );

    const current = String(
        v741ChatExperience.phase
        || "idle"
    ).toLowerCase();

    if (phase === "error") {
        if (current !== "error") {
            v741SetLifecycle(
                "error",
                {
                    modelName,
                    detail:
                        "The runtime reported an error. Open Instances for details.",
                }
            );
        }

        return;
    }

    if (
        phase === "loading"
        || phase === "starting"
    ) {
        if (current !== "loading") {
            v741SetLifecycle(
                "loading",
                {
                    modelName,
                    detail:
                        phase === "starting"
                            ? "Starting the runtime. Waiting for the model server."
                            : "Runtime started. Waiting for the model server to become ready.",
                }
            );
        }

        return;
    }

    if (
        phase === "ready"
        && [
            "planning",
            "loading",
        ].includes(current)
    ) {
        v741SetLifecycle(
            "ready",
            {
                modelName,
                autoHideMs: 1400,
            }
        );

        return;
    }

    if (
        (
            phase === "stopped"
            || phase === "idle"
        )
        && [
            "planning",
            "loading",
            "ready",
        ].includes(current)
    ) {
        v741SetLifecycle(
            "idle"
        );
    }
}


function v747AuthoritySyncCoreChatState() {
    if (!v747State.chatLoaded) {
        return;
    }

    const authoritative = (
        Array.isArray(
            v747State.chatModels
        )
            ? [...v747State.chatModels]
            : []
    );

    state.chatModels = authoritative;
    state.loaded.chatModels = true;

    if (
        state.chat?.modelId
        && !authoritative.some(
            (model) =>
                model.id
                === state.chat.modelId
        )
    ) {
        /*
         * Clear only live selection.
         * Conversation/session identity is retained separately.
         */
        state.chat.modelId = "";
    }
}


function v747AuthorityApplySurfaces() {
    v747RenderChatModelSummaryAuthority();
    v747AuthorityApplyTrigger();
    v747AuthorityApplyEmptyState();
    v747AuthoritySyncLifecycle();
}


/*
 * Replace the old Chat summary renderer itself.
 *
 * This is the missing ownership boundary that allowed
 * older renderers to paint stale readiness after V7.4.7.
 */
renderChatModelSummary = function
renderChatModelSummaryV747Authority() {
    v747RenderChatModelSummaryAuthority();
    v747AuthorityApplyEmptyState();
    v747AuthoritySyncLifecycle();
};


/*
 * Keep V7.4.7's existing Chat work, then make the
 * canonical renderer the final writer.
 */
const v747ApplyChatBeforeAuthority = (
    v747ApplyChat
);

v747ApplyChat = function
v747ApplyChatAuthoritative() {
    v747AuthoritySyncCoreChatState();

    v747ApplyChatBeforeAuthority();

    v747AuthorityApplySurfaces();
};


/*
 * A normal message rerender can recreate the empty state.
 * Re-apply canonical text immediately afterward.
 */
const v747RenderMessagesBeforeAuthority = (
    renderChatMessages
);

renderChatMessages = function
renderChatMessagesV747Authority() {
    v747RenderMessagesBeforeAuthority();

    v747AuthorityApplyEmptyState();
    v747AuthorityApplyTrigger();
};


/*
 * Apply once after the current script finishes loading.
 * Existing V7.4.7 refreshes remain the only network polling source.
 */
window.setTimeout(
    () => {
        v747AuthoritySyncCoreChatState();
        v747AuthorityApplySurfaces();
    },
    0
);

/* V747_RENDERER_AUTHORITY END */

/* UNIFIED_UI_STATE_V7_4_7_CONTROLLER END */
