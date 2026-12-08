const API_BASE = "";

let conversationId = null;
let accessToken = null;
let currentUser = null;

const loginScreen = document.getElementById("login-screen");
const appShell = document.getElementById("app-shell");
const loginForm = document.getElementById("login-form");
const loginButton = document.getElementById("login-button");
const loginError = document.getElementById("login-error");

const messages = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const messageInput = document.getElementById("message-input");
const sendButton = document.getElementById("send-button");
const conversationIdDisplay = document.getElementById("conversation-id");
const copyConversationButton = document.getElementById("copy-conversation-id");


function updateConversationId(id) {
    conversationId = id;

    if (conversationIdDisplay) {
        conversationIdDisplay.textContent =
            id || "Not created yet";
    }
}


function addMessage(text, role) {
    const welcome = messages.querySelector(".welcome-message");

    if (welcome) {
        welcome.remove();
    }

    const item = document.createElement("div");

    item.className = `message ${role}`;
    item.textContent = String(text ?? "");

    messages.appendChild(item);
    messages.scrollTop = messages.scrollHeight;
}


function showLogin() {
    accessToken = null;
    currentUser = null;
    conversationId = null;

    appShell.hidden = true;
    loginScreen.hidden = false;

    loginForm.reset();
    loginError.textContent = "";

    document.getElementById("login-username").focus();
}


function showApplication(user) {
    currentUser = user;

    loginScreen.hidden = true;
    appShell.hidden = false;

    document.getElementById("current-user").textContent =
        user.username;

    document.getElementById("current-role").textContent =
        `(${user.role})`;

    const isAdmin = user.role === "admin";
    const isAnalyst = user.role === "analyst";
    const canChat = isAdmin || isAnalyst;

    document.getElementById("new-chat").hidden = !canChat;

    document.querySelector('[data-view="chat"]').hidden = !canChat;

    checkApi();

    if (!canChat) {
        showView("approvals");
    } else {
        showView("chat");
    }
}


async function apiRequest(path, options = {}) {
    const headers = {
        ...(options.headers || {})
    };

    if (options.body && !(options.body instanceof FormData)) {
        headers["Content-Type"] = "application/json";
    }

    if (accessToken) {
        headers["Authorization"] = `Bearer ${accessToken}`;
    }

    const response = await fetch(`${API_BASE}${path}`, {
        ...options,
        headers
    });

    const data = await response.json().catch(() => ({}));

    if (response.status === 401 && accessToken) {
        showLogin();
        throw new Error("Your session has expired. Please sign in again.");
    }

    if (!response.ok) {
        throw new Error(
            data.detail || `Request failed (${response.status})`
        );
    }

    return data;
}


loginForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    loginError.textContent = "";
    loginButton.disabled = true;
    loginButton.textContent = "Signing in...";

    const username = document.getElementById(
        "login-username"
    ).value.trim();

    const password = document.getElementById(
        "login-password"
    ).value;

    try {
        const result = await apiRequest(
            "/api/v1/auth/login",
            {
                method: "POST",
                body: JSON.stringify({
                    username,
                    password
                })
            }
        );

        accessToken = result.access_token;

        const user = await apiRequest("/api/v1/auth/me");

        showApplication(user);

    } catch (error) {
        accessToken = null;
        currentUser = null;

        loginError.textContent = error.message;

    } finally {
        loginButton.disabled = false;
        loginButton.textContent = "Sign in";
    }
});


document.getElementById("logout-button").addEventListener(
    "click",
    () => {
        showLogin();
    }
);


async function checkApi() {
    const status = document.getElementById("api-status");
    const dot = document.querySelector(".status-dot");

    try {
        await apiRequest("/health");

        status.textContent = "Online";
        dot.style.background = "#22c55e";

    } catch (error) {
        status.textContent = "Offline";
        dot.style.background = "#ef4444";

        console.error("API health check failed:", error);
    }
}


chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (!currentUser ||
        !["admin", "analyst"].includes(currentUser.role)) {
        return;
    }

    const message = messageInput.value.trim();

    if (!message) {
        return;
    }

    addMessage(message, "user");

    messageInput.value = "";

    sendButton.disabled = true;
    sendButton.textContent = "Thinking...";

    try {
        const result = await apiRequest(
            "/api/v1/conversations",
            {
                method: "POST",
                body: JSON.stringify({
                    message,
                    conversation_id: conversationId,
                    max_steps: 15
                })
            }
        );

        if (result.conversation_id) {
            updateConversationId(result.conversation_id);
        }

        const answer =
            result.final_answer ||
            result.answer ||
            result.response ||
            result.message ||
            JSON.stringify(result, null, 2);

        addMessage(answer, "assistant");

        if (result.status === "AWAITING_APPROVAL") {
            addMessage(
                "This operation requires human approval. Open the Approvals section to review it.",
                "assistant"
            );
        }

    } catch (error) {
        console.error("Chat request failed:", error);

        addMessage(
            `Error: ${error.message}`,
            "assistant"
        );

    } finally {
        sendButton.disabled = false;
        sendButton.textContent = "Send";

        if (accessToken) {
            messageInput.focus();
        }
    }
});

function showView(viewName) {
    if (
        viewName === "chat" &&
        currentUser &&
        currentUser.role === "viewer"
    ) {
        return;
    }

    document.querySelectorAll(".view").forEach(view => {
        view.classList.remove("active");
    });

    document.querySelectorAll(".nav-item").forEach(button => {
        button.classList.toggle(
            "active",
            button.dataset.view === viewName
        );
    });

    const targetView = document.getElementById(
        `${viewName}-view`
    );

    if (!targetView) {
        console.error("View not found:", viewName);
        return;
    }

    targetView.classList.add("active");

    const titles = {
        chat: "AI Assistant",
        approvals: "Approval Dashboard",
        history: "Conversation History"
    };

    document.getElementById("page-title").textContent =
        titles[viewName] || "Enterprise AI Platform";

    if (viewName === "approvals") {
        loadApprovals();
    }
}


document.querySelectorAll(".nav-item").forEach(button => {
    button.addEventListener("click", () => {
        showView(button.dataset.view);
    });
});

document.getElementById("new-chat").addEventListener(
    "click",
    () => {
        updateConversationId(null);

        messages.replaceChildren();

        const welcome = document.createElement("div");
        welcome.className = "welcome-message";

        const icon = document.createElement("div");
        icon.className = "welcome-icon";
        icon.textContent = "✦";

        const heading = document.createElement("h2");
        heading.textContent = "How can I help you today?";

        const paragraph = document.createElement("p");
        paragraph.textContent =
            "Start a new enterprise AI conversation.";

        welcome.append(icon, heading, paragraph);
        messages.appendChild(welcome);

        showView("chat");
    }
);

async function loadApprovals() {
    const list = document.getElementById("approvals-list");
    const count = document.getElementById("approval-count");

    list.textContent = "Loading approvals...";

    try {
        const result = await apiRequest(
            "/api/v1/approvals/pending"
        );

        const approvals = result.approvals || [];

        count.textContent =
            `${result.count ?? approvals.length} pending`;

        list.replaceChildren();

        if (approvals.length === 0) {
            list.textContent = "There are no pending approvals.";
            return;
        }

        approvals.forEach(approval => {
            const card = document.createElement("article");
            card.className = "approval-card";

            const heading = document.createElement("h3");
            heading.textContent =
                `Tool: ${approval.tool_name || "Unknown"}`;

            const details = document.createElement("p");
            details.textContent =
                `Risk: ${approval.risk_level || "Not specified"} | ` +
                `Status: ${approval.status || "Pending"}`;

            const inputTitle = document.createElement("p");
            inputTitle.textContent = "Requested tool input:";

            const input = document.createElement("pre");
            input.textContent = JSON.stringify(
                approval.tool_input || {},
                null,
                2
            );

            card.append(
                heading,
                details,
                inputTitle,
                input
            );

            if (currentUser && currentUser.role === "admin") {
                const reason = document.createElement("input");

                reason.placeholder = "Decision reason (optional)";
                reason.maxLength = 1000;

                const actions = document.createElement("div");
                actions.className = "approval-actions";

                const approve = document.createElement("button");
                approve.className = "approve-button";
                approve.textContent = "Approve";

                const reject = document.createElement("button");
                reject.className = "reject-button";
                reject.textContent = "Reject";

                approve.addEventListener("click", () => {
                    decideApproval(
                        approval.approval_id,
                        true,
                        reason.value
                    );
                });

                reject.addEventListener("click", () => {
                    decideApproval(
                        approval.approval_id,
                        false,
                        reason.value
                    );
                });

                actions.append(approve, reject);
                card.append(reason, actions);
            }

            list.appendChild(card);
        });

    } catch (error) {
        console.error("Approval loading failed:", error);

        list.textContent =
            `Could not load approvals: ${error.message}`;
    }
}


async function decideApproval(
    approvalId,
    approved,
    reason
) {
    if (!currentUser || currentUser.role !== "admin") {
        alert("Only administrators can decide approvals.");
        return;
    }

    const action = approved ? "approve" : "reject";

    if (!confirm(
        `Are you sure you want to ${action} this request?`
    )) {
        return;
    }

    try {
        const result = await apiRequest(
            `/api/v1/approvals/${approvalId}/decision`,
            {
                method: "POST",
                body: JSON.stringify({
                    approved,
                    decision_reason: reason.trim() || null,
                    max_steps: 15
                })
            }
        );

        alert(
            `Decision processed. Status: ${result.status || "Completed"}`
        );

        await loadApprovals();

    } catch (error) {
        console.error("Approval decision failed:", error);

        alert(
            `Approval decision failed: ${error.message}`
        );
    }
}

document.getElementById("history-form").addEventListener(
    "submit",
    async (event) => {
        event.preventDefault();

        const id = document.getElementById(
            "history-id"
        ).value.trim();

        const output = document.getElementById(
            "history-result"
        );

        if (!id) {
            output.textContent =
                "Please enter a conversation ID.";
            return;
        }

        output.textContent = "Loading conversation...";

        try {
            const result = await apiRequest(
                `/api/v1/conversations/${encodeURIComponent(id)}`
            );

            output.replaceChildren();

            const heading = document.createElement("h3");
            heading.textContent =
                result.conversation?.title || "Conversation";

            const idText = document.createElement("p");
            idText.textContent = `ID: ${id}`;

            output.append(heading, idText);

            (result.messages || []).forEach(message => {
                const card = document.createElement("article");
                card.className = "history-card";

                const role = document.createElement("strong");
                role.textContent = message.role || "Message";

                const content = document.createElement("p");
                content.textContent = message.content || "";

                card.append(role, content);
                output.appendChild(card);
            });

            updateConversationId(id);

            if (currentUser &&
                ["admin", "analyst"].includes(currentUser.role)) {
                addMessage(
                    `Loaded conversation ${id}. You can continue chatting.`,
                    "assistant"
                );

                showView("chat");
            }

        } catch (error) {
            console.error(
                "Conversation history loading failed:",
                error
            );

            output.textContent =
                `Could not load conversation: ${error.message}`;
        }
    }
);

document.getElementById("refresh-button").addEventListener(
    "click",
    async () => {
        await checkApi();

        const approvalsView = document.getElementById(
            "approvals-view"
        );

        if (approvalsView.classList.contains("active")) {
            await loadApprovals();
        }
    }
);

if (copyConversationButton) {
    copyConversationButton.addEventListener("click", async () => {
        if (!conversationId) {
            alert("No conversation ID available.");
            return;
        }

        try {
            await navigator.clipboard.writeText(conversationId);
            alert("Conversation ID copied!");

        } catch (error) {
            alert("Unable to copy Conversation ID.");
        }
    });
}

document.addEventListener("DOMContentLoaded", () => {
    showLogin();
    checkApi();
});
