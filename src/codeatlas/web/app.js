const state = {
  repositories: [],
  activeId: null,
  history: [],
  sending: false,
  currentJobId: null,
  lastSourceText: "",
};

const elements = {
  runtimeStatus: document.querySelector("#runtimeStatus"),
  addRepositoryForm: document.querySelector("#addRepositoryForm"),
  repositoryPath: document.querySelector("#repositoryPath"),
  repositoryList: document.querySelector("#repositoryList"),
  repositoryEmpty: document.querySelector("#repositoryEmpty"),
  refreshRepositories: document.querySelector("#refreshRepositories"),
  activeRepositoryName: document.querySelector("#activeRepositoryName"),
  activeRepositoryPath: document.querySelector("#activeRepositoryPath"),
  reindexButton: document.querySelector("#reindexButton"),
  deleteButton: document.querySelector("#deleteButton"),
  jobCard: document.querySelector("#jobCard"),
  jobPhase: document.querySelector("#jobPhase"),
  jobDetail: document.querySelector("#jobDetail"),
  jobProgress: document.querySelector("#jobProgress"),
  cancelJobButton: document.querySelector("#cancelJobButton"),
  messages: document.querySelector("#messages"),
  welcomeCard: document.querySelector("#welcomeCard"),
  chatForm: document.querySelector("#chatForm"),
  questionInput: document.querySelector("#questionInput"),
  sendButton: document.querySelector("#sendButton"),
  composerHint: document.querySelector("#composerHint"),
  evidenceList: document.querySelector("#evidenceList"),
  auditBadge: document.querySelector("#auditBadge"),
  sourceTitle: document.querySelector("#sourceTitle"),
  sourceMeta: document.querySelector("#sourceMeta"),
  sourceView: document.querySelector("#sourceView"),
  copySourceButton: document.querySelector("#copySourceButton"),
  toast: document.querySelector("#toast"),
};

const terminalJobStatuses = new Set(["completed", "failed", "cancelled"]);
const statusLabels = {
  registered: "待索引",
  ready: "可问答",
  queued: "排队中",
  running: "索引中",
  failed: "失败",
  cancelled: "已取消",
  missing: "路径失效",
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      message = payload.detail || message;
    } catch (_) {
      // Keep the HTTP error when the body is not JSON.
    }
    throw new Error(message);
  }
  return response.json();
}

function activeRepository() {
  return state.repositories.find((repository) => repository.id === state.activeId) || null;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const order = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** order).toFixed(order ? 1 : 0)} ${units[order]}`;
}

function showToast(message, isError = false) {
  elements.toast.textContent = message;
  elements.toast.classList.toggle("error", isError);
  elements.toast.classList.add("visible");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => elements.toast.classList.remove("visible"), 3200);
}

async function checkHealth() {
  try {
    await api("/health");
    elements.runtimeStatus.classList.add("online");
    elements.runtimeStatus.lastElementChild.textContent = "本地服务已连接";
  } catch (error) {
    elements.runtimeStatus.classList.remove("online");
    elements.runtimeStatus.lastElementChild.textContent = "本地服务不可用";
  }
}

async function loadRepositories({ quiet = false } = {}) {
  try {
    const payload = await api("/repositories");
    state.repositories = payload.repositories;
    if (state.activeId && !state.repositories.some((item) => item.id === state.activeId)) {
      state.activeId = null;
      state.history = [];
    }
    if (!state.activeId && state.repositories.length) {
      state.activeId = state.repositories[0].id;
    }
    renderRepositories();
    renderActiveRepository();
  } catch (error) {
    if (!quiet) showToast(error.message, true);
  }
}

function renderRepositories() {
  elements.repositoryList.replaceChildren();
  elements.repositoryEmpty.classList.toggle("hidden", state.repositories.length > 0);
  state.repositories.forEach((repository) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `repository-card${repository.id === state.activeId ? " active" : ""}`;
    card.addEventListener("click", () => selectRepository(repository.id));

    const header = document.createElement("div");
    header.className = "repository-card-header";
    const name = document.createElement("strong");
    name.textContent = repository.name;
    const status = document.createElement("span");
    status.className = `repo-status ${repository.status}`;
    status.textContent = statusLabels[repository.status] || repository.status;
    header.append(name, status);

    const path = document.createElement("span");
    path.className = "repository-path";
    path.textContent = repository.root_path;
    path.title = repository.root_path;

    const stats = document.createElement("div");
    stats.className = "repository-stats";
    stats.innerHTML = `<span>${repository.file_count} files</span><span>${repository.chunk_count} chunks</span><span>${formatBytes(repository.total_bytes)}</span>`;
    card.append(header, path, stats);
    elements.repositoryList.append(card);
  });
}

function selectRepository(repositoryId) {
  if (state.activeId !== repositoryId) {
    state.activeId = repositoryId;
    state.history = [];
    resetConversation();
  }
  renderRepositories();
  renderActiveRepository();
}

function renderActiveRepository() {
  const repository = activeRepository();
  if (!repository) {
    elements.activeRepositoryName.textContent = "选择一个代码仓库";
    elements.activeRepositoryPath.textContent = "索引完成后即可开始多轮问答";
    setComposerEnabled(false);
    elements.reindexButton.disabled = true;
    elements.deleteButton.disabled = true;
    elements.jobCard.classList.add("hidden");
    return;
  }

  elements.activeRepositoryName.textContent = repository.name;
  elements.activeRepositoryPath.textContent = repository.root_path;
  elements.reindexButton.disabled = Boolean(repository.active_job) || !repository.source_exists;
  elements.deleteButton.disabled = Boolean(repository.active_job);
  setComposerEnabled(repository.status === "ready" && !state.sending);
  renderJob(repository.active_job, repository.latest_job);
}

function renderJob(activeJob, latestJob) {
  const job = activeJob || (latestJob?.status === "failed" ? latestJob : null);
  if (!job || (terminalJobStatuses.has(job.status) && job.status !== "failed")) {
    elements.jobCard.classList.add("hidden");
    state.currentJobId = null;
    return;
  }
  state.currentJobId = job.id;
  elements.jobCard.classList.remove("hidden");
  elements.jobCard.classList.toggle("failed", job.status === "failed");
  elements.jobPhase.textContent = job.status === "failed" ? "索引失败" : `索引阶段：${job.phase}`;
  const detail = job.error || job.current_file || `${job.processed_files} / ${job.discovered_files || "?"} files`;
  elements.jobDetail.textContent = detail;
  elements.jobProgress.style.width = `${job.status === "failed" ? 100 : Math.max(2, job.progress * 100)}%`;
  elements.cancelJobButton.classList.toggle("hidden", job.status === "failed");
  elements.cancelJobButton.disabled = job.cancel_requested;
  elements.cancelJobButton.textContent = job.cancel_requested ? "正在取消" : "取消任务";
}

function setComposerEnabled(enabled) {
  elements.questionInput.disabled = !enabled;
  elements.sendButton.disabled = !enabled;
  elements.questionInput.placeholder = enabled
    ? "询问当前仓库的实现、调用链或错误处理…"
    : "选择已完成索引的仓库后开始提问…";
}

function resetConversation() {
  [...elements.messages.querySelectorAll(".message")].forEach((message) => message.remove());
  elements.welcomeCard.classList.remove("hidden");
  renderEvidence([]);
  setAudit("等待回答", "neutral");
  resetSourcePreview();
}

function addMessage(role, text, { provisional = false } = {}) {
  elements.welcomeCard.classList.add("hidden");
  const message = document.createElement("article");
  message.className = `message ${role}${provisional ? " provisional" : ""}`;
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : "CodeAtlas";
  const content = document.createElement("div");
  content.className = "message-content";
  content.textContent = text;
  message.append(label, content);
  elements.messages.append(message);
  elements.messages.scrollTop = elements.messages.scrollHeight;
  return { message, content };
}

function renderAnswerContent(container, text) {
  container.replaceChildren();
  const pattern = /\[\[([^\[\]\r\n]+):(\d+)-(\d+)\]\]/g;
  let opening = "";
  for (const line of text.match(/[^\r\n]*(?:\r\n|\r|\n|$)/g) || []) {
    if (!line) continue;
    const fence = /^ {0,3}(`{3,}|~{3,})([^\r\n]*)/.exec(line);
    if (opening) {
      container.append(document.createTextNode(line));
      if (fence && fence[1].startsWith(opening) && !fence[2].trim()) opening = "";
      continue;
    }
    if (fence && (fence[1].startsWith("~") || !fence[2].includes("`"))) {
      opening = fence[1];
      container.append(document.createTextNode(line));
      continue;
    }
    let cursor = 0;
    for (const match of line.matchAll(pattern)) {
      container.append(document.createTextNode(line.slice(cursor, match.index)));
      const button = document.createElement("button");
      button.type = "button";
      button.className = "citation-button";
      button.textContent = match[0];
      const marker = match[1] + ":" + match[2] + "-" + match[3];
      button.addEventListener("click", () => openCitation(marker));
      container.append(button);
      cursor = match.index + match[0].length;
    }
    container.append(document.createTextNode(line.slice(cursor)));
  }
}

function renderEvidence(citations) {
  elements.evidenceList.replaceChildren();
  if (!citations.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "本轮尚无召回证据。";
    elements.evidenceList.append(empty);
    return;
  }
  citations.forEach((citation, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "evidence-item";
    button.textContent = `${index + 1}. ${citation}`;
    button.title = citation;
    button.addEventListener("click", () => openCitation(citation));
    elements.evidenceList.append(button);
  });
}

function setAudit(text, stateName) {
  elements.auditBadge.textContent = text;
  elements.auditBadge.className = `audit-badge ${stateName}`;
}

async function openCitation(citation) {
  const repository = activeRepository();
  if (!repository) return;
  const match = /^(.*):(\d+)-(\d+)$/.exec(citation);
  if (!match) {
    showToast(`无法解析引用：${citation}`, true);
    return;
  }
  const params = new URLSearchParams({
    path: match[1],
    start_line: match[2],
    end_line: match[3],
    context_lines: "4",
  });
  try {
    const payload = await api(`/repositories/${repository.id}/source?${params}`);
    renderSource(payload);
  } catch (error) {
    showToast(error.message, true);
  }
}

function renderSource(payload) {
  elements.sourceTitle.textContent = payload.path.split("/").pop();
  elements.sourceMeta.textContent = `${payload.path} · lines ${payload.start_line}-${payload.end_line}`;
  const table = document.createElement("table");
  table.className = "code-table";
  const body = document.createElement("tbody");
  payload.lines.forEach((line) => {
    const row = document.createElement("tr");
    if (line.number >= payload.highlight_start && line.number <= payload.highlight_end) {
      row.classList.add("highlight");
    }
    const number = document.createElement("td");
    number.className = "line-number";
    number.textContent = line.number;
    const code = document.createElement("td");
    code.className = "line-code";
    code.textContent = line.text || " ";
    row.append(number, code);
    body.append(row);
  });
  table.append(body);
  elements.sourceView.replaceChildren(table);
  state.lastSourceText = payload.lines.map((line) => line.text).join("\n");
  elements.copySourceButton.classList.remove("hidden");
}

function resetSourcePreview() {
  elements.sourceTitle.textContent = "源码预览";
  elements.sourceMeta.textContent = "点击回答中的引用查看上下文";
  elements.sourceView.innerHTML = '<div class="source-placeholder"><span>{ }</span><p>选择一条引用后显示带行号的代码。</p></div>';
  elements.copySourceButton.classList.add("hidden");
  state.lastSourceText = "";
}

function parseSseBlock(block) {
  let event = "message";
  const data = [];
  block.split("\n").forEach((line) => {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    if (line.startsWith("data:")) data.push(line.slice(5).trim());
  });
  if (!data.length) return null;
  return { event, data: JSON.parse(data.join("\n")) };
}

async function streamQuestion(query, history, assistant) {
  const repository = activeRepository();
  const response = await fetch("/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      repository: repository.root_path,
      query,
      top_k: 8,
      history,
    }),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || `${response.status} ${response.statusText}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult = null;
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done }).replaceAll("\r\n", "\n");
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const parsed = parseSseBlock(block);
      if (!parsed) continue;
      if (parsed.event === "evidence") {
        renderEvidence(parsed.data.citations || []);
        assistant.content.textContent = "正在生成并校验代码引用…";
      } else if (parsed.event === "done") {
        finalResult = parsed.data;
        assistant.message.classList.remove("provisional");
        assistant.message.classList.toggle("refused", !parsed.data.grounded);
        renderAnswerContent(assistant.content, parsed.data.answer);
        setAudit(
          parsed.data.grounded ? "引用已验证" : `已拒答 · ${parsed.data.refusal_reason}`,
          parsed.data.grounded ? "verified" : "refused",
        );
      } else if (parsed.event === "error") {
        throw new Error(parsed.data.message || "流式回答失败");
      }
    }
    if (done) break;
  }
  if (finalResult === null) throw new Error("连接已结束，未收到校验结果");
  return finalResult;
}

async function submitQuestion(query) {
  const repository = activeRepository();
  if (!repository || state.sending || !query.trim()) return;
  const priorHistory = [...state.history];
  state.sending = true;
  setComposerEnabled(false);
  elements.composerHint.textContent = "正在检索并生成回答，引用校验后显示正文";
  addMessage("user", query.trim());
  const assistant = addMessage("assistant", "正在检索代码证据…", { provisional: true });
  renderEvidence([]);
  setAudit("生成中", "neutral");
  try {
    const result = await streamQuestion(query.trim(), priorHistory, assistant);
    if (result?.grounded) {
      state.history.push({ role: "user", content: query.trim() });
      state.history.push({ role: "assistant", content: result.answer });
    }
  } catch (error) {
    assistant.message.classList.remove("provisional");
    assistant.message.classList.add("refused");
    assistant.content.textContent = `请求失败：${error.message}`;
    setAudit("请求失败", "refused");
    showToast(error.message, true);
  } finally {
    state.sending = false;
    elements.composerHint.textContent = "回答仅使用本次召回的代码证据";
    renderActiveRepository();
    elements.questionInput.focus();
  }
}

elements.addRepositoryForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const path = elements.repositoryPath.value.trim();
  if (!path) return;
  const button = elements.addRepositoryForm.querySelector('button[type="submit"]');
  button.disabled = true;
  try {
    const repository = await api("/repositories", {
      method: "POST",
      body: JSON.stringify({ path, start_index: true }),
    });
    elements.repositoryPath.value = "";
    state.activeId = repository.id;
    state.history = [];
    resetConversation();
    await loadRepositories({ quiet: true });
    showToast("仓库已添加，后台索引已启动");
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = false;
  }
});

elements.chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = elements.questionInput.value;
  elements.questionInput.value = "";
  await submitQuestion(query);
});

elements.questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    elements.chatForm.requestSubmit();
  }
});

elements.reindexButton.addEventListener("click", async () => {
  const repository = activeRepository();
  if (!repository) return;
  try {
    await api(`/repositories/${repository.id}/index`, { method: "POST", body: "{}" });
    await loadRepositories({ quiet: true });
    showToast("增量索引任务已提交");
  } catch (error) {
    showToast(error.message, true);
  }
});

elements.deleteButton.addEventListener("click", async () => {
  const repository = activeRepository();
  if (!repository) return;
  const confirmed = window.confirm(
    `仅删除 CodeAtlas 中的索引“${repository.name}”？\n\n本地源码目录不会被删除。`,
  );
  if (!confirmed) return;
  try {
    await api(`/repositories/${repository.id}`, { method: "DELETE", body: "{}" });
    state.activeId = null;
    state.history = [];
    resetConversation();
    await loadRepositories({ quiet: true });
    showToast("索引已删除，本地源码未改动");
  } catch (error) {
    showToast(error.message, true);
  }
});

elements.cancelJobButton.addEventListener("click", async () => {
  if (!state.currentJobId) return;
  try {
    await api(`/index/jobs/${state.currentJobId}/cancel`, { method: "POST", body: "{}" });
    await loadRepositories({ quiet: true });
  } catch (error) {
    showToast(error.message, true);
  }
});

elements.refreshRepositories.addEventListener("click", () => loadRepositories());

elements.copySourceButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(state.lastSourceText);
    showToast("代码已复制");
  } catch (_) {
    showToast("无法访问剪贴板", true);
  }
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    elements.questionInput.value = button.dataset.prompt;
    elements.questionInput.focus();
  });
});

async function refreshLoop() {
  await loadRepositories({ quiet: true });
  window.setTimeout(refreshLoop, state.repositories.some((item) => item.active_job) ? 1200 : 4000);
}

checkHealth();
loadRepositories();
window.setTimeout(refreshLoop, 1500);
