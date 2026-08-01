document.addEventListener("DOMContentLoaded", () => {
  // DOM Elements
  const html = document.documentElement;
  const themeToggleBtn = document.getElementById("theme-toggle");
  const sidebar = document.getElementById("sidebar");
  const toggleSidebarBtn = document.getElementById("toggle-sidebar-btn");
  const closeSidebarBtn = document.getElementById("close-sidebar-btn");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const uploadStatus = document.getElementById("upload-status");
  const documentList = document.getElementById("document-list");
  const docCountBadge = document.getElementById("doc-count-badge");
  const chatStream = document.getElementById("chat-stream");
  const emptyState = document.getElementById("empty-state");
  const chatForm = document.getElementById("chat-form");
  const userInput = document.getElementById("user-input");
  const sendBtn = document.getElementById("send-btn");
  const errorBanner = document.getElementById("error-banner");
  const errorText = document.getElementById("error-text");
  const closeErrorBtn = document.getElementById("close-error-btn");

  let chatHistory = [];

  // ----------------------------------------------------
  // 1. Theme Management (Light / Dark)
  // ----------------------------------------------------
  function initTheme() {
    const savedTheme = localStorage.getItem("legal_rag_theme");
    if (savedTheme === "dark" || savedTheme === "light") {
      setTheme(savedTheme);
    } else {
      const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
      setTheme(prefersDark ? "dark" : "light");
    }
  }

  function setTheme(theme) {
    html.setAttribute("data-theme", theme);
    localStorage.setItem("legal_rag_theme", theme);
  }

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", (e) => {
      e.preventDefault();
      const currentTheme = html.getAttribute("data-theme");
      const newTheme = currentTheme === "dark" ? "light" : "dark";
      setTheme(newTheme);
    });
  }

  // ----------------------------------------------------
  // 2. Sidebar & Mobile Toggle
  // ----------------------------------------------------
  if (toggleSidebarBtn) {
    toggleSidebarBtn.addEventListener("click", (e) => {
      e.preventDefault();
      sidebar.classList.toggle("open");
    });
  }
  if (closeSidebarBtn) {
    closeSidebarBtn.addEventListener("click", (e) => {
      e.preventDefault();
      sidebar.classList.remove("open");
    });
  }

  // ----------------------------------------------------
  // 3. Error Banner
  // ----------------------------------------------------
  function showError(message) {
    errorText.textContent = message;
    errorBanner.classList.remove("hidden");
  }

  function hideError() {
    errorBanner.classList.add("hidden");
  }

  if (closeErrorBtn) {
    closeErrorBtn.addEventListener("click", (e) => {
      e.preventDefault();
      hideError();
    });
  }

  // ----------------------------------------------------
  // 4. File Upload (Drag & Drop + File Input)
  // ----------------------------------------------------
  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      uploadFiles(e.target.files);
    }
  });

  async function uploadFiles(files) {
    hideError();
    const formData = new FormData();
    let pdfCount = 0;

    for (let i = 0; i < files.length; i++) {
      if (files[i].name.toLowerCase().endsWith(".pdf")) {
        formData.append("files", files[i]);
        pdfCount++;
      }
    }

    if (pdfCount === 0) {
      showError("Please select valid PDF documents.");
      return;
    }

    uploadStatus.classList.remove("hidden");
    uploadStatus.textContent = `Indexing ${pdfCount} file(s)…`;

    try {
      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || "Failed to upload document(s).");
      }

      const data = await response.json();
      uploadStatus.textContent = `Successfully indexed files!`;
      setTimeout(() => uploadStatus.classList.add("hidden"), 3000);

      fetchDocuments();
    } catch (err) {
      uploadStatus.classList.add("hidden");
      const msg = err.name === "TypeError" && err.message.includes("fetch")
        ? "Network error: Server may be starting up on Render (takes ~30s on cold start). Please wait a moment and try again."
        : (err.message || "Error uploading documents.");
      showError(msg);
    } finally {
      fileInput.value = "";
    }
  }

  // ----------------------------------------------------
  // 5. Indexed Documents List
  // ----------------------------------------------------
  async function fetchDocuments(retryCount = 0) {
    try {
      const response = await fetch("/api/documents");
      if (!response.ok) return;

      const data = await response.json();
      renderDocumentList(data.documents || [], data.total_chunks || 0);
    } catch (err) {
      if (retryCount < 2) {
        setTimeout(() => fetchDocuments(retryCount + 1), 3000);
      }
    }
  }

  function renderDocumentList(documents, totalChunks) {
    docCountBadge.textContent = documents.length;
    documentList.innerHTML = "";

    if (documents.length === 0) {
      documentList.innerHTML = `<div class="empty-doc-msg">No PDF documents indexed yet.</div>`;
      return;
    }

    documents.forEach(doc => {
      const item = document.createElement("div");
      item.className = "doc-item";
      item.innerHTML = `
        <div class="doc-info">
          <span class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
          <span class="doc-meta">${doc.chunks_indexed} chunk(s)</span>
        </div>
        <button type="button" class="delete-btn" data-filename="${escapeHtml(doc.filename)}" title="Remove document">✕</button>
      `;

      item.querySelector(".delete-btn").addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        deleteDocument(doc.filename);
      });

      documentList.appendChild(item);
    });
  }

  async function deleteDocument(filename) {
    if (!confirm(`Are you sure you want to remove '${filename}' from the index?`)) return;

    hideError();
    try {
      const response = await fetch(`/api/documents/${encodeURIComponent(filename)}`, {
        method: "DELETE"
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || "Failed to delete document.");
      }

      fetchDocuments();
    } catch (err) {
      showError(err.message || "Error deleting document.");
    }
  }

  // ----------------------------------------------------
  // 6. Direct Question Submission Handlers (Bulletproof, No Form Relocations)
  // ----------------------------------------------------
  if (chatForm) {
    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      return false;
    });
  }

  function handleSendClick(e) {
    if (e) e.preventDefault();
    const questionText = userInput.value.trim();
    if (questionText) {
      userInput.value = "";
      userInput.style.height = "auto";
      submitQuestion(questionText);
    }
  }

  if (sendBtn) {
    sendBtn.addEventListener("click", handleSendClick);
  }

  if (userInput) {
    userInput.addEventListener("input", () => {
      userInput.style.height = "auto";
      userInput.style.height = Math.min(userInput.scrollHeight, 140) + "px";
    });

    userInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSendClick(e);
      }
    });
  }

  // Sample Query Chips Listeners
  document.querySelectorAll(".sample-chip").forEach(chip => {
    chip.setAttribute("type", "button");
    chip.addEventListener("click", (e) => {
      e.preventDefault();
      const questionText = chip.textContent.replace(/^"|"$/g, "").trim();
      if (questionText) {
        submitQuestion(questionText);
      }
    });
  });

  async function submitQuestion(question) {
    hideError();

    // Hide empty state on query submission
    if (emptyState && !emptyState.classList.contains("hidden")) {
      emptyState.classList.add("hidden");
    }

    // Append User Message Bubble
    appendMessage("user", question);
    chatHistory.push({ role: "user", content: question });

    // Show Thinking Indicator
    const thinkingRow = showThinkingIndicator();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: question,
          history: chatHistory
        })
      });

      thinkingRow.remove();

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || "Failed to generate answer.");
      }

      const data = await response.json();
      appendMessage("assistant", data.answer, data.sources || []);
      chatHistory.push({ role: "assistant", content: data.answer });
    } catch (err) {
      thinkingRow.remove();

      const msg = err.name === "TypeError" && err.message.includes("fetch")
        ? "Network Error: Server is starting up on Render (takes ~30s on cold start). Please wait a moment and try sending again."
        : (err.message || "An unexpected error occurred while processing your request.");

      showError(msg);
    }
  }

  function appendMessage(role, text, sources = []) {
    const row = document.createElement("div");
    row.className = `chat-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.innerHTML = formatMessageText(text);

    if (role === "assistant" && sources.length > 0) {
      const sourcesContainer = document.createElement("div");
      sourcesContainer.className = "sources-container";

      const header = document.createElement("div");
      header.className = "sources-header";
      header.textContent = "CITATIONS & CLAUSES";

      const chipsWrapper = document.createElement("div");
      chipsWrapper.className = "sources-chips";

      const snippetBox = document.createElement("div");
      snippetBox.className = "source-snippet-box";

      sources.forEach((src, idx) => {
        const chip = document.createElement("button");
        chip.className = "source-chip";
        chip.setAttribute("type", "button");
        chip.textContent = `[${escapeHtml(src.filename)} · p.${src.page}]`;

        chip.addEventListener("click", (e) => {
          e.preventDefault();
          if (snippetBox.dataset.activeIdx === String(idx) && snippetBox.classList.contains("active")) {
            snippetBox.classList.remove("active");
            snippetBox.dataset.activeIdx = "";
          } else {
            snippetBox.textContent = `--- Excerpt: ${src.filename} (Page ${src.page}) ---\n${src.snippet}`;
            snippetBox.classList.add("active");
            snippetBox.dataset.activeIdx = String(idx);
          }
        });

        chipsWrapper.appendChild(chip);
      });

      sourcesContainer.appendChild(header);
      sourcesContainer.appendChild(chipsWrapper);
      sourcesContainer.appendChild(snippetBox);
      bubble.appendChild(sourcesContainer);
    }

    row.appendChild(bubble);
    chatStream.appendChild(row);
    chatStream.scrollTop = chatStream.scrollHeight;
  }

  function showThinkingIndicator() {
    const row = document.createElement("div");
    row.className = "chat-row assistant";
    row.innerHTML = `
      <div class="message-bubble thinking-indicator">
        <span class="dot"></span>
        <span class="dot"></span>
        <span class="dot"></span>
      </div>
    `;
    chatStream.appendChild(row);
    chatStream.scrollTop = chatStream.scrollHeight;
    return row;
  }

  function formatMessageText(text) {
    const escaped = escapeHtml(text);
    return escaped.replace(/\n/g, "<br>");
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  initTheme();
  fetchDocuments();
});
