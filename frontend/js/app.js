/**
 * EchoCare SPA Router & State Controller
 */
(function () {
  const state = {
    health: null,
    modelsStatus: null,
    latestResult: null,
    selectedFile: null,
    selectedSourceType: "upload",
    previewObjectUrl: null,
    recorder: null,
    historyCache: null,
    historySearch: "",
    historyFilter: "ALL",
  };

  const appView = document.getElementById("app-view");
  const statusBanner = document.getElementById("status-banner");
  const navToggle = document.getElementById("nav-toggle");
  const primaryNav = document.getElementById("primary-nav");
  const footerApiIndicator = document.getElementById("footer-api-indicator");

  function setStatusBanner(message, type = "info") {
    if (!message) {
      statusBanner.innerHTML = "";
      return;
    }
    statusBanner.innerHTML = `<div class="banner banner-${type}">${window.EchoViews.escapeHtml(message)}</div>`;
  }

  async function refreshSystemStatus() {
    const base = window.EchoCareApi.getBaseUrl();
    if (!base) {
      footerApiIndicator.textContent = "API: not configured";
      return;
    }
    try {
      const [health, models] = await Promise.all([
        window.EchoCareApi.getHealth(),
        window.EchoCareApi.getModelsStatus(),
      ]);
      state.health = health;
      state.modelsStatus = models;
      footerApiIndicator.textContent = `API: connected (${base})`;
    } catch (err) {
      state.health = { database: "disconnected" };
      state.modelsStatus = null;
      footerApiIndicator.textContent = `API: unreachable (${base})`;
      console.warn("EchoCare status check failed:", err.message);
    }
  }

  function parseRoute() {
    const rawHash = window.location.hash || "#/";
    const clean = rawHash.startsWith("#") ? rawHash.slice(1) : rawHash;
    const normalized = clean.startsWith("/") ? clean : `/${clean}`;
    const parts = normalized.split("/").filter(Boolean);

    if (parts.length === 0) return { name: "landing", path: "/" };
    if (parts[0] === "dashboard") return { name: "dashboard", path: "/dashboard" };
    if (parts[0] === "analyze") return { name: "analyze", path: "/analyze" };
    if (parts[0] === "results") return { name: "results", path: "/results", id: parts[1] || null };
    if (parts[0] === "history") return { name: "history", path: "/history" };
    if (parts[0] === "details" && parts[1]) return { name: "details", path: "/history", id: parts[1] };
    return { name: "landing", path: "/" };
  }

  function updateActiveNav(activePath) {
    document.querySelectorAll(".nav-link").forEach((link) => {
      const target = link.getAttribute("data-route");
      link.classList.toggle("is-active", target === activePath);
    });
    primaryNav.classList.remove("is-open");
    navToggle.setAttribute("aria-expanded", "false");
  }

  async function renderRoute() {
    const route = parseRoute();
    updateActiveNav(route.path);
    setStatusBanner("");

    if (state.recorder) {
      state.recorder.cleanup();
      state.recorder = null;
    }

    if (route.name === "landing") {
      appView.innerHTML = window.EchoViews.renderLandingView();
      return;
    }

    appView.innerHTML = `<div class="container"><div class="card muted-text">Loading...</div></div>`;

    try {
      if (route.name === "dashboard") {
        await refreshSystemStatus();
        const [history, journal] = await Promise.all([
          window.EchoCareApi.getHistory(50, 0).catch(() => ({ total: 0, items: [] })),
          window.EchoCareApi.getJournal().catch(() => []),
        ]);
        state.historyCache = history;
        appView.innerHTML = window.EchoViews.renderDashboardView({
          health: state.health,
          modelsStatus: state.modelsStatus,
          history,
          journal,
        });
        window.EchoCharts.renderDashboardOverviewChart("dashboard-overview-chart", history.items);
        wireDashboardHandlers();
        return;
      }

      if (route.name === "analyze") {
        await refreshSystemStatus();
        appView.innerHTML = window.EchoViews.renderAnalyzeView({
          modelsStatus: state.modelsStatus,
          recorderSupported: window.EchoAudioRecorder.isSupported(),
        });
        wireAnalyzeHandlers();
        return;
      }

      if (route.name === "results") {
        let detail = state.latestResult;
        if (route.id) {
          detail = await window.EchoCareApi.getHistoryDetail(route.id);
          state.latestResult = detail;
        }
        appView.innerHTML = window.EchoViews.renderAnalysisResultsMarkup(detail, { isDetailsPage: false });
        if (detail && detail.analysis) {
          renderResultChartsAndHandlers(detail);
        }
        return;
      }

      if (route.name === "details") {
        const detail = await window.EchoCareApi.getHistoryDetail(route.id);
        appView.innerHTML = window.EchoViews.renderAnalysisResultsMarkup(detail, { isDetailsPage: true });
        renderResultChartsAndHandlers(detail);
        return;
      }

      if (route.name === "history") {
        const history = await window.EchoCareApi.getHistory(100, 0);
        state.historyCache = history;
        appView.innerHTML = window.EchoViews.renderHistoryView({
          history,
          searchQuery: state.historySearch,
          emotionFilter: state.historyFilter,
        });
        wireHistoryHandlers();
      }
    } catch (err) {
      setStatusBanner(err.message || "Unable to load view.", "error");
      appView.innerHTML = `
        <div class="container">
          <div class="card stack-sm">
            <h2>Could not load this view</h2>
            <p class="muted-text">${window.EchoViews.escapeHtml(err.message)}</p>
            <div class="btn-row">
              <a href="#/" class="btn btn-secondary">Back to Home</a>
            </div>
          </div>
        </div>
      `;
    }
  }

  function renderResultChartsAndHandlers(detail) {
    window.EchoCharts.renderTimelineChart("results-timeline-chart", detail.analysis.segments || []);
    window.EchoCharts.renderDistributionChart(
      "results-distribution-chart",
      detail.analysis.svm_summary,
      detail.analysis.cnn_summary
    );

    const delBtn = document.getElementById("btn-delete-recording");
    if (delBtn) {
      delBtn.addEventListener("click", async () => {
        const id = delBtn.getAttribute("data-recording-id");
        if (!window.confirm("Permanently delete this recording and its analysis data?")) {
          return;
        }
        try {
          await window.EchoCareApi.deleteHistory(id);
          if (state.latestResult && state.latestResult.recording.recording_id === id) {
            state.latestResult = null;
          }
          window.location.hash = "#/history";
        } catch (err) {
          setStatusBanner(err.message, "error");
        }
      });
    }
  }

  function wireDashboardHandlers() {
    const form = document.getElementById("dashboard-journal-form");
    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const title = document.getElementById("journal-title").value.trim();
        const reflection_text = document.getElementById("journal-text").value.trim();
        if (!title || !reflection_text) return;
        try {
          await window.EchoCareApi.createJournal({ title, reflection_text });
          renderRoute();
        } catch (err) {
          setStatusBanner(err.message, "error");
        }
      });
    }

    document.querySelectorAll("[data-delete-journal]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-delete-journal");
        try {
          await window.EchoCareApi.deleteJournal(id);
          renderRoute();
        } catch (err) {
          setStatusBanner(err.message, "error");
        }
      });
    });
  }

  function wireHistoryHandlers() {
    const searchEl = document.getElementById("history-search");
    const filterEl = document.getElementById("history-emotion-filter");

    const rerenderFiltered = () => {
      appView.innerHTML = window.EchoViews.renderHistoryView({
        history: state.historyCache,
        searchQuery: state.historySearch,
        emotionFilter: state.historyFilter,
      });
      wireHistoryHandlers();
    };

    if (searchEl) {
      searchEl.addEventListener("input", (e) => {
        state.historySearch = e.target.value;
        rerenderFiltered();
        const restored = document.getElementById("history-search");
        if (restored) {
          restored.focus();
          restored.setSelectionRange(restored.value.length, restored.value.length);
        }
      });
    }

    if (filterEl) {
      filterEl.addEventListener("change", (e) => {
        state.historyFilter = e.target.value;
        rerenderFiltered();
      });
    }

    document.querySelectorAll("[data-delete-history]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-delete-history");
        if (!window.confirm("Delete this recording and all associated emotion predictions?")) {
          return;
        }
        try {
          await window.EchoCareApi.deleteHistory(id);
          renderRoute();
        } catch (err) {
          setStatusBanner(err.message, "error");
        }
      });
    });
  }

  function wireAnalyzeHandlers() {
    state.selectedFile = null;
    state.selectedSourceType = "upload";

    const tabUpload = document.getElementById("tab-upload");
    const tabRecord = document.getElementById("tab-record");
    const panelUpload = document.getElementById("panel-upload");
    const panelRecord = document.getElementById("panel-record");
    const dropzone = document.getElementById("audio-dropzone");
    const fileInput = document.getElementById("audio-file-input");
    const fileInfo = document.getElementById("selected-file-info");
    const previewWrap = document.getElementById("audio-preview-wrap");
    const previewPlayer = document.getElementById("audio-preview-player");
    const btnRun = document.getElementById("btn-run-analysis");
    const btnClear = document.getElementById("btn-clear-audio");
    const progressEl = document.getElementById("analyze-progress");
    const errorEl = document.getElementById("analyze-error");
    const form = document.getElementById("analyze-form");

    function showAnalyzeError(msg) {
      if (!msg) {
        errorEl.classList.add("hidden");
        errorEl.textContent = "";
      } else {
        errorEl.textContent = msg;
        errorEl.classList.remove("hidden");
      }
    }

    function setPreparedAudio(fileOrBlob, filename, sourceType) {
      showAnalyzeError("");
      state.selectedFile = new File([fileOrBlob], filename, {
        type: fileOrBlob.type || "audio/wav",
      });
      state.selectedSourceType = sourceType;
      fileInfo.textContent = `Selected: ${filename} (${Math.max(1, Math.round(state.selectedFile.size / 1024))} KB)`;

      if (state.previewObjectUrl) {
        URL.revokeObjectURL(state.previewObjectUrl);
      }
      state.previewObjectUrl = URL.createObjectURL(state.selectedFile);
      previewPlayer.src = state.previewObjectUrl;
      previewWrap.classList.remove("hidden");
      btnRun.disabled = false;
    }

    function switchTab(mode) {
      const isUpload = mode === "upload";
      tabUpload.classList.toggle("is-active", isUpload);
      tabRecord.classList.toggle("is-active", !isUpload);
      tabUpload.setAttribute("aria-selected", String(isUpload));
      tabRecord.setAttribute("aria-selected", String(!isUpload));
      panelUpload.classList.toggle("hidden", !isUpload);
      panelRecord.classList.toggle("hidden", isUpload);
    }

    tabUpload.addEventListener("click", () => switchTab("upload"));
    tabRecord.addEventListener("click", () => switchTab("record"));

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) setPreparedAudio(file, file.name, "upload");
    });

    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) setPreparedAudio(file, file.name, "upload");
    });

    const btnRecStart = document.getElementById("btn-rec-start");
    const btnRecStop = document.getElementById("btn-rec-stop");
    const recTimer = document.getElementById("rec-timer");
    const recLevelFill = document.getElementById("rec-level-fill");

    if (btnRecStart && btnRecStop) {
      btnRecStart.addEventListener("click", async () => {
        showAnalyzeError("");
        try {
          state.recorder = new window.EchoAudioRecorder();
          btnRecStart.disabled = true;
          btnRecStop.disabled = false;
          await state.recorder.start({
            onTick: (sec) => {
              const mins = String(Math.floor(sec / 60)).padStart(2, "0");
              const rem = String(Math.floor(sec % 60)).padStart(2, "0");
              recTimer.textContent = `${mins}:${rem}`;
            },
            onLevel: (pct) => {
              recLevelFill.style.width = `${pct}%`;
            },
          });
        } catch (err) {
          btnRecStart.disabled = false;
          btnRecStop.disabled = true;
          showAnalyzeError(err.message || "Microphone access was denied or unavailable.");
        }
      });

      btnRecStop.addEventListener("click", async () => {
        if (!state.recorder) return;
        try {
          const result = await state.recorder.stop();
          recLevelFill.style.width = "0%";
          btnRecStart.disabled = false;
          btnRecStop.disabled = true;
          setPreparedAudio(result.blob, result.filename, "recording");
        } catch (err) {
          btnRecStart.disabled = false;
          btnRecStop.disabled = true;
          showAnalyzeError(err.message || "Failed to finalize recording.");
        }
      });
    }

    btnClear.addEventListener("click", () => {
      state.selectedFile = null;
      fileInput.value = "";
      fileInfo.textContent = "";
      previewWrap.classList.add("hidden");
      previewPlayer.removeAttribute("src");
      btnRun.disabled = true;
      showAnalyzeError("");
      if (recTimer) recTimer.textContent = "00:00";
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.selectedFile) return;

      showAnalyzeError("");
      btnRun.disabled = true;
      progressEl.classList.remove("hidden");

      const formData = new FormData();
      formData.append("file", state.selectedFile);
      formData.append("source_type", state.selectedSourceType);
      const title = document.getElementById("analyze-title").value.trim();
      const notes = document.getElementById("analyze-notes").value.trim();
      if (title) formData.append("title", title);
      if (notes) formData.append("notes", notes);

      try {
        const result = await window.EchoCareApi.analyzeAudio(formData);
        state.latestResult = result;
        window.location.hash = `#/results/${encodeURIComponent(result.recording.recording_id)}`;
      } catch (err) {
        showAnalyzeError(err.message || "Analysis failed.");
        btnRun.disabled = false;
      } finally {
        progressEl.classList.add("hidden");
      }
    });
  }

  // Mobile Nav Drawer
  navToggle.addEventListener("click", () => {
    const isOpen = primaryNav.classList.toggle("is-open");
    navToggle.setAttribute("aria-expanded", String(isOpen));
  });

  // API Config Modal
  const apiModal = document.getElementById("api-modal");
  const apiInput = document.getElementById("api-url-input");
  document.getElementById("btn-configure-api").addEventListener("click", () => {
    apiInput.value = window.localStorage.getItem("echocare_api_url") || window.EchoCareApi.getBaseUrl();
    apiModal.classList.remove("hidden");
  });
  document.getElementById("btn-cancel-api").addEventListener("click", () => {
    apiModal.classList.add("hidden");
  });
  document.getElementById("btn-reset-api").addEventListener("click", async () => {
    window.localStorage.removeItem("echocare_api_url");
    apiModal.classList.add("hidden");
    await refreshSystemStatus();
    renderRoute();
  });
  document.getElementById("btn-save-api").addEventListener("click", async () => {
    const val = apiInput.value.trim().replace(/\/+$/, "");
    if (val) {
      window.localStorage.setItem("echocare_api_url", val);
    } else {
      window.localStorage.removeItem("echocare_api_url");
    }
    apiModal.classList.add("hidden");
    await refreshSystemStatus();
    renderRoute();
  });

  window.addEventListener("hashchange", renderRoute);
  window.addEventListener("DOMContentLoaded", () => {
    refreshSystemStatus();
    renderRoute();
  });
})();
