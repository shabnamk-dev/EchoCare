/**
 * EchoCare View Templates and Interactive Renderers
 */
(function () {
  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function emotionPill(emotion) {
    if (!emotion) {
      return '<span class="badge badge-neutral">Unavailable</span>';
    }
    const slug = emotion.toLowerCase();
    return `<span class="emotion-pill emotion-${escapeHtml(slug)}">${escapeHtml(emotion)}</span>`;
  }

  function formatDate(isoStr) {
    if (!isoStr) return "—";
    try {
      return new Date(isoStr).toLocaleString(undefined, {
        dateStyle: "medium",
        timeStyle: "short",
      });
    } catch (_e) {
      return isoStr;
    }
  }

  function formatPercent(val) {
    if (val === null || val === undefined) return "—";
    return `${(Number(val) * 100).toFixed(1)}%`;
  }

  function formatDuration(sec) {
    if (sec === null || sec === undefined) return "—";
    return `${Number(sec).toFixed(1)}s`;
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 KB";
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function renderLandingView() {
    return `
      <section class="container stack-lg">
        <div class="hero-card">
          <span class="eyebrow">Speech Emotion Recognition &amp; Vocal Wellbeing</span>
          <h1>Listen gently to the emotional patterns in your voice.</h1>
          <p class="muted-text" style="max-width: 66ch;">
            EchoCare combines two independent acoustic models — <strong>EmoSense SVM</strong> (MFCC, pitch,
            zero-crossing rate, RMS energy) and <strong>EmoSense CNN</strong> (Log-Mel spectrograms) — with
            <strong>MoodMirror</strong> chronological timeline analysis to show how predicted vocal expressions
            shift across a recording.
          </p>
          <div class="btn-row" style="margin-top: 1.25rem;">
            <a href="#/analyze" class="btn btn-primary">Analyze Voice Audio</a>
            <a href="#/dashboard" class="btn btn-secondary">Open Dashboard</a>
            <a href="#/history" class="btn btn-ghost">View History</a>
          </div>
          <div class="hero-metrics">
            <div class="metric-box">
              <div class="metric-value">2 Models</div>
              <div class="metric-label">Independent SVM &amp; CNN predictions</div>
            </div>
            <div class="metric-box">
              <div class="metric-value">6 Classes</div>
              <div class="metric-label">Angry, Disgust, Fear, Happy, Neutral, Sad</div>
            </div>
            <div class="metric-box">
              <div class="metric-value">MoodMirror</div>
              <div class="metric-label">Overlapping chronological segment timeline</div>
            </div>
          </div>
        </div>

        <div class="grid grid-3">
          <article class="card">
            <span class="eyebrow">Module 01</span>
            <h2>EmoSense Engine</h2>
            <p class="muted-text">
              Evaluates every segment independently using both a scaled RBF Support Vector Machine and a
              PyTorch Convolutional Neural Network — never silently merging or masking model differences.
            </p>
          </article>
          <article class="card">
            <span class="eyebrow">Module 02</span>
            <h2>MoodMirror Timeline</h2>
            <p class="muted-text">
              Slices speech into overlapping windows to reveal emotional transitions, distribution shares,
              and segment-level confidence over the course of a clip.
            </p>
          </article>
          <article class="card">
            <span class="eyebrow">Module 03</span>
            <h2>EchoCare Reflections</h2>
            <p class="muted-text">
              Pairs acoustic insights with non-clinical grounding suggestions and a private reflection log.
              You can permanently delete recordings and their analysis data at any time.
            </p>
          </article>
        </div>

        <div class="card card-sage">
          <h3>Ethical &amp; Non-Clinical Commitment</h3>
          <p class="muted-text" style="margin-bottom: 0;">
            EchoCare estimates <strong>vocal emotional expressions</strong> from acoustic patterns trained on
            RAVDESS and CREMA-D speech datasets. Predictions do not represent definitive knowledge of how
            someone feels internally and are never a medical or mental health diagnosis.
          </p>
        </div>
      </section>
    `;
  }

  function renderModelReadinessBadges(health, modelsStatus) {
    const dbConnected = health && health.database === "connected";
    const svmReady = modelsStatus && modelsStatus.svm && modelsStatus.svm.available;
    const cnnReady = modelsStatus && modelsStatus.cnn && modelsStatus.cnn.available;

    return `
      <div class="grid grid-3">
        <div class="card">
          <div class="field-label">Database (MongoDB)</div>
          <div style="margin-top: 0.35rem;">
            ${
              dbConnected
                ? '<span class="badge badge-ok">Connected</span>'
                : '<span class="badge badge-error">Disconnected</span>'
            }
          </div>
        </div>
        <div class="card">
          <div class="field-label">EmoSense SVM</div>
          <div style="margin-top: 0.35rem;">
            ${
              svmReady
                ? '<span class="badge badge-ok">Trained &amp; Ready</span>'
                : '<span class="badge badge-warn">Not Trained Yet</span>'
            }
          </div>
        </div>
        <div class="card">
          <div class="field-label">EmoSense CNN</div>
          <div style="margin-top: 0.35rem;">
            ${
              cnnReady
                ? '<span class="badge badge-ok">Trained &amp; Ready</span>'
                : '<span class="badge badge-warn">Not Trained Yet</span>'
            }
          </div>
        </div>
      </div>
    `;
  }

  function renderDashboardView({ health, modelsStatus, history, journal }) {
    const items = (history && history.items) || [];
    const total = (history && history.total) || 0;
    const avgDur = items.length
      ? (items.reduce((acc, i) => acc + Number(i.duration_sec || 0), 0) / items.length).toFixed(1)
      : "0.0";

    const missingModelsBanner =
      modelsStatus && !modelsStatus.any_ready
        ? `<div class="banner banner-warn">
            <strong>Trained models required for inference:</strong> ${escapeHtml(modelsStatus.message)}
            EchoCare never generates mock or fabricated emotion predictions.
          </div>`
        : "";

    const recentRows = items.slice(0, 5)
      .map(
        (item) => `
          <tr>
            <td><a href="#/details/${encodeURIComponent(item.recording_id)}" style="color: var(--forest); font-weight: 600;">${escapeHtml(item.title)}</a></td>
            <td>${formatDuration(item.duration_sec)}</td>
            <td>${emotionPill(item.svm_dominant)}</td>
            <td>${emotionPill(item.cnn_dominant)}</td>
            <td>${formatDate(item.created_at)}</td>
          </tr>
        `
      )
      .join("");

    const journalItems = (journal || [])
      .slice(0, 4)
      .map(
        (entry) => `
          <div class="card card-sand" style="padding: 0.9rem;">
            <div style="display:flex; justify-content:space-between; gap:0.5rem; align-items:flex-start;">
              <strong>${escapeHtml(entry.title)}</strong>
              <button type="button" class="btn-link" data-delete-journal="${escapeHtml(entry.entry_id)}">Delete</button>
            </div>
            <p class="muted-text" style="margin-top:0.35rem; margin-bottom:0.35rem;">${escapeHtml(entry.reflection_text)}</p>
            <small class="muted-text">${formatDate(entry.created_at)}${entry.mood_tag ? ` · ${escapeHtml(entry.mood_tag)}` : ""}</small>
          </div>
        `
      )
      .join("");

    return `
      <section class="container stack-lg">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:1rem;">
          <div>
            <span class="eyebrow">Main Dashboard</span>
            <h1 style="margin-bottom:0.25rem;">Vocal Wellbeing Overview</h1>
            <p class="muted-text" style="margin-bottom:0;">Monitor model readiness, recent recordings, and personal reflections.</p>
          </div>
          <a href="#/analyze" class="btn btn-primary">+ New Audio Analysis</a>
        </div>

        ${missingModelsBanner}
        ${renderModelReadinessBadges(health, modelsStatus)}

        <div class="grid grid-2">
          <div class="card stack-md">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <h2 style="margin-bottom:0;">Predicted Emotion Overview</h2>
              <span class="badge badge-neutral">${total} saved</span>
            </div>
            <div class="hero-metrics" style="margin-top:0;">
              <div class="metric-box">
                <div class="metric-value">${total}</div>
                <div class="metric-label">Saved analyses</div>
              </div>
              <div class="metric-box">
                <div class="metric-value">${avgDur}s</div>
                <div class="metric-label">Mean clip duration</div>
              </div>
            </div>
            <div class="chart-container">
              <canvas id="dashboard-overview-chart" aria-label="Dominant predicted emotions across saved analyses"></canvas>
            </div>
          </div>

          <div class="card stack-md">
            <h2 style="margin-bottom:0;">Personal Reflection Log</h2>
            <p class="muted-text" style="margin-bottom:0;">
              Capture a gentle non-clinical note about how your day is going.
            </p>
            <form id="dashboard-journal-form" class="stack-sm">
              <div>
                <label for="journal-title" class="field-label">Reflection Title</label>
                <input id="journal-title" name="title" type="text" class="text-input" required maxlength="120" placeholder="Evening check-in" />
              </div>
              <div>
                <label for="journal-text" class="field-label">Reflection Note</label>
                <textarea id="journal-text" name="reflection_text" class="textarea-input" required maxlength="2500" placeholder="Noticing my pacing felt calmer after stepping outside..."></textarea>
              </div>
              <button type="submit" class="btn btn-secondary">Save Reflection</button>
            </form>
            <div class="stack-sm">
              ${journalItems || '<p class="muted-text" style="margin-bottom:0;">No journal reflections saved yet.</p>'}
            </div>
          </div>
        </div>

        <div class="card stack-md">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
            <h2 style="margin-bottom:0;">Recent Analyses</h2>
            <a href="#/history" class="btn-link">Browse all history</a>
          </div>
          ${
            items.length
              ? `<div class="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Recording</th>
                        <th>Duration</th>
                        <th>SVM Dominant</th>
                        <th>CNN Dominant</th>
                        <th>Analyzed</th>
                      </tr>
                    </thead>
                    <tbody>${recentRows}</tbody>
                  </table>
                </div>`
              : `<div class="card card-sand" style="text-align:center;">
                  <p style="margin-bottom:0.65rem;">No audio analyses have been saved yet.</p>
                  <a href="#/analyze" class="btn btn-primary">Upload or Record Audio</a>
                </div>`
          }
        </div>
      </section>
    `;
  }

  function renderAnalyzeView({ modelsStatus, recorderSupported }) {
    const modelNotice =
      modelsStatus && !modelsStatus.any_ready
        ? `<div class="banner banner-warn">
            <strong>Models not trained yet:</strong> ${escapeHtml(modelsStatus.message)}
            Uploading audio right now will validate your file and return an honest unavailable-model notice rather than fake predictions.
          </div>`
        : "";

    return `
      <section class="container stack-lg">
        <div>
          <span class="eyebrow">EmoSense + MoodMirror</span>
          <h1>Analyze Vocal Expressions</h1>
          <p class="muted-text">
            Upload an audio file or record directly in your browser. EchoCare validates audio integrity,
            slices speech into chronological windows, and compares SVM and CNN predictions separately.
          </p>
        </div>

        ${modelNotice}

        <div class="grid grid-2">
          <div class="card stack-md">
            <div class="tab-group" role="tablist" aria-label="Audio input mode">
              <button type="button" id="tab-upload" class="tab-btn is-active" role="tab" aria-selected="true">Upload File</button>
              <button type="button" id="tab-record" class="tab-btn" role="tab" aria-selected="false">Record Mic</button>
            </div>

            <div id="panel-upload" class="stack-sm">
              <div id="audio-dropzone" class="dropzone" tabindex="0" role="button" aria-label="Choose or drop an audio file">
                <p style="font-weight:600; color:var(--forest); margin-bottom:0.25rem;">
                  Drop an audio file here or tap to browse
                </p>
                <p class="muted-text" style="margin-bottom:0;">
                  Accepted: WAV, MP3, OGG, FLAC, M4A, WEBM · 0.5s–180s · Max 20 MB
                </p>
                <input
                  id="audio-file-input"
                  type="file"
                  accept=".wav,.mp3,.ogg,.flac,.m4a,.webm,audio/*"
                  class="hidden"
                />
              </div>
              <div id="selected-file-info" class="muted-text"></div>
            </div>

            <div id="panel-record" class="stack-sm hidden">
              <div class="recorder-box">
                ${
                  recorderSupported
                    ? `
                      <div class="muted-text">Microphone Recorder</div>
                      <div id="rec-timer" class="recorder-timer">00:00</div>
                      <div class="level-meter" aria-hidden="true">
                        <div id="rec-level-fill" class="level-meter-fill"></div>
                      </div>
                      <div class="btn-row" style="justify-content:center;">
                        <button type="button" id="btn-rec-start" class="btn btn-primary">Start Recording</button>
                        <button type="button" id="btn-rec-stop" class="btn btn-danger" disabled>Stop</button>
                      </div>
                    `
                    : `<p class="muted-text" style="margin-bottom:0;">
                        Browser recording is unavailable on this device/context (microphone requires HTTPS or localhost).
                        Please switch to the Upload File tab.
                      </p>`
                }
              </div>
            </div>

            <div id="audio-preview-wrap" class="hidden stack-sm">
              <div class="field-label">Audio Preview</div>
              <audio id="audio-preview-player" controls style="width:100%;"></audio>
            </div>
          </div>

          <form id="analyze-form" class="card stack-md">
            <h2 style="margin-bottom:0;">Recording Context</h2>
            <div>
              <label for="analyze-title" class="field-label">Recording Title (Optional)</label>
              <input
                id="analyze-title"
                type="text"
                class="text-input"
                maxlength="120"
                placeholder="Morning check-in"
              />
            </div>
            <div>
              <label for="analyze-notes" class="field-label">Personal Context Note (Optional)</label>
              <textarea
                id="analyze-notes"
                class="textarea-input"
                maxlength="1000"
                placeholder="Before presentation, feeling rushed..."
              ></textarea>
            </div>

            <div id="analyze-progress" class="hidden stack-sm" aria-live="polite">
              <div class="progress-bar-wrap">
                <div class="progress-bar-indeterminate"></div>
              </div>
              <div class="muted-text">Extracting acoustic features &amp; running EmoSense models...</div>
            </div>

            <div id="analyze-error" class="banner banner-error hidden" role="alert"></div>

            <div class="btn-row">
              <button type="submit" id="btn-run-analysis" class="btn btn-primary" disabled>
                Analyze Vocal Expressions
              </button>
              <button type="button" id="btn-clear-audio" class="btn btn-ghost">Clear</button>
            </div>

            <p class="muted-text" style="font-size:0.83rem; margin-bottom:0;">
              Privacy notice: Uploaded audio is stored on the backend server so you can replay or inspect it
              later, and is permanently removed when you click Delete. Avoid sharing sensitive personal identifiers.
            </p>
          </form>
        </div>
      </section>
    `;
  }

  function renderModelCard(summary, label, accentClass) {
    if (!summary) {
      return `
        <div class="card">
          <h3>${escapeHtml(label)}</h3>
          <p class="muted-text" style="margin-bottom:0;">This model did not run because trained weights were unavailable.</p>
        </div>
      `;
    }

    const transitionsText =
      summary.transitions && summary.transitions.length
        ? summary.transitions
            .map(
              (t) =>
                `<span class="badge badge-neutral">${escapeHtml(t.from_emotion)} &rarr; ${escapeHtml(t.to_emotion)} (${Number(t.at_time).toFixed(1)}s)</span>`
            )
            .join(" ")
        : '<span class="muted-text">Steady across all windows (0 shifts)</span>';

    return `
      <div class="card stack-sm ${accentClass}">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
          <h3 style="margin-bottom:0;">${escapeHtml(label)}</h3>
          ${emotionPill(summary.dominant_emotion)}
        </div>
        <div class="history-meta">
          <span>Mean Confidence: <strong>${formatPercent(summary.average_confidence)}</strong></span>
          <span>Shifts: <strong>${summary.transition_count}</strong></span>
        </div>
        <div>
          <div class="field-label" style="font-size:0.82rem;">Detected Transitions</div>
          <div style="display:flex; flex-wrap:wrap; gap:0.4rem;">${transitionsText}</div>
        </div>
      </div>
    `;
  }

  function renderAnalysisResultsMarkup(detail, { isDetailsPage = false } = {}) {
    if (!detail || !detail.recording || !detail.analysis) {
      return `
        <section class="container">
          <div class="card stack-md" style="text-align:center;">
            <h2>No analysis selected yet</h2>
            <p class="muted-text">Run a new audio analysis or choose a saved recording from your history.</p>
            <div class="btn-row" style="justify-content:center;">
              <a href="#/analyze" class="btn btn-primary">Analyze Audio</a>
              <a href="#/history" class="btn btn-secondary">Open History</a>
            </div>
          </div>
        </section>
      `;
    }

    const rec = detail.recording;
    const analysis = detail.analysis;
    const comp = analysis.model_comparison || {};
    const refl = analysis.wellbeing_reflection || {};
    const segments = analysis.segments || [];
    const audioUrl = window.EchoCareApi.getAudioStreamUrl(rec.recording_id);

    const segmentRows = segments
      .map((s) => {
        const svmCell = s.svm
          ? `${emotionPill(s.svm.predicted_emotion)} <small class="muted-text">${formatPercent(s.svm.confidence)}</small>`
          : '<span class="muted-text">—</span>';
        const cnnCell = s.cnn
          ? `${emotionPill(s.cnn.predicted_emotion)} <small class="muted-text">${formatPercent(s.cnn.confidence)}</small>`
          : '<span class="muted-text">—</span>';
        return `
          <tr>
            <td>#${s.segment_index + 1}</td>
            <td>${Number(s.start_time).toFixed(1)}s – ${Number(s.end_time).toFixed(1)}s</td>
            <td>${svmCell}</td>
            <td>${cnnCell}</td>
          </tr>
        `;
      })
      .join("");

    const suggestionsList = (refl.suggestions || [])
      .map((item) => `<li>${escapeHtml(item)}</li>`)
      .join("");

    return `
      <section class="container stack-lg">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:1rem;">
          <div>
            <span class="eyebrow">${isDetailsPage ? "Individual Analysis Details" : "MoodMirror Results"}</span>
            <h1 style="margin-bottom:0.35rem;">${escapeHtml(rec.title)}</h1>
            <div class="history-meta">
              <span>Source: <strong>${escapeHtml(rec.source_type)}</strong></span>
              <span>Duration: <strong>${formatDuration(rec.duration_sec)}</strong></span>
              <span>Segments: <strong>${analysis.segment_count}</strong></span>
              <span>Size: <strong>${formatBytes(rec.file_size_bytes)}</strong></span>
              <span>Analyzed: <strong>${formatDate(rec.created_at)}</strong></span>
            </div>
          </div>
          <div class="btn-row">
            <a href="#/analyze" class="btn btn-secondary">Analyze Another</a>
            <button type="button" id="btn-delete-recording" class="btn btn-danger" data-recording-id="${escapeHtml(rec.recording_id)}">
              Delete Recording
            </button>
          </div>
        </div>

        <div class="card stack-sm">
          <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.75rem;">
            <strong>Audio Playback</strong>
            ${rec.notes ? `<span class="muted-text">Note: ${escapeHtml(rec.notes)}</span>` : ""}
          </div>
          <audio controls preload="metadata" src="${escapeHtml(audioUrl)}" style="width:100%;"></audio>
        </div>

        <div class="grid grid-2">
          ${renderModelCard(analysis.svm_summary, "EmoSense SVM (Acoustic Stats)", "")}
          ${renderModelCard(analysis.cnn_summary, "EmoSense CNN (Log-Mel Spectrogram)", "")}
        </div>

        <div class="card card-sand">
          <strong>Independent Model Comparison:</strong>
          <span class="muted-text">${escapeHtml(comp.notes || "Models are displayed independently.")}</span>
          ${
            comp.both_available
              ? `<span class="badge badge-ok" style="margin-left:0.5rem;">Agreement: ${formatPercent(comp.segment_agreement_rate)}</span>`
              : ""
          }
        </div>

        <div class="grid grid-2">
          <div class="card stack-sm">
            <h2 style="margin-bottom:0;">MoodMirror Emotion Timeline</h2>
            <p class="muted-text" style="margin-bottom:0;">Chronological predictions across overlapping speech windows.</p>
            <div class="chart-container-tall">
              <canvas id="results-timeline-chart" aria-label="Emotion timeline chart"></canvas>
            </div>
          </div>
          <div class="card stack-sm">
            <h2 style="margin-bottom:0;">Emotion Distribution</h2>
            <p class="muted-text" style="margin-bottom:0;">Percentage of segments assigned to each vocal expression by each model.</p>
            <div class="chart-container-tall">
              <canvas id="results-distribution-chart" aria-label="Emotion distribution chart"></canvas>
            </div>
          </div>
        </div>

        <div class="card card-sage stack-sm">
          <span class="eyebrow">Supportive Wellbeing Reflection</span>
          <h2 style="margin-bottom:0;">${escapeHtml(refl.headline || "Vocal Expression Reflection")}</h2>
          <p style="margin-bottom:0.25rem;">${escapeHtml(refl.observation || "")}</p>
          ${suggestionsList ? `<ul style="margin:0.25rem 0 0.5rem 1.2rem;">${suggestionsList}</ul>` : ""}
          <p class="muted-text" style="font-size:0.84rem; margin-bottom:0;">
            <strong>Important:</strong> ${escapeHtml(refl.disclaimer || "")}
          </p>
        </div>

        <div class="card stack-sm">
          <h2 style="margin-bottom:0;">Chronological Segment Breakdown</h2>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Segment</th>
                  <th>Window</th>
                  <th>SVM Prediction</th>
                  <th>CNN Prediction</th>
                </tr>
              </thead>
              <tbody>${segmentRows}</tbody>
            </table>
          </div>
        </div>
      </section>
    `;
  }

  function renderHistoryView({ history, searchQuery = "", emotionFilter = "ALL" }) {
    const allItems = (history && history.items) || [];
    const q = searchQuery.trim().toLowerCase();

    const filtered = allItems.filter((item) => {
      const matchesQuery =
        !q ||
        (item.title || "").toLowerCase().includes(q) ||
        (item.notes || "").toLowerCase().includes(q);
      const matchesEmotion =
        emotionFilter === "ALL" ||
        item.svm_dominant === emotionFilter ||
        item.cnn_dominant === emotionFilter;
      return matchesQuery && matchesEmotion;
    });

    const cards = filtered
      .map(
        (item) => `
          <article class="card history-card">
            <div class="stack-sm">
              <div>
                <h3 style="margin-bottom:0.2rem;">
                  <a href="#/details/${encodeURIComponent(item.recording_id)}" style="color:var(--forest); text-decoration:none;">
                    ${escapeHtml(item.title)}
                  </a>
                </h3>
                <div class="history-meta">
                  <span>${formatDate(item.created_at)}</span>
                  <span>${formatDuration(item.duration_sec)}</span>
                  <span>${item.segment_count} segments</span>
                  <span>${escapeHtml(item.source_type)}</span>
                </div>
              </div>
              <div class="btn-row">
                <span class="muted-text" style="font-size:0.82rem;">SVM:</span> ${emotionPill(item.svm_dominant)}
                <span class="muted-text" style="font-size:0.82rem;">CNN:</span> ${emotionPill(item.cnn_dominant)}
              </div>
            </div>
            <div class="btn-row">
              <a href="#/details/${encodeURIComponent(item.recording_id)}" class="btn btn-secondary">Details</a>
              <button type="button" class="btn btn-danger" data-delete-history="${escapeHtml(item.recording_id)}">
                Delete
              </button>
            </div>
          </article>
        `
      )
      .join("");

    return `
      <section class="container stack-lg">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:1rem;">
          <div>
            <span class="eyebrow">Saved Recordings</span>
            <h1 style="margin-bottom:0.2rem;">Analysis History</h1>
            <p class="muted-text" style="margin-bottom:0;">Review past MoodMirror timelines or permanently remove recordings.</p>
          </div>
          <a href="#/analyze" class="btn btn-primary">+ Analyze New Audio</a>
        </div>

        <div class="card grid grid-2">
          <div>
            <label for="history-search" class="field-label">Search Title or Notes</label>
            <input id="history-search" type="search" class="text-input" value="${escapeHtml(searchQuery)}" placeholder="Search recordings..." />
          </div>
          <div>
            <label for="history-emotion-filter" class="field-label">Filter by Predicted Emotion</label>
            <select id="history-emotion-filter" class="select-input">
              <option value="ALL" ${emotionFilter === "ALL" ? "selected" : ""}>All Emotions</option>
              ${window.EchoCharts.EMOTIONS.map(
                (em) => `<option value="${em}" ${emotionFilter === em ? "selected" : ""}>${em}</option>`
              ).join("")}
            </select>
          </div>
        </div>

        <div class="stack-md">
          ${
            cards ||
            `<div class="card card-sand" style="text-align:center;">
              <p class="muted-text">${allItems.length ? "No recordings match your current filter." : "No saved analyses yet. Record or upload audio to get started."}</p>
              <a href="#/analyze" class="btn btn-primary">Analyze Audio</a>
            </div>`
          }
        </div>
      </section>
    `;
  }

  window.EchoViews = {
    escapeHtml,
    renderLandingView,
    renderDashboardView,
    renderAnalyzeView,
    renderAnalysisResultsMarkup,
    renderHistoryView,
  };
})();
