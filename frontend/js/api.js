/**
 * EchoCare REST API Client
 */
(function () {
  async function request(path, options = {}) {
    const baseUrl = window.getEchoCareApiBaseUrl();
    if (!baseUrl) {
      throw new Error(
        "Backend API URL is not configured for this deployed site. Use 'Configure API URL' in the footer or set the echocare-api-url meta tag."
      );
    }

    const url = `${baseUrl}${path}`;
    const response = await fetch(url, options);
    const contentType = response.headers.get("content-type") || "";
    const isJson = contentType.includes("application/json");
    const payload = isJson ? await response.json() : null;

    if (!response.ok) {
      const detail =
        (payload && (payload.detail || payload.message || payload.error)) ||
        `Request failed with status ${response.status}`;
      const err = new Error(detail);
      err.status = response.status;
      err.payload = payload;
      throw err;
    }
    return payload;
  }

  window.EchoCareApi = {
    getBaseUrl: () => window.getEchoCareApiBaseUrl(),
    getAudioStreamUrl: (recordingId) => {
      const base = window.getEchoCareApiBaseUrl();
      return base ? `${base}/api/history/${encodeURIComponent(recordingId)}/audio` : "";
    },
    getHealth: () => request("/health"),
    getModelsStatus: () => request("/api/models/status"),
    analyzeAudio: (formData) =>
      request("/api/analyze", {
        method: "POST",
        body: formData,
      }),
    getHistory: (limit = 50, skip = 0) =>
      request(`/api/history?limit=${limit}&skip=${skip}`),
    getHistoryDetail: (recordingId) =>
      request(`/api/history/${encodeURIComponent(recordingId)}`),
    deleteHistory: (recordingId) =>
      request(`/api/history/${encodeURIComponent(recordingId)}`, {
        method: "DELETE",
      }),
    getJournal: () => request("/api/journal"),
    createJournal: (data) =>
      request("/api/journal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      }),
    deleteJournal: (entryId) =>
      request(`/api/journal/${encodeURIComponent(entryId)}`, {
        method: "DELETE",
      }),
  };
})();
