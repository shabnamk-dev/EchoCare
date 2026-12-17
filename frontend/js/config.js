/**
 * EchoCare Frontend Runtime Configuration
 *
 * Precedence for resolving the backend API base URL:
 * 1. Explicit runtime override saved by user in localStorage ("echocare_api_url")
 * 2. window.ECHOCARE_CONFIG.API_BASE_URL (can be injected by static build script)
 * 3. <meta name="echocare-api-url" content="..."> in index.html
 * 4. Local development fallback ONLY when served on localhost / 127.0.0.1
 */
(function () {
  const DEFAULT_CONFIG = {
    // Render static site build can replace or inject this value via config.local.js or meta tag
    API_BASE_URL: "",
  };

  window.ECHOCARE_CONFIG = Object.assign({}, DEFAULT_CONFIG, window.ECHOCARE_CONFIG || {});

  function readMetaApiUrl() {
    const meta = document.querySelector('meta[name="echocare-api-url"]');
    return meta ? (meta.getAttribute("content") || "").trim() : "";
  }

  function isLocalHostname(hostname) {
    return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "::1";
  }

  window.getEchoCareApiBaseUrl = function () {
    const stored = (window.localStorage.getItem("echocare_api_url") || "").trim();
    if (stored) {
      return stored.replace(/\/+$/, "");
    }

    const configured = (window.ECHOCARE_CONFIG.API_BASE_URL || "").trim();
    if (configured) {
      return configured.replace(/\/+$/, "");
    }

    const metaUrl = readMetaApiUrl();
    if (metaUrl) {
      return metaUrl.replace(/\/+$/, "");
    }

    if (isLocalHostname(window.location.hostname)) {
      return "http://127.0.0.1:8000";
    }

    return "";
  };
})();
