/**
 * MoodMirror & Dashboard Chart.js Visualizations
 */
(function () {
  const EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"];
  const chartRegistry = {};

  function destroyChart(canvasId) {
    if (chartRegistry[canvasId]) {
      chartRegistry[canvasId].destroy();
      delete chartRegistry[canvasId];
    }
  }

  function renderTimelineChart(canvasId, segments) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof window.Chart === "undefined" || !segments || !segments.length) {
      return;
    }

    destroyChart(canvasId);

    const labels = segments.map(
      (s) => `${Number(s.start_time).toFixed(1)}s–${Number(s.end_time).toFixed(1)}s`
    );

    const hasSvm = segments.some((s) => s.svm);
    const hasCnn = segments.some((s) => s.cnn);

    const datasets = [];
    if (hasSvm) {
      datasets.push({
        label: "SVM Model Prediction",
        data: segments.map((s) =>
          s.svm ? EMOTIONS.indexOf(s.svm.predicted_emotion) : null
        ),
        borderColor: "#1E3F32",
        backgroundColor: "rgba(30, 63, 50, 0.14)",
        borderWidth: 2.5,
        pointRadius: 5,
        pointHoverRadius: 7,
        tension: 0.18,
        segmentMeta: segments.map((s) => s.svm),
      });
    }

    if (hasCnn) {
      datasets.push({
        label: "CNN Model Prediction",
        data: segments.map((s) =>
          s.cnn ? EMOTIONS.indexOf(s.cnn.predicted_emotion) : null
        ),
        borderColor: "#B36A44",
        backgroundColor: "rgba(179, 106, 68, 0.14)",
        borderDash: [6, 4],
        borderWidth: 2.5,
        pointRadius: 5,
        pointHoverRadius: 7,
        tension: 0.18,
        segmentMeta: segments.map((s) => s.cnn),
      });
    }

    chartRegistry[canvasId] = new window.Chart(canvas.getContext("2d"), {
      type: "line",
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            labels: { usePointStyle: true, boxWidth: 10 },
          },
          tooltip: {
            callbacks: {
              label: function (ctx) {
                const idx = ctx.dataIndex;
                const meta = ctx.dataset.segmentMeta && ctx.dataset.segmentMeta[idx];
                if (!meta) return `${ctx.dataset.label}: N/A`;
                const conf = (Number(meta.confidence) * 100).toFixed(1);
                return `${ctx.dataset.label}: ${meta.predicted_emotion} (${conf}% confidence)`;
              },
            },
          },
        },
        scales: {
          y: {
            min: -0.4,
            max: EMOTIONS.length - 0.6,
            ticks: {
              stepSize: 1,
              callback: function (value) {
                return Number.isInteger(value) && EMOTIONS[value] ? EMOTIONS[value] : "";
              },
            },
            grid: { color: "rgba(34, 39, 37, 0.08)" },
          },
          x: {
            grid: { display: false },
          },
        },
      },
    });
  }

  function renderDistributionChart(canvasId, svmSummary, cnnSummary) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof window.Chart === "undefined") {
      return;
    }

    destroyChart(canvasId);

    const datasets = [];
    if (svmSummary && svmSummary.distribution_percent) {
      datasets.push({
        label: "SVM Segment Share (%)",
        data: EMOTIONS.map((e) => svmSummary.distribution_percent[e] || 0),
        backgroundColor: "rgba(30, 63, 50, 0.82)",
        borderRadius: 6,
      });
    }
    if (cnnSummary && cnnSummary.distribution_percent) {
      datasets.push({
        label: "CNN Segment Share (%)",
        data: EMOTIONS.map((e) => cnnSummary.distribution_percent[e] || 0),
        backgroundColor: "rgba(179, 106, 68, 0.82)",
        borderRadius: 6,
      });
    }

    chartRegistry[canvasId] = new window.Chart(canvas.getContext("2d"), {
      type: "bar",
      data: {
        labels: EMOTIONS,
        datasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "top" },
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { callback: (v) => `${v}%` },
          },
        },
      },
    });
  }

  function renderDashboardOverviewChart(canvasId, historyItems) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof window.Chart === "undefined") {
      return;
    }

    destroyChart(canvasId);

    const svmCounts = Object.fromEntries(EMOTIONS.map((e) => [e, 0]));
    const cnnCounts = Object.fromEntries(EMOTIONS.map((e) => [e, 0]));

    (historyItems || []).forEach((item) => {
      if (item.svm_dominant && svmCounts[item.svm_dominant] !== undefined) {
        svmCounts[item.svm_dominant] += 1;
      }
      if (item.cnn_dominant && cnnCounts[item.cnn_dominant] !== undefined) {
        cnnCounts[item.cnn_dominant] += 1;
      }
    });

    chartRegistry[canvasId] = new window.Chart(canvas.getContext("2d"), {
      type: "bar",
      data: {
        labels: EMOTIONS,
        datasets: [
          {
            label: "SVM Dominant Recordings",
            data: EMOTIONS.map((e) => svmCounts[e]),
            backgroundColor: "rgba(30, 63, 50, 0.85)",
            borderRadius: 6,
          },
          {
            label: "CNN Dominant Recordings",
            data: EMOTIONS.map((e) => cnnCounts[e]),
            backgroundColor: "rgba(179, 106, 68, 0.85)",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "top" },
        },
        scales: {
          y: {
            beginAtZero: true,
            ticks: { stepSize: 1 },
          },
        },
      },
    });
  }

  window.EchoCharts = {
    EMOTIONS,
    destroyChart,
    renderTimelineChart,
    renderDistributionChart,
    renderDashboardOverviewChart,
  };
})();
