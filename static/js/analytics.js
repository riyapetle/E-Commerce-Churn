/**
 * Analytics & Reports page: genuine test-set model evaluation metrics,
 * confusion matrix, ROC curve, feature importance, and dataset visualizations.
 */
document.addEventListener("DOMContentLoaded", async () => {
    const errBox = document.getElementById("analyticsError");
    const dlStatus = document.getElementById("downloadStatusMsg");
    const clusterColors = ["#2563eb", "#10b981", "#ef4444"];

    // Reliable Blob download handler with user feedback
    document.querySelectorAll(".csv-download-btn").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
            e.preventDefault();
            const reportType = btn.dataset.reportType;
            const fallbackName = btn.dataset.filename || `${reportType}.csv`;
            const url = `/api/reports/download?type=${encodeURIComponent(reportType)}`;
            try {
                const res = await fetch(url);
                if (!res.ok) {
                    const errJson = await res.json().catch(() => ({}));
                    throw new Error(errJson.error || `Download failed (HTTP ${res.status})`);
                }
                const blob = await res.blob();
                const blobUrl = window.URL.createObjectURL(blob);
                const tempLink = document.createElement("a");
                tempLink.href = blobUrl;
                tempLink.download = fallbackName;
                document.body.appendChild(tempLink);
                tempLink.click();
                tempLink.remove();
                window.URL.revokeObjectURL(blobUrl);

                if (dlStatus) {
                    dlStatus.className = "alert alert-success py-2 px-3 small mt-3 mb-0";
                    dlStatus.textContent = `Downloaded ${fallbackName} (${blob.size.toLocaleString()} bytes) to your Downloads folder.`;
                    dlStatus.classList.remove("d-none");
                }
            } catch (err) {
                if (dlStatus) {
                    dlStatus.className = "alert alert-danger py-2 px-3 small mt-3 mb-0";
                    dlStatus.textContent = `Could not download ${fallbackName}: ${err.message}`;
                    dlStatus.classList.remove("d-none");
                }
            }
        });
    });

    try {
        const res = await fetch("/api/analytics");
        const payload = await res.json();
        if (!res.ok) throw new Error(payload.error || "Failed to load analytics");

        const m = payload.model_metrics;
        const a = payload.analytics;
        const testM = m.test_metrics;
        const trainM = m.train_metrics;

        // Populate Model Metrics KPIs
        document.getElementById("metricAccuracy").textContent = `${(testM.accuracy * 100).toFixed(2)}%`;
        document.getElementById("metricTrainAcc").textContent = `Train: ${(trainM.accuracy * 100).toFixed(2)}%`;
        document.getElementById("metricPrecision").textContent = `${(testM.precision * 100).toFixed(2)}%`;
        document.getElementById("metricPrecisionW").textContent = `Weighted: ${(testM.precision_weighted * 100).toFixed(2)}%`;
        document.getElementById("metricRecall").textContent = `${(testM.recall * 100).toFixed(2)}%`;
        document.getElementById("metricRecallW").textContent = `Weighted: ${(testM.recall_weighted * 100).toFixed(2)}%`;
        document.getElementById("metricF1").textContent = `${(testM.f1_score * 100).toFixed(2)}%`;
        document.getElementById("metricF1W").textContent = `Weighted: ${(testM.f1_weighted * 100).toFixed(2)}%`;
        document.getElementById("metricRocAuc").textContent = testM.roc_auc.toFixed(4);
        document.getElementById("metricTestSize").textContent = m.test_size.toLocaleString();
        document.getElementById("metricTrainSize").textContent = `Train: ${m.train_size.toLocaleString()}`;
        document.getElementById("rocBadge").textContent = `ROC-AUC: ${testM.roc_auc.toFixed(4)}`;

        // Populate Confusion Matrix [[TN, FP], [FN, TP]]
        const cm = m.confusion_matrix;
        document.getElementById("cmTn").textContent = cm[0][0].toLocaleString();
        document.getElementById("cmFp").textContent = cm[0][1].toLocaleString();
        document.getElementById("cmFn").textContent = cm[1][0].toLocaleString();
        document.getElementById("cmTp").textContent = cm[1][1].toLocaleString();
        document.getElementById("cmSummaryNote").textContent =
            `Algorithm: ${m.algorithm} · Features: ${m.raw_feature_count} raw (${m.encoded_feature_count} encoded)`;

        const c = window.AppCore.getChartColors();

        // 1. ROC Curve
        const rocPoints = m.roc_curve.fpr.map((fpr, idx) => ({ x: fpr, y: m.roc_curve.tpr[idx] }));
        window.AppCore.registerChart(
            new Chart(document.getElementById("rocCurveChart"), {
                type: "scatter",
                data: {
                    datasets: [
                        {
                            label: `Random Forest ROC (AUC = ${testM.roc_auc.toFixed(4)})`,
                            data: rocPoints,
                            showLine: true,
                            borderColor: "#2563eb",
                            backgroundColor: "rgba(37, 99, 235, 0.14)",
                            fill: true,
                            pointRadius: 0,
                            borderWidth: 2.5,
                        },
                        {
                            label: "Random Baseline (AUC = 0.50)",
                            data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                            showLine: true,
                            borderColor: "#94a3b8",
                            borderDash: [6, 6],
                            pointRadius: 0,
                            borderWidth: 1.5,
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: c.text } } },
                    scales: {
                        x: {
                            type: "linear",
                            min: 0,
                            max: 1,
                            title: { display: true, text: "False Positive Rate", color: c.text },
                            ticks: { color: c.text },
                            grid: { color: c.grid },
                        },
                        y: {
                            min: 0,
                            max: 1,
                            title: { display: true, text: "True Positive Rate", color: c.text },
                            ticks: { color: c.text },
                            grid: { color: c.grid },
                        },
                    },
                },
            })
        );

        // 2. Feature Importance (Top 12)
        const fiTop = m.feature_importance.by_feature.slice(0, 12).reverse();
        window.AppCore.registerChart(
            new Chart(document.getElementById("featureImportanceChart"), {
                type: "bar",
                data: {
                    labels: fiTop.map((f) => f.feature),
                    datasets: [{
                        label: "Importance",
                        data: fiTop.map((f) => +(f.importance * 100).toFixed(2)),
                        backgroundColor: "#2563eb",
                        borderRadius: 6,
                    }],
                },
                options: {
                    indexAxis: "y",
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: {
                            ticks: { color: c.text, callback: (v) => `${v}%` },
                            grid: { color: c.grid },
                        },
                        y: { ticks: { color: c.text }, grid: { display: false } },
                    },
                },
            })
        );

        // 3. Age Distribution Histogram
        window.AppCore.registerChart(
            new Chart(document.getElementById("ageDistChart"), {
                type: "bar",
                data: {
                    labels: a.age_distribution.labels,
                    datasets: [{
                        label: "Customers",
                        data: a.age_distribution.counts,
                        backgroundColor: "#0ea5e9",
                        borderRadius: 4,
                    }],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { ticks: { color: c.text, maxRotation: 45 }, grid: { display: false } },
                        y: { ticks: { color: c.text }, grid: { color: c.grid } },
                    },
                },
            })
        );

        // 4. Churn Distribution
        window.AppCore.registerChart(
            new Chart(document.getElementById("analyticsChurnDistChart"), {
                type: "doughnut",
                data: {
                    labels: a.churn_distribution.labels,
                    datasets: [{
                        data: a.churn_distribution.counts,
                        backgroundColor: ["#10b981", "#ef4444"],
                        borderWidth: 0,
                    }],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { position: "bottom", labels: { color: c.text } } },
                },
            })
        );

        // 5. Cluster Distribution
        window.AppCore.registerChart(
            new Chart(document.getElementById("clusterDistChart"), {
                type: "pie",
                data: {
                    labels: a.clusters.map((x) => `Cluster ${x.cluster_id}`),
                    datasets: [{
                        data: a.clusters.map((x) => x.customer_count),
                        backgroundColor: clusterColors,
                        borderWidth: 0,
                    }],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { position: "bottom", labels: { color: c.text } } },
                },
            })
        );

        // 6. Churn Rate by Cluster
        window.AppCore.registerChart(
            new Chart(document.getElementById("analyticsClusterChurnChart"), {
                type: "bar",
                data: {
                    labels: a.clusters.map((x) => `Cluster ${x.cluster_id}`),
                    datasets: [{
                        label: "Churn Rate (%)",
                        data: a.clusters.map((x) => x.churn_rate),
                        backgroundColor: clusterColors,
                        borderRadius: 6,
                    }],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { ticks: { color: c.text }, grid: { display: false } },
                        y: {
                            beginAtZero: true,
                            max: 100,
                            ticks: { color: c.text, callback: (v) => `${v}%` },
                            grid: { color: c.grid },
                        },
                    },
                },
            })
        );

        // 7. Cart Abandonment Analysis
        window.AppCore.registerChart(
            new Chart(document.getElementById("analyticsAbandonChart"), {
                type: "bar",
                data: {
                    labels: a.cart_abandonment_overview.labels,
                    datasets: [
                        {
                            label: "Customer Count",
                            data: a.cart_abandonment_overview.counts,
                            backgroundColor: "#3b82f6",
                            borderRadius: 6,
                            yAxisID: "y",
                        },
                        {
                            label: "Churn Rate (%)",
                            data: a.cart_abandonment_overview.churn_rates,
                            type: "line",
                            borderColor: "#ef4444",
                            backgroundColor: "#ef4444",
                            yAxisID: "y1",
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: c.text } } },
                    scales: {
                        x: { ticks: { color: c.text }, grid: { display: false } },
                        y: { position: "left", ticks: { color: c.text }, grid: { color: c.grid } },
                        y1: {
                            position: "right",
                            min: 0,
                            max: 100,
                            ticks: { color: c.text, callback: (v) => `${v}%` },
                            grid: { display: false },
                        },
                    },
                },
            })
        );

        // 8. PCA 2D Visualization
        window.AppCore.registerChart(
            new Chart(document.getElementById("analyticsPcaChart"), {
                type: "scatter",
                data: {
                    datasets: [0, 1, 2].map((cid) => ({
                        label: `Cluster ${cid}`,
                        data: a.pca.points_by_cluster[cid] || [],
                        backgroundColor: clusterColors[cid] + "88",
                        pointRadius: 3,
                    })),
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: c.text } } },
                    scales: {
                        x: {
                            title: { display: true, text: `PC1 (${a.pca.explained_variance[0]}%)`, color: c.text },
                            ticks: { color: c.text },
                            grid: { color: c.grid },
                        },
                        y: {
                            title: { display: true, text: `PC2 (${a.pca.explained_variance[1]}%)`, color: c.text },
                            ticks: { color: c.text },
                            grid: { color: c.grid },
                        },
                    },
                },
            })
        );
    } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("d-none");
    }
});
