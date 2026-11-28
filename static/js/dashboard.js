/**
 * Dashboard page charts, KPIs, and recent activity loader.
 */
document.addEventListener("DOMContentLoaded", async () => {
    const errBox = document.getElementById("dashboardError");

    try {
        const res = await fetch("/api/dashboard");
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to load dashboard");

        const s = data.summary;
        document.getElementById("kpiTotalCustomers").textContent = s.total_customers.toLocaleString();
        document.getElementById("kpiChurnedCustomers").textContent = s.churned_customers.toLocaleString();
        document.getElementById("kpiActiveCustomers").textContent = s.active_customers.toLocaleString();
        document.getElementById("kpiChurnRate").textContent = `${s.churn_rate}%`;
        document.getElementById("kpiModelAcc").textContent = `RF Test Accuracy: ${data.model_accuracy_pct}%`;

        if (data.active_dataset) {
            document.getElementById("kpiActiveDataset").textContent =
                `Active: ${data.active_dataset.filename}`;
        }

        const c = window.AppCore.getChartColors();

        // 1. Churn Distribution Doughnut Chart
        window.AppCore.registerChart(
            new Chart(document.getElementById("dashChurnChart"), {
                type: "doughnut",
                data: {
                    labels: data.churn_distribution.labels,
                    datasets: [{
                        data: data.churn_distribution.counts,
                        backgroundColor: ["#10b981", "#ef4444"],
                        borderWidth: 0,
                        hoverOffset: 6,
                    }],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    cutout: "66%",
                    plugins: {
                        legend: {
                            position: "bottom",
                            labels: { color: c.text, padding: 16 },
                        },
                    },
                },
            })
        );

        // 2. Customer Activity Comparison Bar Chart
        window.AppCore.registerChart(
            new Chart(document.getElementById("dashActivityChart"), {
                type: "bar",
                data: {
                    labels: data.activity_comparison.labels,
                    datasets: [
                        {
                            label: "Active Customers",
                            data: data.activity_comparison.active,
                            backgroundColor: "#2563eb",
                            borderRadius: 6,
                        },
                        {
                            label: "Churned Customers",
                            data: data.activity_comparison.churned,
                            backgroundColor: "#ef4444",
                            borderRadius: 6,
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: c.text } } },
                    scales: {
                        x: { ticks: { color: c.text }, grid: { display: false } },
                        y: { ticks: { color: c.text }, grid: { color: c.grid }, beginAtZero: true },
                    },
                },
            })
        );

        // 3. Cart Abandonment Overview Chart (Dual axis: Count + Churn Rate)
        const abandon = data.cart_abandonment_overview;
        document.getElementById("avgAbandonPill").textContent = `Avg: ${abandon.overall_avg}%`;

        window.AppCore.registerChart(
            new Chart(document.getElementById("dashAbandonChart"), {
                type: "bar",
                data: {
                    labels: abandon.labels,
                    datasets: [
                        {
                            label: "Customers",
                            data: abandon.counts,
                            backgroundColor: "rgba(37, 99, 235, 0.72)",
                            borderRadius: 6,
                            yAxisID: "y",
                        },
                        {
                            label: "Churn Rate (%)",
                            data: abandon.churn_rates,
                            type: "line",
                            borderColor: "#f59e0b",
                            backgroundColor: "#f59e0b",
                            tension: 0.3,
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
                        y: {
                            position: "left",
                            ticks: { color: c.text },
                            grid: { color: c.grid },
                            beginAtZero: true,
                        },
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

        // 4. Recent Activity Table
        const tbody = document.getElementById("recentActivityBody");
        tbody.innerHTML = data.recent_customers
            .map((r) => `
                <tr>
                    <td><strong>${r.City}</strong>, <span class="text-muted-custom">${r.Country}</span></td>
                    <td>${Number(r.Login_Frequency).toFixed(1)}</td>
                    <td>${Math.round(r.Total_Purchases)}</td>
                    <td>$${Number(r.Average_Order_Value).toFixed(2)}</td>
                    <td>${Number(r.Cart_Abandonment_Rate).toFixed(1)}%</td>
                    <td><span class="status-pill primary">C${r.Cluster}</span></td>
                    <td>
                        ${r.Churned === 1
                            ? '<span class="status-pill danger">Churned</span>'
                            : '<span class="status-pill healthy">Active</span>'}
                    </td>
                </tr>
            `)
            .join("");
    } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("d-none");
    }
});
