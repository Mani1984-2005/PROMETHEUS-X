
/* =====================================
   PROMETHEUS-X - QUALITY ANALYTICS
   Real backend statistics and history
==================================== */

document.addEventListener("DOMContentLoaded", function () {

    function formatNumber(value) {
        return Number(value || 0).toLocaleString("en-IN");
    }

    function setText(id, value) {
        const element = document.getElementById(id);
        if (element) element.textContent = value;
    }

    function buildTrend(records) {
        const labels = [];
        const counts = [];
        const days = [];

        for (let index = 6; index >= 0; index--) {
            const day = new Date();
            day.setHours(0, 0, 0, 0);
            day.setDate(day.getDate() - index);
            days.push(day);
            labels.push(
                day.toLocaleDateString("en-IN", {
                    day: "2-digit",
                    month: "short"
                })
            );
            counts.push(0);
        }

        records.forEach(function (record) {
            const timestamp = new Date(record.timestamp);

            if (Number.isNaN(timestamp.getTime())) return;

            timestamp.setHours(0, 0, 0, 0);

            const index = days.findIndex(function (day) {
                return day.getTime() === timestamp.getTime();
            });

            if (index !== -1) counts[index] += 1;
        });

        return { labels, counts };
    }

    function createTrendChart(canvas, trend) {
        new Chart(canvas, {
            type: "line",
            data: {
                labels: trend.labels,
                datasets: [
                    {
                        label: "Inspections",
                        data: trend.counts,
                        borderColor: "#3978C5",
                        backgroundColor: "rgba(57, 120, 197, 0.12)",
                        fill: true,
                        tension: 0.4,
                        borderWidth: 2,
                        pointRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: "top" }
                },
                scales: {
                    y: { beginAtZero: true, ticks: { precision: 0 } }
                }
            }
        });
    }

    function createQualityChart(canvas, statistics, pending) {
        const normal = Number(statistics.normal_inspections || 0);
        const anomalies = Number(statistics.anomalies_detected || 0);

        new Chart(canvas, {
            type: "doughnut",
            data: {
                labels: [
                    "Normal Products",
                    "Anomalies",
                    "Pending Review"
                ],
                datasets: [
                    {
                        data: [normal, anomalies, pending],
                        backgroundColor: [
                            "#249B72",
                            "#E36B65",
                            "#E6A23C"
                        ],
                        borderWidth: 2,
                        borderColor: "#FFFFFF"
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: "bottom" }
                },
                cutout: "65%"
            }
        });
    }

    function renderSeverity(breakdown) {
        const high = Number(breakdown.high || 0);
        const medium = Number(breakdown.medium || 0);
        const low = Number(breakdown.low || 0);
        const maximum = Math.max(high, medium, low, 1);

        setText("severityHigh", formatNumber(high));
        setText("severityMedium", formatNumber(medium));
        setText("severityLow", formatNumber(low));

        const highBar = document.getElementById("severityHighBar");
        const mediumBar = document.getElementById("severityMediumBar");
        const lowBar = document.getElementById("severityLowBar");

        if (highBar) highBar.style.width = (high / maximum * 100) + "%";
        if (mediumBar) mediumBar.style.width = (medium / maximum * 100) + "%";
        if (lowBar) lowBar.style.width = (low / maximum * 100) + "%";
    }

    async function loadAnalytics() {
        if (!window.PrometheusAPI) {
            console.error("PROMETHEUS-X API module is not loaded.");
            return;
        }

        const note = document.getElementById("analyticsNote");

        if (typeof Chart === "undefined") {
            if (note) {
                note.textContent =
                    "Chart.js could not be loaded. Statistics are still shown below.";
            }
            console.error("Chart.js could not be loaded.");
        }

        try {
            const [statisticsResponse, historyResponse] = await Promise.all([
                window.PrometheusAPI.getStatistics(),
                window.PrometheusAPI.getHistory(100, 0)
            ]);

            const statistics = statisticsResponse.statistics || {};
            const records = historyResponse.items || [];

            const total = Number(statistics.total_inspections || 0);
            const anomalies = Number(statistics.anomalies_detected || 0);
            const pending = records.filter(function (record) {
                return (
                    record.inspection &&
                    record.inspection.review &&
                    record.inspection.review.review_recommended === true
                );
            }).length;

            setText("analyticsTotal", formatNumber(total));
            setText("analyticsNormal", formatNumber(
                statistics.normal_inspections
            ));
            setText("analyticsAnomalies", formatNumber(anomalies));
            setText(
                "analyticsDefectRate",
                total > 0
                    ? (anomalies / total * 100).toFixed(2) + "%"
                    : "0.00%"
            );

            renderSeverity(statistics.severity_breakdown || {});

            const categoryList = document.getElementById("categoryList");

            if (categoryList) {
                categoryList.textContent = "";

                const item = document.createElement("div");
                item.className = "category-item";

                const name = document.createElement("span");
                name.textContent = "Screw (MVTec AD)";

                const count = document.createElement("strong");
                count.textContent = formatNumber(anomalies);

                item.appendChild(name);
                item.appendChild(count);
                categoryList.appendChild(item);
            }

            if (typeof Chart !== "undefined") {
                const trendCanvas =
                    document.getElementById("inspectionTrendChart");
                const qualityCanvas =
                    document.getElementById("qualityChart");

                if (trendCanvas) {
                    createTrendChart(trendCanvas, buildTrend(records));
                }

                if (qualityCanvas) {
                    createQualityChart(qualityCanvas, statistics, pending);
                }
            }

            if (note) {
                note.textContent =
                    `Calculated from ${formatNumber(total)} saved inspections. ` +
                    `Distribution shifts detected: ${formatNumber(
                        statistics.distribution_shifts_detected
                    )}.`;
            }

        } catch (error) {
            console.error("Analytics request failed:", error);

            if (note) {
                note.textContent =
                    "Could not load analytics: " + error.message;
            }
        }
    }

    loadAnalytics();
});
