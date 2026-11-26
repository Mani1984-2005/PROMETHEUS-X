
/* =====================================
   PROMETHEUS-X - DASHBOARD DATA
   Real backend statistics + inspection history
==================================== */

document.addEventListener("DOMContentLoaded", function () {

    const totalTested = document.getElementById("totalTested");
    const totalPassed = document.getElementById("totalPassed");
    const totalAnomalies = document.getElementById("totalAnomalies");
    const pendingReview = document.getElementById("pendingReview");

    const recentTestsBody = document.getElementById("recentTestsBody");
    const recentDefectsList = document.getElementById("recentDefectsList");

    function formatNumber(value) {
        return Number(value || 0).toLocaleString("en-IN");
    }

    function shortInspectionId(inspectionId) {
        if (!inspectionId) return "Unknown";
        return "INS-" + inspectionId.slice(0, 8).toUpperCase();
    }

    function formatTime(timestamp) {
        if (!timestamp) return "--";

        const date = new Date(timestamp);

        if (Number.isNaN(date.getTime())) return "--";

        return date.toLocaleString("en-IN", {
            day: "2-digit",
            month: "short",
            hour: "2-digit",
            minute: "2-digit"
        });
    }

    function renderStatistics(statistics) {
        if (totalTested) {
            totalTested.textContent = formatNumber(
                statistics.total_inspections
            );
        }

        if (totalPassed) {
            totalPassed.textContent = formatNumber(
                statistics.normal_inspections
            );
        }

        if (totalAnomalies) {
            totalAnomalies.textContent = formatNumber(
                statistics.anomalies_detected
            );
        }
    }

    function renderPendingReview(records) {
        if (!pendingReview) return;

        const pending = records.filter(function (record) {
            const review = record.inspection && record.inspection.review;
            return review && review.review_recommended === true;
        }).length;

        pendingReview.textContent = formatNumber(pending);
    }

    function renderRecentTests(records) {
        if (!recentTestsBody) return;

        recentTestsBody.textContent = "";

        if (!records.length) {
            const row = document.createElement("tr");
            const cell = document.createElement("td");
            cell.colSpan = 3;
            cell.textContent =
                "No inspections yet. Upload an image on Live Inspection.";
            row.appendChild(cell);
            recentTestsBody.appendChild(row);
            return;
        }

        records.slice(0, 5).forEach(function (record) {
            const inspection = record.inspection || {};
            const row = document.createElement("tr");

            const idCell = document.createElement("td");
            const reportLink = document.createElement("a");
            reportLink.href =
                "pages/inspection-report.html?id=" +
                encodeURIComponent(record.inspection_id);
            reportLink.textContent = shortInspectionId(record.inspection_id);
            idCell.appendChild(reportLink);

            const resultCell = document.createElement("td");
            const badge = document.createElement("span");
            const isAnomaly = inspection.is_anomaly === true;
            const needsReview = inspection.review &&
                inspection.review.review_recommended === true;
            badge.className = "status-badge " + (
                needsReview ? "pending" : isAnomaly ? "anomaly" : "normal"
            );
            badge.textContent = needsReview
                ? "Review Required"
                : isAnomaly
                    ? "Anomaly"
                    : "Normal";
            resultCell.appendChild(badge);

            const timeCell = document.createElement("td");
            timeCell.textContent = formatTime(record.timestamp);

            row.appendChild(idCell);
            row.appendChild(resultCell);
            row.appendChild(timeCell);
            recentTestsBody.appendChild(row);
        });
    }

    function renderRecentDefects(records) {
        if (!recentDefectsList) return;

        recentDefectsList.textContent = "";

        const anomalies = records.filter(function (record) {
            return record.inspection && record.inspection.is_anomaly === true;
        }).slice(0, 3);

        if (!anomalies.length) {
            const empty = document.createElement("p");
            empty.className = "defect-info";
            empty.textContent = "No anomalies detected in recent inspections.";
            recentDefectsList.appendChild(empty);
            return;
        }

        anomalies.forEach(function (record) {
            const inspection = record.inspection || {};
            const severity = inspection.severity || {};
            const level = severity.severity_level || "unknown";

            const item = document.createElement("div");
            item.className = "defect-item";

            const indicator = document.createElement("div");
            indicator.className =
                "defect-indicator " +
                (level === "high"
                    ? "red-bg"
                    : level === "medium"
                        ? "orange-bg"
                        : "blue-bg");

            const info = document.createElement("div");
            info.className = "defect-info";

            const title = document.createElement("h4");
            title.textContent = "Anomaly Detected";

            const meta = document.createElement("p");
            meta.textContent =
                shortInspectionId(record.inspection_id) +
                " · " +
                (level.charAt(0).toUpperCase() + level.slice(1)) +
                " severity · score " +
                (typeof inspection.anomaly_score === "number"
                    ? inspection.anomaly_score.toFixed(3)
                    : "--");

            info.appendChild(title);
            info.appendChild(meta);

            const time = document.createElement("span");
            time.className = "defect-time";
            time.textContent = formatTime(record.timestamp);

            item.appendChild(indicator);
            item.appendChild(info);
            item.appendChild(time);
            recentDefectsList.appendChild(item);
        });
    }

    function renderSystemHealth(health) {
        const model = document.getElementById("healthModel");
        const backend = document.getElementById("healthBackend");
        const gpu = document.getElementById("healthGpu");
        const statusValue = document.getElementById("modelStatusValue");
        const statusLabel = document.getElementById("modelStatusLabel");

        if (backend) backend.textContent = "● Online";

        if (model) {
            model.textContent =
                health.model_status === "loaded"
                    ? "● Loaded"
                    : "● Ready (lazy)";
        }

        if (gpu) {
            gpu.textContent = health.cuda_available
                ? "● " + (health.gpu || "CUDA")
                : "● CPU Mode";
        }

        if (statusValue) {
            statusValue.textContent =
                health.model_status === "loaded" ? "Loaded" : "Ready";
        }

        if (statusLabel) {
            statusLabel.textContent =
                health.model_status === "loaded"
                    ? "PatchCore · MVTec screw"
                    : "PatchCore loads on first inspection";
        }
    }

    async function loadDashboard() {
        if (!window.PrometheusAPI) {
            console.error("PROMETHEUS-X API module is not loaded.");
            return;
        }

        const results = await Promise.allSettled([
            window.PrometheusAPI.getStatistics(),
            window.PrometheusAPI.getHistory(100, 0),
            window.PrometheusAPI.health()
        ]);

        const statsResult = results[0];
        const historyResult = results[1];
        const healthResult = results[2];

        if (statsResult.status === "fulfilled") {
            renderStatistics(statsResult.value.statistics || {});
        } else {
            console.error("Statistics request failed:", statsResult.reason);

            if (totalTested) totalTested.textContent = "Unavailable";
            if (totalPassed) totalPassed.textContent = "Unavailable";
            if (totalAnomalies) totalAnomalies.textContent = "Unavailable";
            if (pendingReview) pendingReview.textContent = "Unavailable";
        }

        if (historyResult.status === "fulfilled") {
            const records = historyResult.value.items || [];
            renderRecentTests(records);
            renderRecentDefects(records);
            renderPendingReview(records);
        } else {
            console.error("History request failed:", historyResult.reason);

            if (recentTestsBody) {
                recentTestsBody.textContent = "";
                const row = document.createElement("tr");
                const cell = document.createElement("td");
                cell.colSpan = 3;
                cell.textContent =
                    "Inspection history is unavailable: " +
                    historyResult.reason.message;
                row.appendChild(cell);
                recentTestsBody.appendChild(row);
            }
        }

        if (healthResult.status === "fulfilled") {
            renderSystemHealth(healthResult.value);
        } else {
            console.error("Health request failed:", healthResult.reason);
        }
    }

    loadDashboard();
});
