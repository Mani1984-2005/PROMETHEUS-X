
/* =====================================
   PROMETHEUS-X - INSPECTION RECORDS
   Real inspection history from FastAPI
==================================== */

document.addEventListener("DOMContentLoaded", function () {

    const searchInput = document.getElementById("recordSearch");
    const statusFilter = document.getElementById("statusFilter");
    const tableBody = document.getElementById("recordsTableBody");

    if (!searchInput || !statusFilter || !tableBody) {
        return;
    }

    let operatorName = "Operator";

    function formatDateTime(timestamp) {
        if (!timestamp) return "--";

        const date = new Date(timestamp);

        if (Number.isNaN(date.getTime())) return "--";

        return date.toLocaleString("en-IN", {
            day: "2-digit",
            month: "short",
            year: "numeric",
            hour: "2-digit",
            minute: "2-digit"
        });
    }

    function recordStatus(inspection) {
        if (!inspection) return "normal";

        if (
            inspection.review &&
            inspection.review.review_recommended === true
        ) {
            return "pending";
        }

        return inspection.is_anomaly === true ? "anomaly" : "normal";
    }

    function statusLabel(status) {
        if (status === "anomaly") return "Anomaly";
        if (status === "pending") return "Review Required";
        return "Normal";
    }

    function severityLabel(inspection) {
        const severity = inspection && inspection.severity;

        if (!severity || !severity.severity_level) {
            return "None";
        }

        return severity.severity_level
            .charAt(0)
            .toUpperCase() + severity.severity_level.slice(1);
    }

    function createCell(text) {
        const cell = document.createElement("td");
        cell.textContent = text;
        return cell;
    }

    function renderRecords(records) {
        tableBody.textContent = "";

        if (!records.length) {
            const row = document.createElement("tr");
            const cell = document.createElement("td");
            cell.colSpan = 8;
            cell.textContent =
                "No inspections recorded yet. Run a live inspection first.";
            cell.style.textAlign = "center";
            cell.style.padding = "25px";
            cell.style.color = "#78879A";
            row.appendChild(cell);
            tableBody.appendChild(row);
            return;
        }

        records.forEach(function (record) {
            const inspection = record.inspection || {};
            const status = recordStatus(inspection);

            const row = document.createElement("tr");
            row.dataset.status = status;

            const shortId =
                "INS-" + (record.inspection_id || "").slice(0, 8).toUpperCase();

            row.appendChild(createCell(shortId));
            row.appendChild(createCell(record.inspection_id || "--"));
            row.appendChild(createCell("Screw (MVTec AD)"));
            row.appendChild(createCell(formatDateTime(record.timestamp)));

            const statusCell = document.createElement("td");
            const badge = document.createElement("span");
            badge.className = "status-badge " + status;
            badge.textContent = statusLabel(status);
            statusCell.appendChild(badge);
            row.appendChild(statusCell);

            row.appendChild(createCell(severityLabel(inspection)));
            row.appendChild(createCell(operatorName));

            const actionCell = document.createElement("td");
            const link = document.createElement("a");
            link.className = "view-record";
            link.href =
                "inspection-report.html?id=" +
                encodeURIComponent(record.inspection_id);
            link.textContent = "View Details";
            actionCell.appendChild(link);
            row.appendChild(actionCell);

            tableBody.appendChild(row);
        });
    }

    function filterRecords() {
        const searchText = searchInput.value.toLowerCase().trim();
        const selectedStatus = statusFilter.value;
        const rows = Array.from(tableBody.querySelectorAll("tr"));

        let visibleCount = 0;

        rows.forEach(function (row) {
            if (!row.dataset.status) return;

            const rowText = row.textContent.toLowerCase();
            const matchesSearch = rowText.includes(searchText);
            const matchesStatus =
                selectedStatus === "all" ||
                row.dataset.status === selectedStatus;

            if (matchesSearch && matchesStatus) {
                row.style.display = "";
                visibleCount++;
            } else {
                row.style.display = "none";
            }
        });

        let emptyRow = document.getElementById("noRecordsMessage");

        if (visibleCount === 0 && rows.some(function (row) {
            return Boolean(row.dataset.status);
        })) {
            if (!emptyRow) {
                emptyRow = document.createElement("tr");
                emptyRow.id = "noRecordsMessage";

                const cell = document.createElement("td");
                cell.colSpan = 8;
                cell.textContent = "No matching inspection records found.";
                cell.style.textAlign = "center";
                cell.style.padding = "25px";
                cell.style.color = "#78879A";

                emptyRow.appendChild(cell);
                tableBody.appendChild(emptyRow);
            }
        } else if (emptyRow) {
            emptyRow.remove();
        }
    }

    function updateSummary(statistics, records) {
        const dashboardTotal = document.getElementById("recordsTotal");
        const dashboardNormal = document.getElementById("recordsNormal");
        const dashboardAnomalies = document.getElementById("recordsAnomalies");
        const dashboardPending = document.getElementById("recordsPending");

        if (dashboardTotal) {
            dashboardTotal.textContent =
                Number(statistics.total_inspections || 0)
                    .toLocaleString("en-IN");
        }

        if (dashboardNormal) {
            dashboardNormal.textContent =
                Number(statistics.normal_inspections || 0)
                    .toLocaleString("en-IN");
        }

        if (dashboardAnomalies) {
            dashboardAnomalies.textContent =
                Number(statistics.anomalies_detected || 0)
                    .toLocaleString("en-IN");
        }

        if (dashboardPending) {
            const pending = records.filter(function (record) {
                return recordStatus(record.inspection) === "pending";
            }).length;

            dashboardPending.textContent = pending.toLocaleString("en-IN");
        }
    }

    async function loadRecords() {
        if (!window.PrometheusAPI) {
            tableBody.textContent = "";
            tableBody.appendChild(createCell("API module not loaded"));
            return;
        }

        try {
            const session = await window.PrometheusAPI.getCurrentUser();
            operatorName =
                (session.user && (session.user.name || session.user.email)) ||
                "Operator";
        } catch (error) {
            console.warn("Could not load current user:", error);
        }

        try {
            const [history, statistics] = await Promise.all([
                window.PrometheusAPI.getHistory(100, 0),
                window.PrometheusAPI.getStatistics()
            ]);

            const records = history.items || [];
            renderRecords(records);
            updateSummary(statistics.statistics || {}, records);
            filterRecords();

            const note = document.getElementById("recordsNote");
            if (note) {
                note.textContent =
                    `Showing ${records.length} of ${history.total} authenticated inspection records.`;
            }

        } catch (error) {
            console.error("Inspection records request failed:", error);

            tableBody.textContent = "";
            const row = document.createElement("tr");
            const cell = createCell(
                "Could not load inspection records: " + error.message
            );
            cell.colSpan = 8;
            cell.style.textAlign = "center";
            cell.style.padding = "25px";
            cell.style.color = "#d9534f";
            row.appendChild(cell);
            tableBody.appendChild(row);
        }
    }

    searchInput.addEventListener("input", filterRecords);
    statusFilter.addEventListener("change", filterRecords);

    loadRecords();
});
