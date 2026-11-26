
/* =====================================
   PROMETHEUS-X - INSPECTION REPORT
   Real inspection data, images and feedback
==================================== */

document.addEventListener("DOMContentLoaded", function () {

    const params = new URLSearchParams(window.location.search);
    const inspectionId = params.get("id");

    const note = document.getElementById("reportNote");

    function setText(id, value) {
        const element = document.getElementById(id);
        if (element) element.textContent = value;
    }

    function formatDate(timestamp) {
        const date = new Date(timestamp);
        if (Number.isNaN(date.getTime())) return "--";
        return date.toLocaleDateString("en-IN", {
            day: "2-digit",
            month: "short",
            year: "numeric"
        });
    }

    function formatTime(timestamp) {
        const date = new Date(timestamp);
        if (Number.isNaN(date.getTime())) return "--";
        return date.toLocaleTimeString("en-IN", {
            hour: "2-digit",
            minute: "2-digit"
        });
    }

    function setImage(containerId, inspectionId, imageType, altText) {
        const container = document.getElementById(containerId);
        if (!container) return;

        container.textContent = "";

        const image = document.createElement("img");
        image.src = window.PrometheusAPI.getImageUrl(
            inspectionId,
            imageType
        );
        image.alt = altText;
        image.style.width = "100%";
        image.style.maxHeight = "320px";
        image.style.objectFit = "contain";
        image.style.borderRadius = "8px";

        image.onerror = function () {
            container.textContent = "";
            const message = document.createElement("span");
            message.textContent = altText + " could not be loaded.";
            container.appendChild(message);
        };

        container.appendChild(image);
    }

    async function findInspection(targetId) {
        let offset = 0;

        while (true) {
            const history = await window.PrometheusAPI.getHistory(100, offset);
            const items = history.items || [];

            const match = items.find(function (record) {
                return record.inspection_id === targetId;
            });

            if (match) return match;

            offset += items.length;

            if (!items.length || offset >= history.total) {
                return null;
            }
        }
    }

    function renderReport(record, user) {
        const inspection = record.inspection || {};
        const review = inspection.review || {};
        const severity = inspection.severity || {};
        const shift = inspection.distribution_shift || {};

        const isAnomaly = inspection.is_anomaly === true;
        const needsReview = review.review_recommended === true;

        const statusElement = document.getElementById("reportStatus");

        if (statusElement) {
            statusElement.textContent = needsReview
                ? "Review Required"
                : isAnomaly
                    ? "Anomaly"
                    : "Normal";

            statusElement.className =
                "status-badge " +
                (needsReview ? "pending" : isAnomaly ? "anomaly" : "normal");
        }

        setText("reportInspectionId", record.inspection_id || "--");
        setText("reportProductId", "SCREW-" + (
            record.inspection_id || ""
        ).slice(0, 8).toUpperCase());
        setText("reportCategory", "Screw (MVTec AD)");
        setText("reportBatchId", "N/A (single image)");
        setText("reportDate", formatDate(record.timestamp));
        setText("reportTime", formatTime(record.timestamp));
        setText("reportInspector", user || "Operator");

        setText(
            "reportAnomaly",
            isAnomaly ? "Anomaly Detected" : "Normal"
        );
        setText(
            "reportSeverity",
            severity.severity_level
                ? severity.severity_level.charAt(0).toUpperCase() +
                    severity.severity_level.slice(1)
                : "None"
        );
        setText(
            "reportSeverityReason",
            severity.severity_method === "heuristic_area_intensity"
                ? "Heuristic based on affected area and anomaly intensity"
                : severity.severity_method || "Not available"
        );
        setText(
            "reportConfidence",
            typeof inspection.calibrated_anomaly_probability === "number" &&
                Number.isFinite(
                    inspection.calibrated_anomaly_probability
                )
                ? (inspection.calibrated_anomaly_probability * 100).toFixed(2) +
                    "% (experimental estimate)"
                : "Not available"
        );
        setText(
            "reportScore",
            typeof inspection.anomaly_score === "number" &&
                Number.isFinite(inspection.anomaly_score)
                ? inspection.anomaly_score.toFixed(4)
                : "Not available"
        );
        setText(
            "reportArea",
            typeof inspection.affected_area_percent === "number" &&
                Number.isFinite(inspection.affected_area_percent)
                ? inspection.affected_area_percent.toFixed(2) + "%"
                : "Not available"
        );
        setText(
            "reportDrift",
            shift.is_shift_detected === true
                ? "Shift detected"
                : "No shift detected"
        );

        setText("reportReviewStatus", needsReview
            ? "Review required"
            : "Not required");
        setText("reportReviewedBy", "--");
        setText("reportReviewDate", "--");
        setText(
            "reportReviewReason",
            review.review_reason || "No review information available"
        );

        setImage(
            "reportOriginalImage",
            record.inspection_id,
            "original",
            "Original inspection image"
        );
        setImage(
            "reportHeatmapImage",
            record.inspection_id,
            "heatmap",
            "AI anomaly heatmap"
        );
        setImage(
            "reportOverlayImage",
            record.inspection_id,
            "overlay",
            "Predicted-region defect overlay"
        );
        setImage(
            "reportMaskImage",
            record.inspection_id,
            "mask",
            "Predicted anomaly mask"
        );

        if (note) {
            note.textContent =
                "Live report generated from the authenticated FastAPI backend. " +
                "The probability is an experimental anomaly estimate, not " +
                "prediction reliability. Severity is heuristic; operator " +
                "review is recommended.";
        }
    }

    async function submitFeedback() {
        const button = document.getElementById("feedbackSubmitButton");
        const message = document.getElementById("feedbackMessage");
        const category = document.getElementById("feedbackCategory");
        const notes = document.getElementById("feedbackNotes");

        if (!category || !message) return;

        button.disabled = true;
        message.textContent = "Submitting feedback...";

        try {
            const result = await window.PrometheusAPI.submitFeedback(
                inspectionId,
                category.value,
                notes ? notes.value : ""
            );

            if (!result || !result.success) {
                throw new Error("Feedback was not accepted by the backend.");
            }

            message.textContent =
                "Feedback saved successfully: " + result.feedback_record.feedback;
            message.style.color = "#249B72";

            setText("reportReviewStatus", "Operator feedback submitted");
            setText("reportReviewedBy", result.feedback_record.feedback);
            setText(
                "reportReviewDate",
                formatDate(result.feedback_record.timestamp) +
                    " " +
                    formatTime(result.feedback_record.timestamp)
            );
            setText(
                "reportReviewReason",
                result.feedback_record.notes || "No remarks provided"
            );

        } catch (error) {
            console.error("Feedback submission failed:", error);
            message.textContent = "Feedback failed: " + error.message;
            message.style.color = "#d9534f";
        } finally {
            button.disabled = false;
        }
    }

    async function loadReport() {
        if (!window.PrometheusAPI) {
            if (note) note.textContent = "Backend API module is not available.";
            return;
        }

        if (!inspectionId) {
            if (note) {
                note.textContent =
                    "No inspection ID was provided. Open a report from Inspection Records.";
            }
            return;
        }

        try {
            let user = "Operator";

            try {
                const session = await window.PrometheusAPI.getCurrentUser();
                user =
                    (session.user &&
                        (session.user.name || session.user.email)) ||
                    user;
            } catch (error) {
                console.warn("Could not load current user:", error);
            }

            const record = await findInspection(inspectionId);

            if (!record) {
                if (note) {
                    note.textContent =
                        "Inspection " + inspectionId + " was not found.";
                }
                return;
            }

            renderReport(record, user);

            const button = document.getElementById("feedbackSubmitButton");
            if (button) {
                button.addEventListener("click", submitFeedback);
            }

        } catch (error) {
            console.error("Inspection report request failed:", error);

            if (note) {
                note.textContent =
                    "Could not load inspection report: " + error.message;
            }
        }
    }

    loadReport();
});
