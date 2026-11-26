
/* =====================================
   PROMETHEUS-X - LIVE INSPECTION
   Real PatchCore Backend Integration
===================================== */

document.addEventListener("DOMContentLoaded", function () {

    const productImage = document.getElementById("productImage");
    const imagePreview = document.getElementById("imagePreview");
    const imageStatus = document.getElementById("imageStatus");
    const inspectButton = document.getElementById("inspectButton");

    const resultPlaceholder = document.getElementById("resultPlaceholder");
    const resultDetails = document.getElementById("resultDetails");

    let selectedImage = null;
    let currentImageURL = null;
    let activeRequestId = 0;

    function setPlaceholder(title, message) {
        const heading = resultPlaceholder.querySelector("h4");
        const description = resultPlaceholder.querySelector("p");
        if (heading) heading.textContent = title;
        if (description) description.textContent = message;
    }

    function clearInspectionResults() {
        resultPlaceholder.hidden = false;
        resultDetails.hidden = true;
        setPlaceholder(
            "Awaiting Inspection",
            "Upload a product image and start inspection to view the analysis."
        );

        const imageSection = document.getElementById("aiImageResults");
        if (imageSection) imageSection.remove();

        [
            "resultStatus",
            "resultModelClass",
            "resultSeverity",
            "resultConfidence",
            "resultScore",
            "resultAffectedArea",
            "resultSeverityDetails",
            "resultReviewReason"
        ].forEach(function (id) {
            const element = document.getElementById(id);
            if (element) element.textContent = "--";
        });
    }

    // Ensure the API connection is loaded.
    if (!window.PrometheusAPI) {
        console.error("PROMETHEUS-X API module is not loaded.");
        if (imageStatus) {
            imageStatus.textContent = "API module not loaded";
        }
        return;
    }

    // IMAGE UPLOAD AND PREVIEW
    if (productImage) {

        productImage.addEventListener("change", function () {
            const file = productImage.files[0];
            activeRequestId += 1;
            selectedImage = null;

            if (currentImageURL) {
                URL.revokeObjectURL(currentImageURL);
                currentImageURL = null;
            }

            imagePreview.textContent = "";
            clearInspectionResults();

            if (inspectButton) {
                inspectButton.disabled = false;
                inspectButton.textContent = "Start Inspection";
            }

            if (!file) {
                imageStatus.textContent = "No image selected";
                imageStatus.style.color = "";
                return;
            }

            const allowedTypes = [
                "image/jpeg",
                "image/png",
                "image/webp"
            ];

            if (!allowedTypes.includes(file.type)) {
                imageStatus.textContent =
                    "Please select a JPG, PNG or WEBP image.";
                imageStatus.style.color = "#d9534f";
                productImage.value = "";
                return;
            }

            if (file.size > 10 * 1024 * 1024) {
                imageStatus.textContent = "Image size must be less than 10 MB.";
                imageStatus.style.color = "#d9534f";
                productImage.value = "";
                return;
            }

            selectedImage = file;
            currentImageURL = URL.createObjectURL(file);

            const previewImage = document.createElement("img");
            previewImage.src = currentImageURL;
            previewImage.alt = "Uploaded product image";

            imagePreview.appendChild(previewImage);

            imageStatus.textContent = "Image selected successfully";
            imageStatus.style.color = "#249B72";

            resultPlaceholder.hidden = false;
            resultDetails.hidden = true;

            console.log("Selected image:", file.name);
        });
    }


    // DISPLAY INSPECTION IMAGES
    function displayInspectionImages(inspectionId) {

        let imageSection = document.getElementById("aiImageResults");

        if (!imageSection) {
            imageSection = document.createElement("div");
            imageSection.id = "aiImageResults";
            imageSection.style.marginTop = "24px";
            imageSection.style.display = "grid";
            imageSection.style.gridTemplateColumns =
                "repeat(auto-fit, minmax(180px, 1fr))";
            imageSection.style.gap = "16px";

            resultDetails.appendChild(imageSection);
        }

        imageSection.innerHTML = "";

        const imageTypes = [
            { type: "original", title: "Original Image" },
            { type: "heatmap", title: "AI Anomaly Heatmap" },
            { type: "overlay", title: "Defect Overlay" },
            { type: "mask", title: "Binary Defect Mask" }
        ];

        imageTypes.forEach(function (item) {

            const card = document.createElement("div");
            card.style.minWidth = "0";

            const heading = document.createElement("h4");
            heading.textContent = item.title;

            const image = document.createElement("img");
            image.src = window.PrometheusAPI.getImageUrl(
                inspectionId,
                item.type
            );

            image.alt = item.title;
            image.loading = "lazy";
            image.style.width = "100%";
            image.style.maxHeight = "220px";
            image.style.objectFit = "contain";
            image.style.borderRadius = "8px";
            image.style.background = "#f4f4f4";

            image.onerror = function () {
                image.remove();
                const message = document.createElement("p");
                message.textContent = item.title + " could not be loaded.";
                card.appendChild(message);
            };

            card.appendChild(heading);
            card.appendChild(image);
            imageSection.appendChild(card);
        });
    }


    // DISPLAY REAL BACKEND RESULTS
    function displayInspectionResult(inspection) {

        resultPlaceholder.hidden = true;
        resultDetails.hidden = false;

        const review = inspection.review || {};
        const isAnomaly = inspection.is_anomaly === true;
        const status = review.review_recommended === true
            ? "Review Required"
            : isAnomaly
            ? "Anomaly Detected"
            : "Normal";

        document.getElementById("resultStatus").textContent = status;
        document.getElementById("resultModelClass").textContent =
            isAnomaly ? "Anomaly" : "Normal";

        const severity = inspection.severity || {};
        const severityLevel = typeof severity.severity_level === "string"
            ? severity.severity_level
            : "Not available";

        document.getElementById("resultSeverity").textContent =
            severityLevel.charAt(0).toUpperCase() + severityLevel.slice(1);

        const severityDetails = document.getElementById(
            "resultSeverityDetails"
        );
        if (severityDetails) {
            const method = severity.severity_method ===
                "heuristic_area_intensity"
                ? "Heuristic based on affected area and anomaly intensity"
                : severity.severity_method || "Method not available";
            const meanIntensity =
                typeof severity.mean_anomaly_intensity === "number"
                    ? severity.mean_anomaly_intensity.toFixed(4)
                    : "not available";
            const peakIntensity =
                typeof severity.peak_anomaly_intensity === "number"
                    ? severity.peak_anomaly_intensity.toFixed(4)
                    : "not available";
            severityDetails.textContent =
                `${method}; mean intensity ${meanIntensity}, ` +
                `peak intensity ${peakIntensity}.`;
        }

        const probability = inspection.calibrated_anomaly_probability;

        document.getElementById("resultConfidence").textContent =
            typeof probability === "number" && Number.isFinite(probability)
                ? `${(probability * 100).toFixed(2)}% (experimental estimate)`
                : "Not available";

        document.getElementById("resultScore").textContent =
            typeof inspection.anomaly_score === "number" &&
                Number.isFinite(inspection.anomaly_score)
                ? inspection.anomaly_score.toFixed(4)
                : "Not available";

        const demoNote = resultDetails.querySelector(".demo-note");
        if (demoNote) {
            demoNote.remove();
        }

        const areaElement = document.getElementById("resultAffectedArea");
        if (areaElement) {
            areaElement.textContent =
                typeof inspection.affected_area_percent === "number" &&
                    Number.isFinite(inspection.affected_area_percent)
                    ? inspection.affected_area_percent.toFixed(2) + "%"
                    : "Not available";
        }

        const reviewReason = document.getElementById("resultReviewReason");
        if (reviewReason) {
            reviewReason.textContent = review.review_recommended === true
                ? "Human review required: " +
                    (review.review_reason || "reason not provided")
                : "No human review recommended.";
        }

        let note = document.getElementById("aiResultNote");

        if (!note) {
            note = document.createElement("p");
            note.id = "aiResultNote";
            note.style.marginTop = "12px";
            note.style.fontSize = "12px";
            note.style.color = "#777";
            resultDetails.appendChild(note);
        }

        note.textContent =
            "PatchCore anomaly score is not a probability. The displayed " +
            "probability is an experimental anomaly estimate, not prediction " +
            "reliability. Severity is a heuristic estimate.";

        if (inspection.inspection_id) {
            displayInspectionImages(inspection.inspection_id);
        }
    }


    // START REAL AI INSPECTION
    if (inspectButton) {

        inspectButton.addEventListener("click", async function () {

            const productId =
                document.getElementById("productId").value.trim();

            const productCategory =
                document.getElementById("productCategory").value;

            const batchId =
                document.getElementById("batchId").value.trim();

            if (!productId) {
                alert("Please enter the Product ID.");
                return;
            }

            if (!productCategory) {
                alert("Please select a Product Category.");
                return;
            }

            if (!batchId) {
                alert("Please enter the Batch ID.");
                return;
            }

            if (!selectedImage) {
                alert("Please upload a product image.");
                return;
            }

            const requestId = ++activeRequestId;
            const imageToInspect = selectedImage;
            inspectButton.disabled = true;
            inspectButton.textContent = "AI Inspecting...";
            imageStatus.textContent = "Sending image to PatchCore AI...";
            imageStatus.style.color = "";
            resultPlaceholder.hidden = false;
            resultDetails.hidden = true;
            setPlaceholder(
                "Inspection in progress",
                "PatchCore is analyzing the selected product image."
            );

            try {
                const response =
                    await window.PrometheusAPI.uploadInspection(
                        imageToInspect,
                        "laptop"
                    );

                if (!response || !response.success || !response.inspection) {
                    throw new Error("Backend returned an invalid inspection result.");
                }

                const inspection = response.inspection;
                if (!inspection.inspection_id) {
                    throw new Error("Backend response is missing its inspection ID.");
                }

                if (
                    requestId !== activeRequestId ||
                    imageToInspect !== selectedImage
                ) {
                    return;
                }

                displayInspectionResult(inspection);

                imageStatus.textContent = "AI inspection completed";
                imageStatus.style.color = "#249B72";

                console.log("Real PatchCore inspection completed:", {
                    productId,
                    productCategory,
                    batchId,
                    imageName: imageToInspect.name,
                    inspection
                });

            } catch (error) {

                console.error("Inspection failed:", error);

                if (requestId === activeRequestId) {
                    imageStatus.textContent =
                        "Inspection failed: " + error.message;
                    imageStatus.style.color = "#d9534f";
                    resultPlaceholder.hidden = false;
                    setPlaceholder(
                        "Inspection failed",
                        error.message + " Check that the backend is running."
                    );
                }

            } finally {

                if (requestId === activeRequestId) {
                    inspectButton.disabled = false;
                    inspectButton.textContent = "Start Inspection";
                }

            }

        });
    }

});
