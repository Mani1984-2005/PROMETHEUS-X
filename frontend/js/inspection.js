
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

            if (!file) return;

            const allowedTypes = [
                "image/jpeg",
                "image/png",
                "image/webp"
            ];

            if (!allowedTypes.includes(file.type)) {
                alert("Please select a JPG, PNG or WEBP image.");
                productImage.value = "";
                return;
            }

            if (file.size > 10 * 1024 * 1024) {
                alert("Image size must be less than 10 MB.");
                productImage.value = "";
                return;
            }

            selectedImage = file;

            if (currentImageURL) {
                URL.revokeObjectURL(currentImageURL);
            }

            currentImageURL = URL.createObjectURL(file);

            imagePreview.innerHTML = "";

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
                card.remove();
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

        const status = inspection.is_anomaly
            ? "Anomaly Detected"
            : "No Anomaly Detected";

        document.getElementById("resultStatus").textContent = status;

        document.getElementById("resultSeverity").textContent =
            inspection.severity || "Unknown";

        const probability = inspection.calibrated_anomaly_probability;

        document.getElementById("resultConfidence").textContent =
            typeof probability === "number"
                ? `${(probability * 100).toFixed(2)}% (experimental estimate)`
                : "Not available";

        document.getElementById("resultScore").textContent =
            typeof inspection.anomaly_score === "number"
                ? inspection.anomaly_score.toFixed(4)
                : "Not available";

        // Remove the old demo disclaimer.
        const demoNote = resultDetails.querySelector(".demo-note");
        if (demoNote) {
            demoNote.remove();
        }

        // Add actual inspection details.
        let areaElement = document.getElementById("resultAffectedArea");

        if (!areaElement) {
            areaElement = document.createElement("div");
            areaElement.id = "resultAffectedArea";
            areaElement.className = "result-status";
            resultDetails.appendChild(areaElement);
        }

        areaElement.textContent =
            `Affected Area: ${
                typeof inspection.affected_area_percent === "number"
                    ? inspection.affected_area_percent.toFixed(2) + "%"
                    : "Not available"
            }`;

        // Explain score limitations honestly.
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
            "PatchCore anomaly score is not a probability. " +
            "The likelihood estimate is experimental, severity is heuristic, " +
            "and results should be reviewed by an operator.";

        // Display the actual generated AI images.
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

            inspectButton.disabled = true;
            inspectButton.textContent = "AI Inspecting...";
            imageStatus.textContent = "Sending image to PatchCore AI...";

            try {

                // Send the actual image to FastAPI.
                const response =
                    await window.PrometheusAPI.uploadInspection(
                        selectedImage,
                        "laptop"
                    );

                if (!response || !response.success || !response.inspection) {
                    throw new Error("Backend returned an invalid inspection result.");
                }

                const inspection = response.inspection;

                displayInspectionResult(inspection);

                imageStatus.textContent = "AI inspection completed";
                imageStatus.style.color = "#249B72";

                console.log("Real PatchCore inspection completed:", {
                    productId,
                    productCategory,
                    batchId,
                    imageName: selectedImage.name,
                    inspection
                });

            } catch (error) {

                console.error("Inspection failed:", error);

                imageStatus.textContent = "Inspection failed";
                imageStatus.style.color = "#d9534f";

                alert(
                    "Could not complete AI inspection.\n\n" +
                    error.message +
                    "\n\nCheck that the PROMETHEUS-X backend is running."
                );

            } finally {

                inspectButton.disabled = false;
                inspectButton.textContent = "Start Inspection";

            }

        });
    }

});
