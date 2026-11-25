
/* =====================================
   PROMETHEUS-X - BACKEND API
===================================== */

(function () {
    "use strict";

    // Use the same host the frontend is served from so the signed
    // session cookie is same-site and sent with API requests.
    const API_BASE_URL = (function () {
        const hostname = window.location.hostname;

        if (hostname === "localhost" || hostname === "127.0.0.1") {
            return `http://${hostname}:8000`;
        }

        return "http://127.0.0.1:8000";
    })();

    async function request(endpoint, options = {}) {
        const response = await fetch(`${API_BASE_URL}${endpoint}`, {
            ...options,
            credentials: "include"
        });

        let data;

        try {
            data = await response.json();
        } catch {
            data = null;
        }

        if (!response.ok) {
            throw new Error(
                data?.detail || `Backend request failed (${response.status})`
            );
        }

        return data;
    }

    window.PrometheusAPI = {

        health() {
            return request("/health");
        },

        uploadInspection(file, source = "laptop") {
            const formData = new FormData();

            formData.append("file", file);
            formData.append("source", source);

            return request("/api/v1/inspect/upload", {
                method: "POST",
                body: formData
            });
        },

        getHistory(limit = 20, offset = 0) {
            return request(
                `/api/v1/inspect/history?limit=${limit}&offset=${offset}`
            );
        },

        getStatistics() {
            return request("/api/v1/inspect/stats");
        },

        getImageUrl(inspectionId, imageType) {
            const allowedTypes = [
                "original",
                "heatmap",
                "overlay",
                "mask"
            ];

            if (!allowedTypes.includes(imageType)) {
                throw new Error("Invalid inspection image type");
            }

            return `${API_BASE_URL}/api/v1/inspect/${encodeURIComponent(inspectionId)}/image/${imageType}`;
        },

        submitFeedback(inspectionId, feedback, notes = "") {
            return request(
                `/api/v1/inspect/${encodeURIComponent(inspectionId)}/feedback`,
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({
                        feedback,
                        notes
                    })
                }
            );
        },

        // Google Sign-In
        googleLogin(credential) {
            return request("/api/v1/auth/google", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ credential })
            });
        },

        // Check application session
        getCurrentUser() {
            return request("/api/v1/auth/me");
        },

        // Logout
        logout() {
            return request("/api/v1/auth/logout", {
                method: "POST"
            });
        }
    };

})();
