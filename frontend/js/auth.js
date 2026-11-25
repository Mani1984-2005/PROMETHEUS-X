
/* =====================================
   PROMETHEUS-X - SHARED AUTHENTICATION
===================================== */

(async function () {
    "use strict";

    const API_BASE_URL = (function () {
        const hostname = window.location.hostname;

        if (hostname === "localhost" || hostname === "127.0.0.1") {
            return `http://${hostname}:8000`;
        }

        return "http://127.0.0.1:8000";
    })();

    const isPagesFolder = window.location.pathname.includes("/pages/");

    const loginUrl = isPagesFolder
        ? "../login.html"
        : "login.html";

    // Hide protected content until authentication is verified.
    document.body.style.visibility = "hidden";

    // Handle logout across all dashboard pages.
    document.querySelectorAll("a.nav-link").forEach(link => {
        if (link.textContent.trim().toLowerCase() === "logout") {
            link.addEventListener("click", async event => {
                event.preventDefault();

                try {
                    await fetch(`${API_BASE_URL}/api/v1/auth/logout`, {
                        method: "POST",
                        credentials: "include"
                    });
                } catch (error) {
                    console.error("Logout request failed:", error);
                }

                window.location.replace(loginUrl);
            });
        }
    });

    // Verify the current application session.
    try {
        const response = await fetch(
            `${API_BASE_URL}/api/v1/auth/me`,
            {
                credentials: "include"
            }
        );

        if (!response.ok) {
            throw new Error("Authentication required.");
        }

        const session = await response.json();

        if (!session.success || !session.authenticated) {
            throw new Error("Invalid application session.");
        }

        // Authentication successful.
        document.body.style.visibility = "visible";

    } catch (error) {
        console.warn("Authentication check failed:", error);
        window.location.replace(loginUrl);
    }
})();
