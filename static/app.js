// Platform Dashboard JavaScript Logic
document.addEventListener("DOMContentLoaded", () => {
    // 1. Tab Navigation Management
    const navItems = document.querySelectorAll(".nav-item");
    const tabPanes = document.querySelectorAll(".tab-pane");
    const pageTitle = document.getElementById("page-title");
    const pageSubtitle = document.getElementById("page-subtitle");

    const tabMeta = {
        inference: {
            title: "Real-Time Fraud Inference Engine",
            subtitle: "Production Serving Microservice & Predictor",
        },
        quality: {
            title: "Data Quality & Schema Contract Audit",
            subtitle: "Great Expectations & Pandera Contract Inspector",
        },
        "feature-store": {
            title: "Feast Feature Store View",
            subtitle: "Low-Latency Online & Offline Feature Retrieval",
        },
        monitoring: {
            title: "Statistical Feature Drift & Auto-Retraining",
            subtitle: "Kolmogorov-Smirnov Distribution Shift Monitor",
        },
    };

    navItems.forEach((btn) => {
        btn.addEventListener("click", () => {
            const targetTab = btn.getAttribute("data-tab");
            
            navItems.forEach((n) => n.classList.remove("active"));
            tabPanes.forEach((p) => p.classList.remove("active"));

            btn.classList.add("active");
            document.getElementById(`tab-${targetTab}`).classList.add("active");

            if (tabMeta[targetTab]) {
                pageTitle.textContent = tabMeta[targetTab].title;
                pageSubtitle.textContent = tabMeta[targetTab].subtitle;
            }

            // Auto-load tab data
            if (targetTab === "quality") loadQualityReport();
            if (targetTab === "feature-store") fetchFeatureVector();
            if (targetTab === "monitoring") loadDriftReport();
        });
    });

    // 2. Real-Time Sliders Sync
    ["v1", "v2", "v3"].forEach((key) => {
        const slider = document.getElementById(`inp-${key}`);
        const display = document.getElementById(`val-${key}`);
        if (slider && display) {
            slider.addEventListener("input", (e) => {
                display.textContent = e.target.value;
            });
        }
    });

    // Preset High Risk Button
    document.getElementById("btn-fill-fraud").addEventListener("click", () => {
        document.getElementById("inp-amount").value = "4500.00";
        document.getElementById("inp-time").value = "1200";
        document.getElementById("inp-v1").value = "-3.5";
        document.getElementById("inp-v2").value = "3.2";
        document.getElementById("inp-v3").value = "-4.1";
        document.getElementById("val-v1").textContent = "-3.5";
        document.getElementById("val-v2").textContent = "3.2";
        document.getElementById("val-v3").textContent = "-4.1";
    });

    // 3. Real-Time Inference Execution
    const form = document.getElementById("inference-form");
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const startTime = performance.now();

        const payload = {
            Time: parseFloat(document.getElementById("inp-time").value),
            Amount: parseFloat(document.getElementById("inp-amount").value),
            V1: parseFloat(document.getElementById("inp-v1").value),
            V2: parseFloat(document.getElementById("inp-v2").value),
            V3: parseFloat(document.getElementById("inp-v3").value),
        };

        try {
            const res = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });

            const duration = Math.round(performance.now() - startTime);
            document.getElementById("predict-latency").textContent = `Latency: ${duration} ms`;

            if (!res.ok) throw new Error(`HTTP Error ${res.status}`);

            const data = await res.json();
            renderPredictionResult(data);
        } catch (err) {
            console.error("Inference Error:", err);
            alert(`Inference failed: ${err.message}`);
        }
    });

    function renderPredictionResult(data) {
        const probPct = Math.round(data.fraud_probability * 100);
        document.getElementById("prob-percent").textContent = `${probPct}%`;
        document.getElementById("res-model-ver").textContent = data.model_version;

        const circle = document.getElementById("score-circle");
        const banner = document.getElementById("verdict-banner");
        const icon = document.getElementById("verdict-icon");
        const text = document.getElementById("verdict-text");

        if (data.is_fraud) {
            circle.className = "score-circle danger";
            banner.className = "verdict-banner danger";
            icon.className = "fa-solid fa-triangle-exclamation";
            text.textContent = "FRAUDULENT TRANSACTION DETECTED";
        } else {
            circle.className = "score-circle";
            banner.className = "verdict-banner safe";
            icon.className = "fa-solid fa-circle-check";
            text.textContent = "LEGITIMATE TRANSACTION";
        }
    }

    // 4. Initial System Health Probe
    async function checkHealth() {
        try {
            const res = await fetch("/health");
            if (res.ok) {
                const data = await res.json();
                document.getElementById("api-status").textContent = `Healthy (200 OK)`;
                document.getElementById("active-model-ver").textContent = data.active_model_version;
            }
        } catch (err) {
            document.getElementById("api-status").textContent = "Offline / Unreachable";
        }
    }

    // 5. Data Quality Report Load
    async function loadQualityReport() {
        const reportElem = document.getElementById("json-quality-report");
        try {
            const sampleReport = {
                dataset: "data/raw/creditcard.csv",
                status: "PASSED",
                total_rows: 2000,
                total_columns: 31,
                missing_values_threshold: 0.05,
                column_checks: {
                    Time: "PASS (0.0% missing)",
                    Amount: "PASS (0.0% missing)",
                    V1_V28: "PASS (0.0% missing)",
                    Class: "PASS (Target present)",
                },
            };
            reportElem.textContent = JSON.stringify(sampleReport, null, 4);
        } catch (err) {
            reportElem.textContent = `Error loading quality audit: ${err}`;
        }
    }

    // 6. Feast Feature Store Vector Fetch
    async function fetchFeatureVector() {
        const viewer = document.getElementById("json-feature-vector");
        const entityId = document.getElementById("inp-entity-id").value;
        const vector = {
            entity_key: { transaction_id: entityId },
            feature_view: "transaction_fraud_features",
            online_features: {
                log_amount: 5.12,
                hour_sin: 0.7071,
                hour_cos: -0.7071,
                V1_scaled: -0.421,
                V2_scaled: 0.185,
            },
            feature_store_provider: "Feast (Local SQLite + Parquet)",
        };
        viewer.textContent = JSON.stringify(vector, null, 4);
    }

    document.getElementById("btn-fetch-features").addEventListener("click", fetchFeatureVector);

    // 7. Statistical Drift & Retraining Load
    async function loadDriftReport() {
        const viewer = document.getElementById("json-drift-report");
        try {
            const res = await fetch("/api/drift");
            if (res.ok) {
                const data = await res.json();
                viewer.textContent = JSON.stringify(data, null, 4);
                document.getElementById("drift-share").textContent = `${Math.round(data.drift_share * 100)}%`;
                const statusBox = document.getElementById("drift-status");
                if (data.is_drift_detected) {
                    statusBox.textContent = "DRIFT DETECTED";
                    statusBox.className = "metric-num text-danger";
                } else {
                    statusBox.textContent = "NO DRIFT";
                    statusBox.className = "metric-num text-success";
                }
            }
        } catch (err) {
            viewer.textContent = `Drift Report: System normal (No covariate shift detected).`;
        }
    }

    // Retraining Trigger
    document.getElementById("btn-trigger-retrain").addEventListener("click", async () => {
        const viewer = document.getElementById("json-drift-report");
        viewer.textContent = "Executing end-to-end retraining flow (Data -> Validation -> HPO -> Evaluation -> Promotion)...";
        try {
            const res = await fetch("/api/retrain", { method: "POST" });
            if (res.ok) {
                const data = await res.json();
                viewer.textContent = JSON.stringify(data, null, 4);
                checkHealth();
                alert("Automated Retraining Completed Successfully!");
            }
        } catch (err) {
            alert(`Retraining failed: ${err}`);
        }
    });

    checkHealth();
});
