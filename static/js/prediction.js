/**
 * Churn Prediction form handling, Country-City cascade, live /api/predict inference,
 * and SQLite prediction history loading.
 */
document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("predictionForm");
    const countrySelect = document.getElementById("Country");
    const citySelect = document.getElementById("City");
    const errBox = document.getElementById("predictFormError");
    const submitBtn = document.getElementById("predictSubmitBtn");
    const spinner = document.getElementById("predictBtnSpinner");
    const btnIcon = document.getElementById("predictBtnIcon");

    const PRESETS = {
        loyal: {
            Age: 35,
            Gender: "Female",
            Country: "India",
            City: "Delhi",
            Membership_Years: 4.5,
            Login_Frequency: 26,
            Session_Duration_Avg: 44.0,
            Pages_Per_Session: 13.5,
            Cart_Abandonment_Rate: 18.0,
            Wishlist_Items: 8,
            Total_Purchases: 28,
            Average_Order_Value: 145.0,
            Days_Since_Last_Purchase: 6,
            Discount_Usage_Rate: 28.0,
            Returns_Rate: 2.5,
            Email_Open_Rate: 52.0,
            Customer_Service_Calls: 1,
            Product_Reviews_Written: 9,
            Social_Media_Engagement_Score: 72.0,
            Mobile_App_Usage: 48.0,
            Payment_Method_Diversity: 4,
            Credit_Balance: 4200,
            Signup_Quarter: "Q1",
        },
        risk: {
            Age: 46,
            Gender: "Male",
            Country: "USA",
            City: "New York",
            Membership_Years: 0.8,
            Login_Frequency: 3,
            Session_Duration_Avg: 9.5,
            Pages_Per_Session: 2.1,
            Cart_Abandonment_Rate: 84.5,
            Wishlist_Items: 1,
            Total_Purchases: 2,
            Average_Order_Value: 78.0,
            Days_Since_Last_Purchase: 95,
            Discount_Usage_Rate: 65.0,
            Returns_Rate: 26.0,
            Email_Open_Rate: 4.5,
            Customer_Service_Calls: 10,
            Product_Reviews_Written: 0,
            Social_Media_Engagement_Score: 8.0,
            Mobile_App_Usage: 4.0,
            Payment_Method_Diversity: 1,
            Credit_Balance: 120,
            Signup_Quarter: "Q4",
        },
    };

    function populateCities(country, preferredCity = null) {
        const cities = (window.COUNTRY_CITIES_MAP && window.COUNTRY_CITIES_MAP[country]) || [];
        citySelect.innerHTML = cities
            .map((city) => `<option value="${city}">${city}</option>`)
            .join("");
        if (preferredCity && cities.includes(preferredCity)) {
            citySelect.value = preferredCity;
        }
    }

    function applyPreset(presetObj) {
        Object.entries(presetObj).forEach(([key, val]) => {
            if (key === "Country") {
                countrySelect.value = val;
                populateCities(val, presetObj.City);
            } else if (key !== "City") {
                const el = document.getElementById(key);
                if (el) el.value = val;
            }
        });
    }

    countrySelect.addEventListener("change", () => populateCities(countrySelect.value));
    populateCities(countrySelect.value, "New York");

    document.getElementById("presetLoyalBtn").addEventListener("click", () => applyPreset(PRESETS.loyal));
    document.getElementById("presetRiskBtn").addEventListener("click", () => applyPreset(PRESETS.risk));
    document.getElementById("resetFormBtn").addEventListener("click", () => {
        form.reset();
        populateCities(countrySelect.value);
        errBox.classList.add("d-none");
    });

    async function loadPredictionHistory() {
        const tbody = document.getElementById("predictionHistoryBody");
        try {
            const res = await fetch("/api/predictions/history?limit=8");
            const data = await res.json();
            if (!res.ok) throw new Error(data.error);

            if (!data.predictions.length) {
                tbody.innerHTML = '<tr><td colspan="5" class="text-center text-muted-custom py-3">No predictions yet. Submit the form to test.</td></tr>';
                return;
            }
            tbody.innerHTML = data.predictions
                .map((p) => `
                    <tr>
                        <td>#${p.id}</td>
                        <td>
                            ${p.predicted_churn === 1
                                ? '<span class="status-pill danger">Churn</span>'
                                : '<span class="status-pill healthy">Not Churn</span>'}
                        </td>
                        <td>${(p.churn_probability * 100).toFixed(1)}%</td>
                        <td>${p.risk_level}</td>
                        <td><span class="status-pill primary">C${p.assigned_cluster}</span></td>
                    </tr>
                `)
                .join("");
        } catch (err) {
            tbody.innerHTML = `<tr><td colspan="5" class="text-center text-danger py-2">${err.message}</td></tr>`;
        }
    }

    document.getElementById("refreshHistoryBtn").addEventListener("click", loadPredictionHistory);

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        errBox.classList.add("d-none");

        if (!form.checkValidity()) {
            form.reportValidity();
            return;
        }

        const formData = new FormData(form);
        const payload = {};
        for (const [k, v] of formData.entries()) {
            payload[k] = v;
        }

        submitBtn.disabled = true;
        spinner.classList.remove("d-none");
        btnIcon.classList.add("d-none");

        try {
            const res = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || "Prediction request failed");

            document.getElementById("predictionPlaceholder").classList.add("d-none");
            document.getElementById("predictionResultCard").classList.remove("d-none");

            const resClass = document.getElementById("resPredictionClass");
            resClass.textContent = data.prediction_label;
            resClass.className = `fw-bold mb-0 mt-1 ${data.predicted_churn === 1 ? "text-danger" : "text-success"}`;

            const riskBadge = document.getElementById("resRiskBadge");
            const badgeMap = { danger: "danger", warning: "warning", success: "healthy" };
            riskBadge.className = `status-pill ${badgeMap[data.risk.color] || "primary"}`;
            riskBadge.textContent = data.risk.level;

            document.getElementById("resProbabilityPct").textContent = `${data.churn_probability_pct}%`;
            const fill = document.getElementById("resGaugeFill");
            fill.style.width = `${Math.min(100, Math.max(2, data.churn_probability_pct))}%`;
            fill.className = `risk-gauge-fill bg-${data.risk.color}`;

            document.getElementById("resRiskDesc").textContent = data.risk.description;
            document.getElementById("resClusterBadge").textContent = `Cluster ${data.assigned_cluster}`;
            document.getElementById("resPredId").textContent = `#${data.prediction_id}`;

            const d = data.customer_details;
            document.getElementById("resCustomerSnapshot").innerHTML = `
                <div class="col-6">Location: <strong>${d.City}, ${d.Country}</strong></div>
                <div class="col-6">Purchases: <strong>${d.Total_Purchases}</strong> (AOV $${d.Average_Order_Value})</div>
                <div class="col-6">Cart Aband.: <strong>${d.Cart_Abandonment_Rate}%</strong></div>
                <div class="col-6">Days Inactive: <strong>${d.Days_Since_Last_Purchase}d</strong></div>
                <div class="col-6">Login Freq: <strong>${d.Login_Frequency}</strong></div>
                <div class="col-6">Service Calls: <strong>${d.Customer_Service_Calls}</strong></div>
            `;

            document.getElementById("resSuggestionsList").innerHTML = data.retention_suggestions
                .map((s) => `
                    <div class="p-2 rounded border border-custom">
                        <div class="d-flex justify-content-between align-items-center mb-1">
                            <strong class="small">${s.title}</strong>
                            <span class="badge ${s.priority === "High" ? "text-bg-danger" : s.priority === "Medium" ? "text-bg-warning" : "text-bg-success"}">${s.priority}</span>
                        </div>
                        <div class="small text-muted-custom">${s.detail}</div>
                    </div>
                `)
                .join("");

            loadPredictionHistory();
        } catch (err) {
            errBox.textContent = err.message;
            errBox.classList.remove("d-none");
        } finally {
            submitBtn.disabled = false;
            spinner.classList.add("d-none");
            btnIcon.classList.remove("d-none");
        }
    });

    loadPredictionHistory();
});
