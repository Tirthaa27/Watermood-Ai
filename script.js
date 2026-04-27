document.addEventListener("DOMContentLoaded", () => {
    // UI Elements
    const glassesSlider = document.getElementById("glasses");
    const glassesVal = document.getElementById("glasses-val");
    const sleepSlider = document.getElementById("sleep");
    const sleepVal = document.getElementById("sleep-val");
    const moodChips = document.querySelectorAll(".chip");
    const moodInput = document.getElementById("mood");
    const form = document.getElementById("mood-form");
    const loader = document.getElementById("loader");
    
    // Results Elements
    const resultsSection = document.getElementById("results-section");
    const hydrationScore = document.getElementById("hydration-score");
    const hydrationCircle = document.querySelector(".hydration-circle");
    const moodScore = document.getElementById("mood-score");
    const moodCircle = document.querySelector(".mood-circle");
    const stabilityBadge = document.getElementById("stability-badge");
    const riskBadge = document.getElementById("risk-badge");
    const aiSummary = document.getElementById("ai-summary");
    const flagsContainer = document.getElementById("flags-container");
    
    // Sliders sync
    glassesSlider.addEventListener("input", (e) => glassesVal.textContent = e.target.value);
    sleepSlider.addEventListener("input", (e) => sleepVal.textContent = e.target.value);

    // Mood chips interaction
    moodChips.forEach(chip => {
        chip.addEventListener("click", () => {
            moodChips.forEach(c => c.classList.remove("active"));
            chip.classList.add("active");
            moodInput.value = chip.dataset.value;
        });
    });

    // Animate circular progress
    const animateScore = (element, circleElement, targetScore, duration = 1500) => {
        let start = 0;
        const increment = targetScore / (duration / 16);
        
        const update = () => {
            start += increment;
            if (start >= targetScore) start = targetScore;
            
            element.textContent = Math.floor(start);
            circleElement.style.setProperty('--percent', `${start}%`);
            
            if (start < targetScore) {
                requestAnimationFrame(update);
            }
        };
        requestAnimationFrame(update);
    };

    // Handle Form Submit
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const payload = {
            glasses: parseFloat(glassesSlider.value),
            sleep: parseFloat(sleepSlider.value),
            mood: moodInput.value,
            activity: document.getElementById("activity").value,
            weather: document.getElementById("weather").value
        };

        loader.classList.add("active");
        
        try {
            const response = await fetch("/api/analyze", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            
            const data = await response.json();
            
            if (data.status === "ok") {
                displayResults(data.result);
                fetchInsights();
            } else {
                alert("Error analyzing data. Please try again.");
            }
        } catch (error) {
            console.error("Analysis Error:", error);
            alert("Failed to connect to the server.");
        } finally {
            setTimeout(() => loader.classList.remove("active"), 500);
        }
    });

    // Display Results
    function displayResults(result) {
        resultsSection.classList.remove("hidden");
        
        // Scroll to results smoothly
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

        // Animate Scores
        animateScore(hydrationScore, hydrationCircle, result.hydration_score);
        animateScore(moodScore, moodCircle, result.mood_score);

        // Update Badges
        stabilityBadge.textContent = `Stability: ${result.mood_stability}`;
        stabilityBadge.dataset.level = result.mood_stability;
        
        riskBadge.textContent = `Risk: ${result.risk_level}`;
        riskBadge.dataset.level = result.risk_level;

        // Update Summary
        let summaryHtml = `
            <p style="margin-bottom: 10px;"><strong>Analysis Complete:</strong> The pipeline processed your data in ${result.pipeline_elapsed_s}s.</p>
        `;
        if (result.pattern_flags && result.pattern_flags.length > 0) {
            summaryHtml += `<p>We detected <strong>${result.pattern_flags.length}</strong> notable pattern(s) in your current log.</p>`;
        } else {
            summaryHtml += `<p>Your current wellness markers look stable.</p>`;
        }
        aiSummary.innerHTML = summaryHtml;

        // Update Flags
        flagsContainer.innerHTML = '';
        if (result.pattern_flags && result.pattern_flags.length > 0) {
            result.pattern_flags.forEach(flag => {
                const div = document.createElement("div");
                div.className = `flag-item severity-${flag.severity}`;
                div.innerHTML = `
                    <strong>${flag.flag.replace(/_/g, ' ').toUpperCase()}</strong>
                    <p>${flag.message}</p>
                `;
                flagsContainer.appendChild(div);
            });
        } else {
            flagsContainer.innerHTML = '<p class="empty-text">No unusual patterns detected. Keep it up!</p>';
        }
    }

    // Fetch Trends/Insights
    async function fetchInsights() {
        const trendsContent = document.getElementById("trends-content");
        try {
            const response = await fetch("/api/insights");
            const data = await response.json();
            
            if (data.message) {
                trendsContent.innerHTML = `<p class="empty-text">${data.message}</p>`;
                return;
            }

            let html = '';
            
            // Patterns
            if (data.patterns && data.patterns.length > 0) {
                data.patterns.forEach(p => {
                    let typeClass = p.type.includes('positive') ? 'positive' : (p.type.includes('negative') ? 'negative' : 'neutral');
                    let icon = p.type.includes('positive') ? 'fa-arrow-trend-up' : (p.type.includes('negative') ? 'fa-arrow-trend-down' : 'fa-link');
                    
                    html += `
                        <div class="trend-item ${typeClass}">
                            <div class="trend-icon"><i class="fa-solid ${icon}"></i></div>
                            <div class="trend-content">
                                <h4>${p.title}</h4>
                                <p>${p.detail}</p>
                            </div>
                        </div>
                    `;
                });
            } else {
                html += '<p class="empty-text">No significant historical trends established yet.</p>';
            }

            trendsContent.innerHTML = html;
            
        } catch (error) {
            console.error("Insights Error:", error);
            trendsContent.innerHTML = '<p class="empty-text" style="color: var(--color-danger)">Failed to load trends.</p>';
        }
    }

    // Refresh Trends
    document.getElementById("refresh-trends").addEventListener("click", () => {
        fetchInsights();
    });

    // Initial fetch if history exists
    fetchInsights();
});
