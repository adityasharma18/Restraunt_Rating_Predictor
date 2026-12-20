// Live predictions: re-score whenever an input changes.
(function () {
    const form = document.getElementById("predict-form");
    const votes = document.getElementById("votes");
    const votesRange = document.getElementById("votes-range");
    const cost = document.getElementById("cost");
    const costRange = document.getElementById("cost-range");
    const meter = document.getElementById("meter");
    const score = document.getElementById("score");
    const stars = document.getElementById("stars");
    const band = document.getElementById("band");
    const note = document.getElementById("note");

    const CIRCUMFERENCE = 339.292;
    const VOTES_MAX = Number(votesRange.dataset.max);
    const LOG_MAX = Math.log1p(VOTES_MAX);

    // The votes slider is logarithmic: most places have under 200 votes, a few have thousands.
    const votesToSlider = (v) => Math.round((1000 * Math.log1p(Math.min(Math.max(v, 0), VOTES_MAX))) / LOG_MAX);
    const sliderToVotes = (s) => Math.round(Math.expm1((s / 1000) * LOG_MAX));

    votesRange.value = votesToSlider(Number(votes.value) || 0);
    votesRange.addEventListener("input", () => { votes.value = sliderToVotes(Number(votesRange.value)); schedule(); });
    votes.addEventListener("input", () => { votesRange.value = votesToSlider(Number(votes.value) || 0); schedule(); });
    costRange.addEventListener("input", () => { cost.value = costRange.value; schedule(); });
    cost.addEventListener("input", () => { costRange.value = Number(cost.value) || 0; schedule(); });
    form.addEventListener("change", (e) => { if (e.target.type !== "range" && e.target.type !== "number") schedule(); });
    form.addEventListener("submit", (e) => { e.preventDefault(); predict(); });

    let timer = null;
    function schedule() {
        clearTimeout(timer);
        timer = setTimeout(predict, 150);
    }

    function readInputs() {
        const data = new FormData(form);
        return {
            votes: votes.value,
            cost: cost.value,
            city: data.get("city"),
            table_booking: data.has("table_booking"),
            online_delivery: data.has("online_delivery"),
            cuisines: data.getAll("cuisines"),
        };
    }

    let requestId = 0;
    async function predict() {
        const id = ++requestId;
        try {
            const res = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(readInputs()),
            });
            const body = await res.json();
            if (id !== requestId) return; // a newer request is on its way
            if (!res.ok) { showError(body.error || "Something went wrong."); return; }
            show(body);
        } catch (err) {
            if (id === requestId) showError("Couldn't reach the server.");
        }
    }

    const factorList = document.getElementById("factors");
    const baseline = document.getElementById("baseline");
    const whyTotal = document.getElementById("why-total");

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function showFactors(result) {
        baseline.textContent = result.baseline.toFixed(2);
        whyTotal.textContent = result.rating.toFixed(1);
        // Scale bars to the biggest effect, but never below 0.3 so small effects look small.
        const top = Math.max(0.3, ...result.factors.map((f) => Math.abs(f.value)));
        factorList.replaceChildren(...result.factors.map((f) => {
            const row = el("li", "factor");
            const name = el("div", "factor-name");
            name.append(el("span", "", f.name), el("small", "", f.detail));
            const track = el("div", "factor-bar");
            const bar = el("span", f.value >= 0 ? "up" : "down");
            bar.style.width = (Math.abs(f.value) / top) * 50 + "%";
            track.append(bar);
            const sign = f.value >= 0 ? "+" : "−";
            row.append(name, track, el("div", "factor-value", sign + Math.abs(f.value).toFixed(2)));
            return row;
        }));
    }

    let shown = parseFloat(score.textContent) || 0;
    function show(result) {
        const { rating, label, color } = result;
        showFactors(result);
        meter.style.stroke = color;
        meter.style.color = color;
        meter.style.strokeDashoffset = CIRCUMFERENCE * (1 - rating / 5);
        stars.style.width = (rating / 5) * 100 + "%";
        band.style.setProperty("--band", color);
        band.textContent = label;
        animateNumber(shown, rating);
        shown = rating;

        const v = Number(votes.value);
        note.textContent = v < 4
            ? "Zomato doesn't usually show a rating until a place has a few votes."
            : `Restaurants like this usually land in the "${label}" range.`;
    }

    function showError(message) {
        note.innerHTML = "";
        const span = document.createElement("span");
        span.className = "error";
        span.textContent = message;
        note.appendChild(span);
    }

    function animateNumber(from, to) {
        const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        if (reduce) { score.textContent = to.toFixed(1); return; }
        const start = performance.now();
        const duration = 600;
        function frame(now) {
            const t = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - t, 3);
            score.textContent = (from + (to - from) * eased).toFixed(1);
            if (t < 1) requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
    }

    predict();
})();
