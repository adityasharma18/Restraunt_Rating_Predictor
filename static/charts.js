// Hover and keyboard-focus tooltips for the insights charts.
// Every value is also in the chart labels or the "Show as table" view.
(function () {
    const tip = document.getElementById("tooltip");
    if (!tip) return;
    const valueEl = tip.querySelector("strong");
    const labelEl = tip.querySelector("span");

    function show(mark) {
        valueEl.textContent = mark.dataset.tipValue;
        labelEl.textContent = mark.dataset.tipLabel;
        tip.hidden = false;
        const box = mark.getBoundingClientRect();
        const t = tip.getBoundingClientRect();
        let left = box.left + box.width / 2 - t.width / 2;
        left = Math.max(8, Math.min(left, window.innerWidth - t.width - 8));
        let top = box.top - t.height - 10;
        if (top < 8) top = box.bottom + 10;
        tip.style.left = left + window.scrollX + "px";
        tip.style.top = top + window.scrollY + "px";
    }

    function hide() { tip.hidden = true; }

    document.querySelectorAll("[data-tip-value]").forEach((mark) => {
        mark.addEventListener("pointerenter", () => show(mark));
        mark.addEventListener("pointerleave", hide);
        mark.addEventListener("focus", () => show(mark));
        mark.addEventListener("blur", hide);
    });
    window.addEventListener("scroll", hide, { passive: true });
})();
