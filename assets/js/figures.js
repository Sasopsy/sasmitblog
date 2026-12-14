(() => {
    const figures = [...document.querySelectorAll("figure[data-label]")];
    const parts = new Map();
    const gallery = document.querySelector(".gallery");
    const pad = n => String(n).padStart(2, "0");

    for (const figure of figures) {
        const part = figure.dataset.part;
        parts.set(part, (parts.get(part) || 0) + 1);
        const number = pad(part) + "." + pad(parts.get(part));
        figure.dataset.number = number;
        const controls = [...figure.querySelectorAll("input, select")];
        const tools = document.createElement("div");
        tools.className = "figure-tools";
        const permalink = document.createElement("a");
        permalink.href = "#" + figure.id;
        permalink.textContent = "FIG " + number;
        permalink.title = "Link to " + figure.dataset.label;
        tools.append(permalink);
        figure.prepend(tools);

        function action(name, title, path, handler) {
            const button = document.createElement("button");
            button.type = "button";
            button.title = title;
            button.setAttribute("aria-label", title);
            button.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="' + path + '"/></svg><span>' + name + '</span>';
            button.addEventListener("click", handler);
            tools.append(button);
            return button;
        }
        if (controls.length) {
            action("Reset", "Reset figure", "M4 11a8 8 0 1 1 2 7M4 4v7h7", () => {
                for (const el of controls) {
                    if (el.tagName === "SELECT") {
                        el.selectedIndex = Math.max(0, [...el.options].findIndex(option => option.defaultSelected));
                    } else if (["radio", "checkbox"].includes(el.type)) {
                        el.checked = el.defaultChecked;
                    } else el.value = el.defaultValue;
                }
                // Let figures reset selections made directly on their diagrams.
                figure.dispatchEvent(new Event("figure-reset"));
                for (const el of controls) {
                    if (el.type === "radio" && !el.checked) continue;
                    el.dispatchEvent(new Event("input", {bubbles: true}));
                    el.dispatchEvent(new Event("change", {bubbles: true}));
                }
            });
        }
        const copy = action("Link", "Copy figure link", "M10 14l4-4M8 11l-3 3a4 4 0 0 0 6 6l3-3M16 13l3-3a4 4 0 0 0-6-6l-3 3", async () => {
            try {
                await navigator.clipboard.writeText(permalink.href);
                copy.classList.add("copied");
                copy.lastElementChild.textContent = "Copied";
                setTimeout(() => {
                    copy.classList.remove("copied");
                    copy.lastElementChild.textContent = "Link";
                }, 1400);
            } catch {
                window.prompt("Copy figure link", permalink.href);
            }
        });
        const expand = action("Expand", "Expand figure", "M4 10V4h6M14 4h6v6M20 14v6h-6M10 20H4v-6", () => {
            const modal = document.createElement("dialog");
            modal.className = "figure-modal";
            modal.setAttribute("aria-label", figure.dataset.label);
            const close = document.createElement("button");
            close.textContent = "Close ×";
            close.className = "figure-close";
            modal.append(close);
            // Keep the exact same elements so all selections and listeners survive.
            const placeholder = document.createElement("div");
            placeholder.style.height = figure.offsetHeight + "px";
            figure.before(placeholder, modal);
            modal.append(figure);
            expand.hidden = true;
            modal.addEventListener("close", () => {
                placeholder.replaceWith(figure);
                modal.remove();
                expand.hidden = false;
                expand.focus({preventScroll: true});
                figure.dispatchEvent(new Event("figure-moved"));
            });
            close.onclick = () => modal.close();
            modal.showModal();
            figure.dispatchEvent(new Event("figure-moved"));
        });
        const slider = figure.querySelector('input[type="range"]');
        if (slider) {
            const lane = document.createElement("input");
            lane.type = "number";
            lane.min = slider.min;
            lane.max = slider.max;
            lane.required = true;
            lane.setAttribute("aria-label", "Lane number");
            lane.className = "lane-number";
            const row = slider.closest("label");
            // Keep the slider label separate from the editable numeric input.
            const wrapper = document.createElement("div");
            wrapper.className = "lane-input";
            row.before(wrapper);
            wrapper.append(row, lane);
            const sync = () => {
                lane.value = slider.value;
                slider.style.setProperty("--fill", 100 * slider.valueAsNumber / Number(slider.max) + "%");
            };
            slider.addEventListener("input", sync);
            lane.addEventListener("input", () => {
                if (!lane.validity.valid) return;
                slider.value = lane.value;
                slider.dispatchEvent(new Event("input", {bubbles: true}));
            });
            lane.addEventListener("blur", sync);
            lane.addEventListener("keydown", event => { if (event.key === "Enter") lane.blur(); });
            sync();
        }
    }

    if (!gallery) return;
    const nav = gallery.querySelector("nav");
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Choose a figure");
    nav.append(select);
    const links = figures.map(figure => {
        const item = figure.closest(".gallery-item");
        item.querySelector(".figure-source").hash = figure.id;
        const link = document.createElement("a");
        link.href = "#" + figure.id;
        const number = document.createElement("small");
        number.textContent = figure.dataset.number;
        link.append(number, figure.dataset.label);
        nav.append(link);
        select.add(new Option(number.textContent + " · " + figure.dataset.label, link.hash));
        return link;
    });
    function display() {
        const current = Math.max(0, links.findIndex(link => link.hash === location.hash));
        for (const [i, link] of links.entries()) {
            figures[i].closest(".gallery-item").hidden = i !== current;
            if (i === current) link.setAttribute("aria-current", "true");
            else link.removeAttribute("aria-current");
        }
        select.selectedIndex = current;
    }
    function choose(hash) {
        if (location.hash !== hash) history.pushState(null, "", hash);
        display();
    }
    links.forEach(link => link.addEventListener("click", event => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        choose(link.hash);
    }));
    select.addEventListener("change", () => choose(select.value));
    window.addEventListener("hashchange", display);
    display();
})();
