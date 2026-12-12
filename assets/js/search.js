(() => {
    const dialog = document.querySelector(".search-dialog");
    const input = dialog.querySelector("input");
    const results = dialog.querySelector(".search-results");
    const status = dialog.querySelector("[role=status]");
    const trigger = document.createElement("button");
    trigger.className = "open-search";
    trigger.title = "Search (⌘ K or Ctrl K)";
    trigger.setAttribute("aria-label", "Search");
    trigger.setAttribute("aria-keyshortcuts", "Meta+k Control+k");
    trigger.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg>';
    document.getElementById("menu").appendChild(document.createElement("li")).append(trigger);
    // Accept both PTX spelling (cp.async) and C++ wrapper spelling (cp_async).
    const normalize = text => text.toLowerCase().replace(/[._]/g, " ");
    let items;
    function render() {
        if (!items) return;
        const query = normalize(input.value.trim());
        const words = query.split(/\s+/);
        const matches = items.filter(item => !query ? !item.url.includes("#") :
            words.every(word => item.search.includes(word)));
        function rank(item) {
            const name = normalize(item.name);
            return name === query ? 0 : name.includes(query) ? 1 : words.every(w => name.includes(w)) ? 2 : 3;
        }
        if (query) matches.sort((a,b) => rank(a) - rank(b));
        status.textContent = !matches.length ? "No matches. Try another term." :
            query ? matches.length + (matches.length === 1 ? " result" : " results") : "Browse the blog";
        results.replaceChildren();
        for (const item of matches) {
            const link = document.createElement("a");
            link.href = item.url;
            const meta = document.createElement("small");
            meta.textContent = item.group;
            link.append(item.name, meta);
            results.append(link);
        }
        results.scrollTop = 0;
    }
    async function open() {
        if (document.querySelector("dialog[open]")) return;
        input.value = "";
        dialog.showModal();
        input.focus();
        if (!items) {
            status.textContent = "Loading articles…";
            try {
                const response = await fetch(dialog.dataset.index);
                if (!response.ok) throw Error();
                items = (await response.json()).map(item => ({...item,
                    search: normalize([item.name, item.group, item.text].join(" "))}));
            } catch {
                status.textContent = "Couldn’t load the index. Close and reopen search to retry.";
                return;
            }
        }
        render();
    }
    trigger.addEventListener("click", open);
    document.addEventListener("keydown", event => {
        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
            event.preventDefault();
            if (dialog.open) dialog.close();
            else open();
        }
    });
    dialog.querySelector("button").onclick = () => dialog.close();
    dialog.addEventListener("click", e => {
        if (e.target === dialog || e.target.closest("a")) dialog.close();
    });
    input.addEventListener("input", render);
    dialog.addEventListener("keydown", event => {
        if (event.key === "Enter" && event.target === input) {
            event.preventDefault();
            results.firstElementChild?.click();
        }
        if (!["ArrowDown","ArrowUp"].includes(event.key)) return;
        event.preventDefault();
        const down = event.key === "ArrowDown";
        const target = event.target === input ? (down ? results.firstElementChild : results.lastElementChild)
            : (down ? event.target.nextElementSibling : event.target.previousElementSibling);
        (target || input).focus();
    });
})();
