const article = document.querySelector(".post-single");
const content = article?.querySelector(".post-content");

if (content) {
    for (const code of content.querySelectorAll(".highlight > pre > code")) {
        decorateCodeBlock(code);
    }

    const proseLinks = Array.from(content.querySelectorAll("a[href]:not(.anchor)")).filter(link =>
        /^https?:$/.test(link.protocol) && link.textContent.trim() && !link.querySelector("img, svg, picture"));
    if (proseLinks.length) enableLinkPreviews(proseLinks);

    const headings = Array.from(content.querySelectorAll(":is(h1,h2,h3,h4,h5,h6)[id]"));
    if (headings.length) {
        const toc = article.querySelector(".toc");
        if (toc) setUpContentsLayout(toc);
        const topLevel = Math.min(...headings.map(heading => Number(heading.tagName[1])));
        createSectionTrace(headings.filter(heading => heading.tagName === "H" + topLevel), headings);
    }
}

// Keep one outline and one set of anchor targets across both layouts.
function setUpContentsLayout(toc) {
    const layout = document.createElement("div");
    layout.className = "reader-layout";
    const column = document.createElement("div");
    column.className = "reader-column";
    const lead = document.createElement("div");
    lead.className = "reader-lead";
    const sidebar = document.createElement("div");
    sidebar.className = "reader-sidebar";
    const series = document.querySelector(".series-nav");
    if (series) sidebar.append(series);

    // Keep the title and any cover together, ahead of navigation on narrow screens.
    while (article.firstElementChild !== toc) lead.append(article.firstElementChild);
    toc.before(layout);
    layout.append(lead, sidebar, column);
    sidebar.append(toc);
    column.append(content);

    const wide = window.matchMedia("(min-width: 960px)");
    const details = toc.querySelector("details");
    let inlineOpen = details.open;
    let sidebarOpen = true;
    details.open = wide.matches ? sidebarOpen : inlineOpen;
    wide.addEventListener("change", event => {
        if (event.matches) {
            inlineOpen = details.open;
            details.open = sidebarOpen;
        } else {
            sidebarOpen = details.open;
            details.open = inlineOpen;
        }
    });
}

function decorateCodeBlock(code) {
    const block = code.closest(".highlight");
    const lines = code.textContent.replace(/\n$/, "").split("\n");
    const bar = document.createElement("div");
    bar.className = "code-toolbar";
    const language = document.createElement("span");
    language.textContent = code.dataset.lang || "Code";
    const count = document.createElement("span");
    count.className = "code-count";
    count.textContent = lines.length + (lines.length === 1 ? " line" : " lines");

    bar.append(language, count);
    const copy = block.querySelector(":scope > .copy-code");
    if (copy) bar.append(copy);
    block.prepend(bar);
    block.classList.add("code-panel");
    // Hugo's syntax highlighter emits one outer span per source line.
    if (code.children.length === lines.length && [...code.children].every(line => line.tagName === "SPAN")) {
        code.classList.add("numbered-source");
    }
}

function enableLinkPreviews(links) {
    const tip = document.createElement("div");
    tip.className = "link-destination";
    tip.hidden = true;
    tip.setAttribute("aria-hidden", "true");
    document.body.append(tip);
    let timer;

    function hide() {
        clearTimeout(timer);
        tip.hidden = true;
    }

    function show(link, rect) {
        hide();
        timer = setTimeout(() => {
            const url = new URL(link.href);
            tip.textContent = url.host + url.pathname + url.search + url.hash;
            tip.hidden = false;
            const {width, height} = tip.getBoundingClientRect();
            const left = Math.max(8, Math.min(rect.left, document.documentElement.clientWidth - width - 8));
            const top = rect.top >= height + 12 ? rect.top - height - 7 : rect.bottom + 7;
            tip.style.left = left + "px";
            tip.style.top = Math.max(8, Math.min(top, window.innerHeight - height - 8)) + "px";
            tip.style.setProperty("--tip-accent", getComputedStyle(link).color);
        }, 160);
    }
    for (const link of links) {
        link.classList.toggle("external-reference", link.origin !== location.origin);
        link.addEventListener("pointerenter", event => {
            if (event.pointerType === "touch") return;
            const line = [...link.getClientRects()].find(rect => rect.top <= event.clientY && rect.bottom >= event.clientY);
            show(link, line || link.getBoundingClientRect());
        });
        link.addEventListener("focus", () => {
            if (link.matches(":focus-visible")) show(link, link.getClientRects()[0]);
        });
        link.addEventListener("pointerleave", hide);
        link.addEventListener("blur", hide);
        link.addEventListener("click", hide);
    }
    window.addEventListener("scroll", hide, {passive: true, capture: true});
    window.addEventListener("resize", hide);
    document.addEventListener("keydown", event => { if (event.key === "Escape") hide(); });
}

function createSectionTrace(headings, allHeadings) {
    const contentsLinks = new Map(Array.from(article.querySelectorAll(".toc a[href^='#']"),
        link => [decodeURIComponent(link.hash.slice(1)), link]));
    // Subheadings share the trace segment of their enclosing section.
    let sectionIndex = 0;
    const sections = allHeadings.map(heading => {
        if (heading === headings[sectionIndex + 1]) sectionIndex++;
        return sectionIndex;
    });
    let activeContentsLink;
    const nav = document.createElement("nav");
    nav.className = "section-trace";
    nav.setAttribute("aria-label", "Article sections");
    const label = document.createElement("span");
    label.className = "section-readout";
    const position = document.createElement("span");
    position.className = "section-position";
    const track = document.createElement("div");
    track.className = "section-track";
    const names = headings.map(heading => {
        const copy = heading.cloneNode(true);
        copy.querySelector(".anchor")?.remove();
        return copy.textContent.trim();
    });

    const segments = headings.map((heading, index) => {
        const link = document.createElement("a");
        link.href = "#" + encodeURIComponent(heading.id);
        link.title = names[index];
        link.setAttribute("aria-label", names[index]);
        track.append(link);
        return link;
    });
    nav.append(label, position, track);
    content.before(nav);

    let current = -1;
    let hovered = -1;
    let focused = -1;
    let frame = 0;
    let lastOffset = 0;

    function showLabel() {
        const index = hovered >= 0 ? hovered : focused >= 0 ? focused : current;
        label.textContent = names[index];
        position.textContent = (index + 1) + " / " + headings.length;
    }

    segments.forEach((link, index) => {
        link.addEventListener("pointerenter", event => {
            if (event.pointerType !== "touch") {
                hovered = index;
                showLabel();
            }
        });
        link.addEventListener("pointerleave", () => { hovered = -1; showLabel(); });
        link.addEventListener("focus", () => { focused = index; showLabel(); });
        link.addEventListener("blur", () => { focused = -1; showLabel(); });
        link.addEventListener("click", () => {
            // Move keyboard reading order to the chosen section after the jump.
            headings[index].tabIndex = -1;
            headings[index].focus({preventScroll: true});
        });
    });

    function update() {
        frame = 0;
        const offset = nav.offsetHeight + 12;
        if (offset !== lastOffset) {
            content.style.setProperty("--section-offset", offset + "px");
            lastOffset = offset;
        }
        const edge = offset + 2;
        let first = 0;
        let last = allHeadings.length;
        while (first < last) {
            const middle = Math.floor((first + last) / 2);
            if (allHeadings[middle].getBoundingClientRect().top <= edge) first = middle + 1;
            else last = middle;
        }
        const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
        const index = atEnd ? allHeadings.length - 1 : Math.max(0, first - 1);
        const nextLink = contentsLinks.get(allHeadings[index].id);
        if (nextLink !== activeContentsLink) {
            activeContentsLink?.removeAttribute("aria-current");
            nextLink?.setAttribute("aria-current", "location");
            activeContentsLink = nextLink;
            // Reveal the active row inside a long sidebar without scrolling the article.
            const list = nextLink?.closest(".inner");
            if (list && list.clientHeight && list.scrollHeight > list.clientHeight) {
                const row = nextLink.getBoundingClientRect();
                const panel = list.getBoundingClientRect();
                if (row.top < panel.top) list.scrollTop += row.top - panel.top;
                else if (row.bottom > panel.bottom) list.scrollTop += row.bottom - panel.bottom;
            }
        }
        const next = sections[index];
        if (next !== current) {
            current = next;
            segments.forEach((link, i) => {
                link.classList.toggle("is-read", i < current);
                if (i === current) link.setAttribute("aria-current", "location");
                else link.removeAttribute("aria-current");
            });
            showLabel();
        }
    }

    function schedule() {
        if (!frame) frame = requestAnimationFrame(update);
    }
    window.addEventListener("scroll", schedule, {passive: true});
    window.addEventListener("resize", schedule);
    article.querySelector(".toc details")?.addEventListener("toggle", schedule);
    new ResizeObserver(schedule).observe(content);
    update();
}
