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
        const topLevel = Math.min(...headings.map(heading => Number(heading.tagName[1])));
        createSectionTrace(headings.filter(heading => heading.tagName === "H" + topLevel), headings);
    }
}

// Keep one outline and one set of anchor targets across both layouts.
function setUpContentsLayout(toc, nav, label) {
    const layout = document.createElement("div");
    layout.className = "reader-layout";
    const column = document.createElement("div");
    column.className = "reader-column";
    const lead = document.createElement("div");
    lead.className = "reader-lead";
    const sidebar = document.createElement("div");
    sidebar.className = "reader-sidebar";
    const series = document.querySelector(".series-nav");
    const seriesMenu = series?.querySelector("details");
    const path = document.querySelector(".reader-path");
    // Change only the title text, keeping any draft indicator intact.
    const title = article.querySelector(".post-title").firstChild;
    const fullTitle = title.textContent;

    // Keep the title and any cover together, ahead of navigation on narrow screens.
    while (article.firstElementChild !== toc) lead.append(article.firstElementChild);
    toc.before(layout);
    layout.append(lead, sidebar, column);
    column.append(content);

    const wide = window.matchMedia("(min-width: 960px)");
    const details = toc.querySelector("details");
    const summary = details.querySelector("summary");
    const caption = summary.querySelector(".details");
    const fullCaption = caption.textContent;
    let sidebarOpen = true;
    function arrange() {
        if (wide.matches) {
            nav.prepend(label);
            sidebar.append(toc);
            caption.textContent = fullCaption;
            if (series) {
                article.before(path);
                sidebar.prepend(series);
                title.textContent = fullTitle;
            }
        } else {
            nav.prepend(toc);
            caption.textContent = "Contents";
            summary.append(label);
            if (series) {
                lead.prepend(series);
                seriesMenu.append(path);
                title.textContent = series.dataset.title;
            }
        }
        if (series) seriesMenu.open = wide.matches;
        details.open = wide.matches && sidebarOpen;
    }
    arrange();
    wide.addEventListener("change", arrange);
    details.addEventListener("toggle", () => {
        if (wide.matches) {
            sidebarOpen = details.open;
        } else if (details.open) {
            // Keep the menu reachable even when the header fills a short viewport.
            if (nav.getBoundingClientRect().bottom > innerHeight * 0.4) {
                nav.scrollIntoView({behavior: "instant"});
            }
            toc.querySelector("[aria-current]")?.scrollIntoView({block: "nearest", behavior: "instant"});
        }
    });
    document.addEventListener("click", event => {
        if (!wide.matches && details.open && !toc.contains(event.target)) details.open = false;
    });
    toc.addEventListener("focusout", event => {
        if (!wide.matches && event.relatedTarget && !toc.contains(event.relatedTarget)) details.open = false;
    });
    document.addEventListener("keydown", event => {
        if (event.key !== "Escape" || wide.matches) return;
        const menu = details.open ? details : seriesMenu;
        if (menu?.open) {
            menu.open = false;
            menu.querySelector("summary").focus();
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
    const headingIndex = new Map(allHeadings.map((heading, i) => [heading.id, i]));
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
        const preview = document.createElement("span");
        preview.className = "section-preview";
        preview.textContent = names[index];
        link.append(preview);
        link.setAttribute("aria-label", names[index]);
        track.append(link);
        return link;
    });
    nav.append(label, position, track);
    const topLink = document.getElementById("top-link");
    if (topLink) position.after(topLink);
    const toc = article.querySelector(".toc");
    if (toc) setUpContentsLayout(toc, nav, label);
    content.before(nav);
    const reveal = toc ? prepareOutline(toc, contentsLinks) : null;
    addFocusMode(nav, position);
    offerResume(nav);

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
        link.addEventListener("click", () => {
            // The new segments use native fragment navigation.
            headings[index].tabIndex = -1;
            hovered = -1;
            showLabel();
        });
        link.addEventListener("pointerenter", event => {
            if (event.pointerType !== "touch") {
                hovered = index;
                showLabel();
            }
        });
        link.addEventListener("pointerleave", () => { hovered = -1; showLabel(); });
        link.addEventListener("focus", () => { focused = index; showLabel(); });
        link.addEventListener("blur", () => { focused = -1; showLabel(); });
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
        let index = Math.max(0, first - 1);
        // Several short final sections can share one scroll destination above the footer.
        if (content.getBoundingClientRect().bottom <= innerHeight + 2) {
            const target = headingIndex.get(document.querySelector(":target")?.id);
            const targetTop = allHeadings[target]?.getBoundingClientRect().top;
            index = targetTop >= edge - 4 && targetTop < innerHeight ? target : allHeadings.length - 1;
        }
        const nextLink = contentsLinks.get(allHeadings[index].id);
        if (nextLink !== activeContentsLink) {
            activeContentsLink?.removeAttribute("aria-current");
            nextLink?.setAttribute("aria-current", "location");
            activeContentsLink = nextLink;
            reveal?.(nextLink);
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
    window.addEventListener("hashchange", schedule);
    window.addEventListener("popstate", schedule);
    // Let the browser save the previous scroll position before a fragment jump.
    // PaperMod's handler scrolls first, then pushes history, breaking Back on instant jumps.
    article.addEventListener("click", event => {
        const link = event.target.closest('a[href^="#"]');
        if (!link || link === topLink || link.closest(".section-track")) return;
        const target = document.getElementById(decodeURIComponent(link.hash.slice(1)));
        if (!target || !content.contains(target)) return;
        event.stopPropagation();
        if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
        if (nav.contains(toc)) toc.querySelector("details").open = false;
        target.tabIndex = -1;
        schedule();
    }, {capture: true});
    article.querySelector(".toc details")?.addEventListener("toggle", schedule);
    new ResizeObserver(schedule).observe(content);
    update();
}

// Follow the active heading while leaving manually opened branches available.
function prepareOutline(toc, links) {
    const branches = [];
    for (const list of toc.querySelectorAll("li > ul")) {
        const parent = list.previousElementSibling;
        if (!parent?.matches("a")) continue;
        const toggle = document.createElement("button");
        toggle.type = "button";
        toggle.className = "branch-toggle";
        toggle.setAttribute("aria-label", "Subsections of " + parent.textContent);
        list.id = "outline-" + branches.length;
        toggle.setAttribute("aria-controls", list.id);
        const branch = {list, parent, pinned: false};
        branch.open = open => {
            list.hidden = !open;
            toggle.setAttribute("aria-expanded", String(open));
        };
        branch.open(false);
        toggle.onclick = () => {
            branch.pinned = list.hidden;
            branch.open(branch.pinned);
        };
        parent.after(toggle);
        branches.push(branch);
    }
    const figures = content.querySelectorAll("figure[data-label]");
    if (figures.length) {
        const group = document.createElement("details");
        group.className = "figure-index";
        const summary = document.createElement("summary");
        summary.textContent = "Figures · " + figures.length;
        group.append(summary);
        for (const figure of figures) {
            const link = document.createElement("a");
            link.href = "#" + figure.id;
            link.textContent = figure.dataset.label;
            group.append(link);
        }
        toc.querySelector(".inner").prepend(group);
    }
    return active => {
        for (const b of branches) b.open(b.pinned || b.parent === active || b.list.contains(active));
        let passed = true;
        for (const link of links.values()) {
            if (link === active) passed = false;
            link.classList.toggle("passed", passed && Boolean(active));
        }
    };
}

function addFocusMode(nav, position) {
    const button = document.createElement("button");
    button.className = "focus-mode";
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    button.title = "Focus mode";
    button.setAttribute("aria-label", "Focus mode");
    button.innerHTML = '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5M7 10h10M7 14h7"/></svg><span>Focus</span>';
    position.after(button);
    button.onclick = () => {
        const mark = readingMark(nav);
        const atTop = window.scrollY < 10;
        const on = document.body.classList.toggle("reader-focus");
        button.setAttribute("aria-pressed", String(on));
        button.lastElementChild.textContent = on ? "Exit focus" : "Focus";
        button.title = on ? "Exit focus mode" : "Focus mode";
        const details = nav.querySelector(".toc > details");
        if (details) details.open = false;
        if (mark && !atTop) goToMark(mark, nav);
    };
    document.addEventListener("keydown", event => {
        if (event.key === "Escape" && document.body.classList.contains("reader-focus") &&
            !document.querySelector("dialog[open]")) button.click();
    });
}

function readingMark(nav) {
    const edge = nav.offsetHeight + 12;
    const children = [...content.children];
    const index = children.findIndex(el => el.offsetHeight && el.getBoundingClientRect().bottom > edge);
    if (index < 0) return null;
    const rect = children[index].getBoundingClientRect();
    if (index === 0 && rect.top > edge) return null;
    const heading = [...children.slice(0, index + 1)].reverse().find(el => el.matches("h1,h2,h3,h4,h5,h6"));
    return {index, heading: heading?.id, ratio: Math.max(0, edge - rect.top) / rect.height};
}

function goToMark(mark, nav) {
    const node = content.children[mark.index];
    if (!node) return;
    const rect = node.getBoundingClientRect();
    window.scrollBy({top: rect.top + mark.ratio * rect.height - nav.offsetHeight - 12, behavior: "instant"});
}

function offerResume(nav) {
    const key = "reading:" + location.pathname;
    let saved;
    try { saved = JSON.parse(localStorage.getItem(key)); } catch { return; }
    const clear = () => {
        try { localStorage.removeItem(key); } catch { /* Storage is optional. */ }
    };
    if (saved && !location.hash && saved.length === content.children.length && content.children[saved.index]) {
        const banner = document.createElement("div");
        banner.className = "resume-reading";
        const resume = document.createElement("button");
        const heading = document.getElementById(saved.heading);
        resume.textContent = "Resume · " + (heading?.textContent.replace(/#$/, "").trim() || saved.percent + "%");
        resume.onclick = () => {
            banner.remove();
            goToMark(saved, nav);
        };
        const dismiss = document.createElement("button");
        dismiss.setAttribute("aria-label", "Forget saved position");
        dismiss.textContent = "×";
        dismiss.onclick = () => { clear(); banner.remove(); };
        banner.append(resume, dismiss);
        nav.before(banner);
    }
    function save() {
        if (window.scrollY < innerHeight / 2 || document.querySelector(".figure-modal[open]")) return;
        const rect = content.getBoundingClientRect();
        if (rect.bottom <= innerHeight + 2) return clear();
        const mark = readingMark(nav);
        if (!mark) return;
        mark.length = content.children.length;
        mark.percent = Math.round(-100 * rect.top / rect.height);
        try { localStorage.setItem(key, JSON.stringify(mark)); } catch { /* Private browsing. */ }
    }
    window.addEventListener("pagehide", save);
    document.addEventListener("visibilitychange", () => { if (document.hidden) save(); });
}
