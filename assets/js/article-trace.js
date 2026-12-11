const index = document.querySelector(".writing-index");
const caption = index.querySelector(".trace-caption");

if (caption) {
    const defaultCaption = caption.textContent;
    const links = Array.from(index.querySelectorAll(".trace-lane a, .topic-posts a"));
    let hovered;
    let focused;

    function updateTrace() {
        const active = hovered || focused;
        links.forEach(link => link.classList.toggle("trace-active", Boolean(active && link.href === active.href)));
        caption.textContent = active ? active.getAttribute("aria-label") || active.textContent : defaultCaption;
    }

    for (const link of links) {
        link.addEventListener("pointerenter", event => {
            if (event.pointerType === "touch") return;
            hovered = link;
            updateTrace();
        });
        link.addEventListener("pointerleave", () => {
            hovered = null;
            updateTrace();
        });
        link.addEventListener("focus", () => {
            focused = link;
            updateTrace();
        });
        link.addEventListener("blur", () => {
            focused = null;
            updateTrace();
        });
    }
}
