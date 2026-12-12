const archive = document.querySelector(".timeline");
const filters = archive.querySelector(".topic-filters");
const buttons = filters.querySelectorAll("button");
const years = archive.querySelectorAll(".timeline-year");
const count = archive.querySelector(".timeline-count");

function selectTopic(topic) {
    for (const button of buttons) {
        button.setAttribute("aria-pressed", String(button.dataset.topic === topic));
    }
    let total = 0;
    for (const year of years) {
        let visible = 0;
        for (const row of year.querySelectorAll("li")) {
            row.hidden = Boolean(topic && row.dataset.topic !== topic);
            if (!row.hidden) visible++;
        }
        year.hidden = visible === 0;
        total += visible;
    }
    count.textContent = total + (total === 1 ? " article" : " articles");
}

for (const button of buttons) {
    button.addEventListener("click", () => selectTopic(button.dataset.topic));
}
filters.hidden = false;
