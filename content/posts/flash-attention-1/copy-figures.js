const laneChoice = document.getElementById("lane-choice");
const laneCells = document.querySelectorAll("#fig-lanes [data-lane]");
function showLane() {
    const lane = Number(laneChoice.value);
    const row = Math.floor(lane / 2);
    const col = 8 * (lane % 2);
    document.getElementById("lane-value").value = lane;
    document.getElementById("lane-from").textContent = `X[${16 + row}, ${32 + col}…${39 + col}]`;
    document.getElementById("lane-to").textContent = `S[${row}, ${col}…${col + 7}]`;
    laneCells.forEach(cell => cell.classList.toggle("cf-selected", Number(cell.dataset.lane) === lane));
}
laneChoice.addEventListener("input", showLane);
showLane();
document.querySelector(".cf-maps").addEventListener("click", event => {
    const cell = event.target.closest("[data-lane]");
    if (cell) {
        laneChoice.value = cell.dataset.lane;
        laneChoice.dispatchEvent(new Event("input", {bubbles: true}));
    }
});

const waitChoice = document.getElementById("wait-choice");
function showGroups() {
    for (const group of document.querySelectorAll("#fig-groups [data-group]")) {
        const complete = Number(group.dataset.group) < 3 - Number(waitChoice.value);
        group.classList.toggle("cf-green", complete);
        group.classList.toggle("cf-warm", !complete);
        group.querySelector("span").textContent = complete ? "Complete" : "May be pending";
    }
}
waitChoice.addEventListener("change", showGroups);
showGroups();

const offsetChoices = document.querySelector("#fig-prefetch .cf-window");
function showPrefetchRange() {
    const start = Number(offsetChoices.querySelector("input:checked").value);
    document.getElementById("prefetch-range").textContent = `Bytes ${start}–${start + 15}`;
}
offsetChoices.addEventListener("change", showPrefetchRange);
showPrefetchRange();

const hintChoice = document.getElementById("hint-choice");
function showHint() {
    document.getElementById("hint-state").textContent = hintChoice.checked
        ? "128 B · optional L2 prefetch hint"
        : "No explicit L2 prefetch-size hint";
}
hintChoice.addEventListener("change", showHint);
showHint();

// Each snapshot follows the issue order of the four-tile example.
// An issued copy may already have completed; only a wait gives the guarantee.
const phases = [
    {tiles: ["T0", "T1", "—"], states: ["Copy issued", "Copy issued", "Empty"],
     note: "Warm-up: issue and commit T0 and T1. Each tile has its own shared slot."},
    {tiles: ["T0", "T1", "—"], states: ["Computing", "Copy may run", "Empty"],
     note: "Iteration 0: wait_group<1>() covers T0. After the block barrier, compute on T0 while T1 may still be copying."},
    {tiles: ["T0", "T1", "T2"], states: ["Released", "Await next wait", "Copy issued"],
     note: "Iteration 0, after compute: all threads finish reading T0 and meet at the barrier. Issue T2 into the empty slot 2 and commit."},
    {tiles: ["T0", "T1", "T2"], states: ["Released", "Computing", "Copy may run"],
     note: "T1 is ready after the wait and block barrier. The T2 copy issued at the end of the previous iteration can overlap this compute."},
    {tiles: ["T0 → T3", "T1", "T2"], states: ["Copy issued", "Released", "Await drain"],
     note: "Iteration 1, after compute: 3 % 3 = 0. T3 can overwrite slot 0 because the block finished reading T0 in iteration 0."},
    {tiles: ["T3", "T1", "T2"], states: ["Read second", "Released", "Read first"],
     note: "Drain: wait_group<0>() and a block barrier establish readiness. Compute on T2 in slot 2, synchronize, then compute on T3 in slot 0."}
];
const phaseChoices = document.querySelector(".cf-phases");
function showPhase() {
    const phase = phases[Number(phaseChoices.querySelector("input:checked").value)];
    document.querySelectorAll(".cf-slots > div").forEach((slot, i) => {
        const action = phase.states[i];
        slot.querySelector("b").textContent = phase.tiles[i];
        slot.querySelector("span").textContent = action;
        slot.classList.toggle("cf-green", action === "Computing" || action.startsWith("Read "));
        slot.classList.toggle("cf-warm", action.startsWith("Copy "));
    });
    document.getElementById("pipe-note").textContent = phase.note;
}
phaseChoices.addEventListener("change", showPhase);
showPhase();
