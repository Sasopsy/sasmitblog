function tileOrigin(tile) {
    return { row: 8 * (tile % 2), col: 8 * Math.floor(tile / 2) };
}

function setupLoadInspector(figure) {
    const slider = figure.querySelector('input[type="range"]');
    const transposed = figure.dataset.inspector === "transpose";
    const tiles = figure.querySelectorAll("[data-tile]");
    const registers = figure.querySelectorAll("[data-register]");

    function update() {
        const count = Number(figure.querySelector("input:checked").value);
        const lane = Number(slider.value);
        const addressTile = Math.floor(lane / 8);
        const addressRow = lane % 8;
        const row = Math.floor(lane / 4);
        const col = 2 * (lane % 4);
        figure.dataset.count = count;
        figure.querySelector("output").value = lane;

        const patchRow = (addressTile % 2) * 8 + addressRow;
        const chunk = Math.floor(addressTile / 2);
        const supplies = addressTile < count;
        figure.querySelector("[data-address]").textContent = supplies
            ? `&hugeTile[${patchRow}][${chunk}]` : "No unique row start";
        figure.querySelector("[data-source]").textContent = supplies
            ? `Row ${patchRow}, columns ${8 * chunk}–${8 * chunk + 7}`
            : `Lanes 0–${8 * count - 1} supply the row starts.`;

        for (const tile of tiles) {
            const index = Number(tile.dataset.tile);
            tile.hidden = index >= count;
            if (tile.hidden) continue;
            for (const cell of tile.querySelectorAll("i")) {
                const r = Number(cell.dataset.r);
                const c = Number(cell.dataset.c);
                const received = transposed
                    ? c === row && Math.floor(r / 2) === lane % 4
                    : r === row && Math.floor(c / 2) === lane % 4;
                cell.classList.toggle("ld-received", received);
                cell.classList.toggle("ld-supplied", index === addressTile && r === addressRow);
            }
            const { row: rowBase, col: colBase } = tileOrigin(index);
            const pair = registers[index].querySelector("span");
            pair.textContent = transposed
                ? `A[${rowBase + col}…${rowBase + col + 1}, ${colBase + row}]`
                : `A[${rowBase + row}, ${colBase + col}…${colBase + col + 1}]`;
        }
        for (const register of registers) register.hidden = Number(register.dataset.register) >= count;
    }

    for (const size of figure.querySelectorAll('input[type="radio"]')) size.addEventListener("change", update);
    slider.addEventListener("input", update);
    update();
}
for (const figure of document.querySelectorAll("[data-inspector]")) setupLoadInspector(figure);

function accumulatorPair(lane, register) {
    return { row: Math.floor(lane / 4) + 8 * register, col: 2 * (lane % 4) };
}

function setupOutputFragment(figure) {
    const slider = figure.querySelector('input[type="range"]');
    const rows = figure.querySelectorAll("[data-row]");
    const registers = figure.querySelectorAll("[data-packed]");

    function update() {
        const lane = Number(slider.value);
        const { row: group, col } = accumulatorPair(lane, 0);
        figure.querySelector("output").value = lane;
        figure.querySelector("[data-group]").textContent =
            `Lanes ${4 * group}–${4 * group + 3} · rows ${group}, ${group + 8}`;
        figure.querySelector("[data-register-heading]").textContent = `Lane ${lane}’s packed registers`;
        for (const row of rows) {
            const inGroup = Number(row.dataset.row) % 8 === group;
            row.querySelectorAll("i").forEach((cell, c) => {
                cell.classList.toggle("fragment-owned", inGroup && (c === col || c === col + 1));
            });
        }
        for (const register of registers) {
            const row = group + 8 * Number(register.dataset.packed);
            register.children[0].textContent = `(${row}, ${col})`;
            register.children[1].textContent = `(${row}, ${col + 1})`;
        }
    }
    slider.addEventListener("input", update);
    update();
}
const outputFragment = document.getElementById("fig-output-fragment");
if (outputFragment) setupOutputFragment(outputFragment);

function setupFragmentCalculator(figure) {
    const laneSlider = figure.querySelector("#calc-lane");
    const transpose = figure.querySelector("#calc-trans");
    const grid = figure.querySelector(".ld-tiles");
    const pairs = figure.querySelectorAll("[data-pair]");
    const indices = figure.querySelectorAll('input[name="calc-index"]');
    const steps = {};
    for (const node of figure.querySelectorAll("[data-step]")) steps[node.dataset.step] = node;

    function update() {
        const count = Number(figure.querySelector('input[name="calc-layout"]:checked').value);
        const lane = Number(laneSlider.value);
        figure.querySelector("output").value = lane;
        grid.dataset.count = count;
        for (const pair of pairs) pair.hidden = Number(pair.dataset.pair) >= count;
        for (const index of indices) index.disabled = Number(index.value) >= 2 * count;
        const selected = Number(figure.querySelector('input[name="calc-index"]:checked').value);
        const elem = Math.min(selected, 2 * count - 1);
        indices[elem].checked = true;

        const addressTile = Math.floor(lane / 8) % count;
        const addressBase = tileOrigin(addressTile);
        const addressRow = addressBase.row + lane % 8;
        const chunk = addressBase.col / 8;
        steps["address-tile"].textContent = `= (${lane} / 8) % ${count} = ${addressTile}`;
        steps["address-base"].textContent = `= tile_origin(${addressTile}) = (${addressBase.row}, ${addressBase.col})`;
        steps["address-row"].textContent = `= ${addressBase.row} + ${lane} % 8 = ${addressRow}`;
        steps.chunk.textContent = `= ${addressBase.col} / 8 = ${chunk}`;
        steps.pointer.textContent = `&hugeTile[${addressRow}][${chunk}]`;
        steps.repeat.hidden = lane < 8 * count;
        steps.repeat.textContent = `Repeats lane ${lane % (8 * count)}’s address.`;

        const tile = Math.floor(elem / 2);
        const base = tileOrigin(tile);
        const row = Math.floor(lane / 4);
        const col = 2 * (lane % 4) + elem % 2;
        const localRow = transpose.checked ? col : row;
        const localCol = transpose.checked ? row : col;
        const resultRow = base.row + localRow;
        const resultCol = base.col + localCol;
        steps.reg.textContent = `= ${elem} / 2 = ${tile} → R${tile}`;
        steps.base.textContent = `= tile_origin(${tile}) = (${base.row}, ${base.col})`;
        steps.row.textContent = `= ${lane} / 4 = ${row}`;
        steps.col.textContent = `= 2 × (${lane} % 4) + ${elem} % 2 = ${col}`;
        steps.swap.hidden = !transpose.checked;
        steps["swap-values"].textContent = `(${row}, ${col}) → (${col}, ${row})`;
        steps["sum-formula"].textContent = transpose.checked
            ? "coord = base + (col, row)"
            : "coord = base + (row, col)";
        steps.sum.textContent = `= (${base.row}, ${base.col}) + (${localRow}, ${localCol}) = (${resultRow}, ${resultCol})`;
        steps.element.textContent = `R${tile} · A[${resultRow}, ${resultCol}]`;

        for (const panel of grid.children) {
            const index = Number(panel.dataset.tile);
            panel.hidden = index >= count;
            panel.querySelectorAll("i").forEach((cell, i) => {
                cell.classList.toggle("ld-supplied", index === addressTile && Math.floor(i / 8) === lane % 8);
                cell.classList.toggle("ld-received", index === tile && i === localRow * 8 + localCol);
            });
        }
    }

    figure.addEventListener("input", update);
    update();
}
const calculator = document.getElementById("fig-fragment-calc");
if (calculator) setupFragmentCalculator(calculator);
