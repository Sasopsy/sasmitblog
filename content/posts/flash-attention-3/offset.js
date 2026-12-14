(() => {
    const fig = document.getElementById("fig-permuted-offset");
    if (!fig) return;
    const find = selector => fig.querySelector(selector);
    const value = name => Number(find('input[name="po-' + name + '"]:checked').value);
    const cells = fig.querySelectorAll(".po-grid button");
    const steps = fig.querySelectorAll(".po-step");
    const strip = fig.querySelectorAll(".po-strip button");
    let i = 2, j = 0;

    function draw() {
        const mode = value("mode");
        const stride = mode === 128 ? value("stride") : mode / 16;
        if (stride !== 16) find('input[name="po-window"][value="0"]').checked = true;
        const start = value("window");
        // Each line shows eight consecutive chunks, split into whole rows for narrow strides.
        const width = Math.min(8, stride);
        const rowsPerLine = 8 / width;
        i %= 8 * rowsPerLine;
        j = start + j % width;
        const firstRow = i - i % rowsPerLine;
        const position = (i - firstRow) * width + j - start;
        const key = r => mode === 128 ? r % 8 : mode === 64 ? Math.floor(r / 2) % 4 : 0;
        const base = i * stride;
        const slot = j ^ key(i);
        const offset = base + slot;
        const bank = offset * 4 % 32;

        find(".po-stride .bf-switch").hidden = mode !== 128;
        find("[data-fixed]").hidden = mode === 128;
        find("[data-fixed]").textContent = stride;
        find("[data-window]").hidden = stride !== 16;
        const span = Math.max(8, stride);
        fig.style.setProperty("--po-span", span);
        fig.style.setProperty("--po-groups", rowsPerLine);
        find("[data-guide]").textContent = rowsPerLine === 1
            ? "Pick a logical cell to trace its offset. Each line shows eight 16-byte chunks."
            : "Each 128-byte line holds " + rowsPerLine + " rows of " + width + " chunks. Column j restarts at each divider. Pick an offset to trace it.";
        fig.querySelectorAll("[data-col]").forEach((col, c) => {
            col.textContent = start + c % width;
            col.classList.toggle("po-axis", c === position);
            col.classList.toggle("po-divider", c > 0 && c % width === 0);
        });
        fig.querySelectorAll("[data-row]").forEach((row, line) => {
            const first = line * rowsPerLine;
            row.textContent = rowsPerLine === 1 ? first : first + "–" + (first + rowsPerLine - 1);
            row.classList.toggle("po-axis", first === firstRow);
        });
        for (const cell of cells) {
            const pos = Number(cell.dataset.position);
            const r = Number(cell.dataset.line) * rowsPerLine + Math.floor(pos / width);
            const c = start + pos % width;
            cell.classList.toggle("po-divider", pos > 0 && pos % width === 0);
            const address = r * stride + (c ^ key(r));
            cell.textContent = address;
            cell.onclick = () => select(r, c);
            cell.classList.toggle("po-row", r === i);
            cell.setAttribute("aria-pressed", r === i && c === j);
            cell.setAttribute("aria-label", "Row " + r + ", column " + c + ", offset " + address);
            cell.tabIndex = r === i && c === j ? 0 : -1;
        }

        find("[data-call]").textContent = "get_permuted_offset(" + i + ", " + j + ")";
        function step(n, formula, substitution) {
            steps[n].children[1].textContent = formula;
            steps[n].querySelector("b").textContent = substitution;
        }
        step(0, "i × stride", i + " × " + stride + " = " + base);
        if (mode === 128) step(1, "i % 8", i + " % 8 = " + key(i));
        else if (mode === 64) step(1, "⌊i / 2⌋ % 4", "⌊" + i + " / 2⌋ % 4 = " + Math.floor(i / 2) + " % 4 = " + key(i));
        else step(1, "None", "No swizzle");
        if (mode === 32) step(2, "j", "j = " + j);
        else step(2, "j ⊕ key", j + " ⊕ " + key(i) + " = " + slot);
        step(3, "base + slot", base + " + " + slot + " = " + offset);

        find("[data-order]").textContent = "Physical memory · logical column, offset, bank range";
        fig.querySelectorAll(".po-groups span").forEach((group, n) => {
            group.hidden = n >= rowsPerLine;
            group.textContent = "Row " + (firstRow + n);
            group.classList.toggle("po-axis", firstRow + n === i);
        });
        strip.forEach((cell, s) => {
            cell.hidden = s >= span;
            if (cell.hidden) return;
            // Invert the permutation using the key of the row that owns this slot.
            const r = firstRow + Math.floor(s / stride);
            const c = (s % stride) ^ key(r);
            const address = firstRow * stride + s;
            const firstBank = address * 4 % 32;
            const banks = firstBank + "–" + (firstBank + 3);
            cell.querySelector("span").textContent = "C" + c;
            cell.querySelector("b").textContent = address;
            cell.querySelector("small").textContent = banks;
            cell.classList.toggle("po-divider", s > 0 && s % stride === 0);
            cell.setAttribute("aria-pressed", address === offset);
            cell.setAttribute("aria-label", "Row " + r + ", column " + c + ", offset " + address + ", banks " + banks);
            cell.onclick = () => select(r, c);
        });
        find("[data-return]").textContent = "A[" + i + ", " + j + "] → offset " + offset;
        find("[data-bytes]").textContent = offset + " × 16 B → bytes " + offset * 16 + "–" + (offset * 16 + 15);
        find("[data-banks]").textContent = "Banks " + bank + "–" + (bank + 3);
        const notes = {
            128: stride === 16 ? "XOR changes only the low three bits. Columns 0–7 and 8–15 stay in their own eight-chunk blocks."
                               : "Each row uses its own key. Follow one column down the grid to see its physical slot change.",
            64: "Rows " + (i & ~1) + " and " + (i | 1) + " share key " + key(i) + ". Their row bases differ by four chunks, so the same slot lands 16 banks away.",
            32: "Four rows cover all 32 banks. Each row starts eight banks later and keeps its columns in order. The bank pattern repeats every four rows."
        };
        find("[data-note]").textContent = notes[mode] + " Bank numbers assume the base starts at bank 0.";
    }

    function select(row, col) {
        i = row;
        j = col;
        find('input[name="po-window"][value="' + (j >= 8 ? 8 : 0) + '"]').checked = true;
        draw();
    }
    find(".po-grid").addEventListener("keydown", event => {
        if (!event.key.startsWith("Arrow")) return;
        const move = {ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0]}[event.key];
        if (!move) return;
        event.preventDefault();
        const {line, position} = event.target.dataset;
        const next = find('.po-grid [data-line="' + (+line + move[0]) + '"][data-position="' + (+position + move[1]) + '"]');
        if (next) next.click();
        else if (value("mode") === 128 && value("stride") === 16 && move[1] && j + move[1] >= 0 && j + move[1] < 16) {
            select(i, j + move[1]);
        } else return;
        find('.po-grid [aria-pressed="true"]').focus();
    });
    fig.addEventListener("change", draw);
    fig.addEventListener("figure-reset", () => select(2, 0));
    draw();
    find(".po-body").hidden = false;
})();
