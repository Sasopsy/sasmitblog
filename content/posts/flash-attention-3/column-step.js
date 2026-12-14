(() => {
    const fig = document.getElementById("fig-column-step");
    if (!fig) return;
    const find = selector => fig.querySelector(selector);
    const value = name => Number(find('[name="si-' + name + '"]:checked').value);
    const select = (name, n) => { find('[name="si-' + name + '"][value="' + n + '"]').checked = true; };
    const schedule = fig.querySelectorAll(".si-schedule label");

    // Mirror the step_idx overload. The addition is in chunks, not bytes.
    function operation(mode, size, idx) {
        if (mode === 128 && size === 2) {
            return {mask: idx % 2 ? 6 : 2, add: idx % 4 === 3 ? 8 : 0};
        }
        if (mode === 128 || (mode === 64 && size === 2)) {
            return {mask: size, add: idx % 2 ? 2 * size : 0};
        }
        return {mask: 0, add: size};
    }

    function draw() {
        const mode = value("mode"), size = value("step"), idx = value("idx");
        const width = mode / 16, stride = mode === 128 ? 32 : width;
        // Start in the first step-sized group so the mask cycle starts at index zero.
        const starts = Math.min(width, size);
        const i = value("i"), j = value("j") % starts;
        select("j", j);
        fig.style.setProperty("--ra-count", width);
        find(".ra-j").style.setProperty("--ra-count", starts);
        fig.querySelectorAll('[name="si-j"]').forEach(input => {
            input.parentElement.hidden = Number(input.value) >= starts;
        });
        const key = row => mode === 128 ? row % 8 : mode === 64 ? Math.floor(row / 2) % 4 : 0;
        const base = i * stride;
        let offset = base + (j ^ key(i));
        schedule.forEach((label, n) => {
            const {mask, add} = operation(mode, size, n);
            if (n < idx) offset = (offset ^ mask) + add;
            label.querySelector("span").textContent = mask || "–";
            label.lastElementChild.textContent = "+" + add;
            label.classList.toggle("si-carry", Boolean(add && mask));
            label.querySelector("input").setAttribute("aria-label", "Step " + n +
                (mask ? ", XOR " + mask : ", no XOR") + ", add " + add);
        });
        const {mask, add} = operation(mode, size, idx);
        const intermediate = offset ^ mask;
        const advanced = intermediate + add;

        // Independently map the requested jump count to the layout. The step
        // pattern keeps the initial key even if a jump crosses a row boundary.
        const distance = j + (idx + 1) * size;
        const endRow = i + Math.floor(distance / stride);
        const endCol = (distance % stride) ^ key(i) ^ key(endRow);
        const physical = endCol ^ key(endRow);
        const recomputed = endRow * stride + physical;
        const row = Math.floor(offset / stride);
        const col = (offset % stride) ^ key(row);

        const movement = row === endRow ? "C" + col + " → C" + endCol
            : "[" + row + "," + col + "] → [" + endRow + "," + endCol + "]";
        find("[data-current]").textContent = "Step " + idx + " · " + movement;
        find("[data-prev]").disabled = idx === 0;
        find("[data-next]").disabled = idx === schedule.length - 1;
        find("[data-stride-label]").textContent = "Stride " + stride + " × 16 B";
        fig.querySelectorAll(".ra-axis .ra-cells span").forEach((label, s) => label.hidden = s >= width);
        fig.querySelectorAll(".ra-row").forEach((line, side) => {
            const address = side ? advanced : offset;
            const r = Math.floor(address / stride);
            const block = address - address % width;
            const title = "Row " + r;
            line.querySelector("b").textContent = title;
            line.querySelector("small").textContent = mode === 32 ? "Linear" : "Key " + key(r);
            line.querySelector(".ra-cells").setAttribute("aria-label", (side ? "To " : "From ") + title);
            line.querySelectorAll("button").forEach((cell, s) => {
                cell.hidden = s >= width;
                if (cell.hidden) return;
                const addr = block + s;
                const c = (addr % stride) ^ key(r);
                cell.querySelector("span").textContent = "C" + c;
                cell.querySelector("b").textContent = addr;
                cell.setAttribute("aria-pressed", address === addr);
                cell.setAttribute("aria-label", title + ", column " + c + ", slot " + s + ", offset " + addr);
                // Invert this cell into the starting column and jump number.
                const logical = (addr - base) ^ key(i);
                const n = Math.floor(logical / size) - side;
                cell.disabled = n < 0 || n >= schedule.length || logical % size >= starts;
                cell.onclick = () => {
                    select("j", logical % size);
                    select("idx", n);
                    draw();
                };
            });
        });

        const bits = mask.toString(2).padStart(Math.log2(width), "0");
        find("[data-op]").textContent = mask ? "⊕ " + mask + " (" + bits + "₂)" : "No XOR";
        find("[data-add]").textContent = "+" + add + " chunks";
        const center = addr => (addr % width + .5) * 800 / width;
        const x = center(offset), y = center(intermediate);
        find(".si-route path").setAttribute("d", "M" + x + " 0 C" + x + " 28 " + y + " 22 " + y + " 50");
        find("[data-intermediate]").style.gridColumn = intermediate % width + 1;
        find("[data-intermediate]").textContent = intermediate;

        const advance = find("[data-advance]");
        advance.querySelector("b").textContent = "advance_offset_by_column<" + size + ">(" + offset + ", " + idx + ")";
        advance.querySelector("span").textContent = mask ? "(offset ⊕ step mask) + block jump" : "offset + step_size";
        advance.querySelector("div").textContent = mask ? "(" + offset + " ⊕ " + mask + ") + " + add : offset + " + " + add;
        advance.querySelector("strong").textContent = intermediate + " + " + add + " = " + advanced;
        const direct = find("[data-recompute]");
        const k = mode === 128 ? "i % 8" : "⌊i / 2⌋ % 4";
        direct.querySelector("b").textContent = "get_permuted_offset(" + endRow + ", " + endCol + ")";
        direct.querySelector("span").textContent = "i × stride + " + (mode === 32 ? "j" : "(j ⊕ (" + k + "))");
        direct.querySelector("div").textContent = endRow + " × " + stride + " + " +
            (mode === 32 ? endCol : "(" + endCol + " ⊕ " + key(endRow) + ")");
        direct.querySelector("strong").textContent = endRow * stride + " + " + physical + " = " + recomputed;
        find("[data-coordinates]").textContent = "A[" + row + ", " + col + "] → A[" + endRow + ", " + endCol + "]";
        find("[data-slots]").textContent = "Slot " + offset % width + " → " + advanced % width;
        find("[data-offsets]").textContent = "Offset " + offset + " → " + advanced;

        let why;
        if (!mask) {
            why = "The jump spans " + (size === width ? "one full block" : "two full blocks") +
                ". This branch adds " + size + " directly and ignores step_idx.";
        } else {
            const period = width / size;
            why = (period === 4 ? "Step " + idx + " is " + (idx % 2 ? "odd" : "even") +
                ", so the mask is " + mask + ". " : "Each step flips the " + mask + "s bit. ") +
                idx + " % " + period + " = " + idx % period + ", so " +
                (add ? "add " + add + " to enter the next block." : "stay in the same block.");
        }
        if (row !== endRow && key(row) !== key(endRow)) {
            why += " The new row uses key " + key(endRow) + ", so slot " + advanced % width +
                " now holds C" + endCol + ".";
        }
        find("[data-note]").textContent = why;
    }

    for (const [selector, delta] of [["[data-prev]", -1], ["[data-next]", 1]]) {
        find(selector).onclick = () => {
            select("idx", value("idx") + delta);
            draw();
        };
    }
    fig.addEventListener("change", draw);
    draw();
    find(".ra-body").hidden = false;
})();
