(() => {
    const fig = document.getElementById("fig-advance-column");
    if (!fig) return;
    const find = selector => fig.querySelector(selector);
    const radio = (name, n) => find('input[name="ca-' + name + '"][value="' + n + '"]');
    const value = name => Number(find('input[name="ca-' + name + '"]:checked').value);

    function draw() {
        const mode = value("mode");
        const width = mode / 16;
        const wide = mode === 128;
        // Use four complete blocks in the wide row. The other two strides are fixed.
        const stride = wide ? 32 : width;
        const step = wide ? value("step") : width;
        const blocks = wide ? 4 : 2;
        const target = step / width;
        const i = value("i");
        const j = value("j") % width;
        const key = r => wide ? r % 8 : mode === 64 ? Math.floor(r / 2) % 4 : 0;
        const slot = j ^ key(i);
        const offset = i * stride + slot;
        const advanced = offset + step;

        // At a row boundary, decode the preserved slot with the new row's key.
        const endRow = wide ? i : i + 1;
        const endCol = wide ? j + step : slot ^ key(endRow);
        const physical = endCol ^ key(endRow);
        const recomputed = endRow * stride + physical;

        fig.style.setProperty("--ra-count", width);
        fig.style.setProperty("--ca-blocks", blocks);
        find(".ra-step .bf-switch").hidden = !wide;
        find("[data-fixed]").hidden = wide;
        find("[data-fixed]").textContent = "+" + step + " chunks";
        radio("j", j).checked = true;
        fig.querySelectorAll('[name="ca-j"]').forEach(input => {
            input.parentElement.hidden = Number(input.value) >= width;
        });
        find("[data-layout-label]").textContent = wide
            ? "Row " + i + " · four blocks in one row"
            : "Rows " + i + " and " + endRow + " · one block per row";
        find("[data-stride-label]").textContent = "Stride " + stride + " × 16 B";

        function label(b) { return wide ? "Block " + b : "Row " + (i + b); }
        function fillBlock(group, b, overview) {
            const row = wide ? i : i + b;
            group.querySelectorAll("button").forEach((cell, s) => {
                cell.hidden = s >= width;
                if (cell.hidden) return;
                const col = (wide ? b * width : 0) + (s ^ key(row));
                const address = i * stride + b * width + s;
                const selected = s === slot && (b === 0 || b === target);
                cell.setAttribute("aria-pressed", selected);
                cell.setAttribute("aria-label", "Row " + row + ", column " + col + ", slot " + s + " in block, offset " + address);
                if (!overview) {
                    cell.querySelector("span").textContent = "C" + col;
                    cell.querySelector("b").textContent = address;
                }
                // Reverse the starting block's swizzle, even for clicks in the destination.
                cell.onclick = () => {
                    if (wide && b) radio("step", b * width).checked = true;
                    radio("j", s ^ key(i)).checked = true;
                    draw();
                };
            });
        }

        const jump = find(".ca-jump");
        jump.style.left = (slot + .5) * 100 / (width * blocks) + "%";
        jump.style.width = target * 100 / blocks + "%";
        jump.querySelector("b").textContent = "+" + step;
        fig.querySelectorAll(".ca-blocks > div").forEach((group, b) => {
            group.hidden = b >= blocks;
            if (group.hidden) return;
            group.classList.toggle("ca-target", b === target);
            group.querySelector("span").textContent = label(b);
            fillBlock(group, b, true);
        });
        fig.querySelectorAll(".ra-axis .ra-cells span").forEach((el, s) => el.hidden = s >= width);
        fig.querySelectorAll(".ra-row").forEach((group, n) => {
            const row = n ? endRow : i;
            const b = n ? target : 0;
            group.querySelector("b").textContent = label(b);
            group.querySelector("small").textContent = mode === 32 ? "Linear" : "Key " + key(row);
            group.querySelector(".ra-bits").textContent = mode === 32 ? "" :
                key(row).toString(2).padStart(Math.log2(width), "0") + "₂";
            group.querySelector(".ra-cells").setAttribute("aria-label", label(b) + " in physical order");
            fillBlock(group, b, false);
        });

        const advance = find("[data-advance]");
        advance.querySelector("b").textContent = "advance_offset_by_column<" + step + ">(" + offset + ")";
        advance.querySelector("span").textContent = "offset + step_size";
        advance.querySelector("div").textContent = offset + " + " + step + " chunks";
        advance.querySelector("strong").textContent = "Offset " + advanced;
        const direct = find("[data-recompute]");
        const k = wide ? "i % 8" : "⌊i / 2⌋ % 4";
        direct.querySelector("b").textContent = "get_permuted_offset(" + endRow + ", " + endCol + ")";
        direct.querySelector("span").textContent = "i × stride + " + (mode === 32 ? "j" : "(j ⊕ (" + k + "))");
        direct.querySelector("div").textContent = endRow + " × " + stride + " + " +
            (mode === 32 ? endCol : "(" + endCol + " ⊕ " + key(endRow) + ")");
        direct.querySelector("strong").textContent = endRow * stride + " + " + physical + " = " + recomputed;

        find("[data-coordinates]").textContent = "A[" + i + ", " + j + "] → A[" + endRow + ", " + endCol + "]";
        find("[data-slots]").textContent = "Same slot " + slot;
        find("[data-offsets]").textContent = "Offset " + offset + " → " + advanced;
        let note;
        if (wide) {
            note = "Adding " + step + " leaves the low three bits of the offset unchanged (" +
                slot.toString(2).padStart(3, "0") + "₂). Both columns land in slot " + slot + " of their respective blocks.";
        } else if (mode === 64) {
            note = "Four chunks fill one row. " + (key(i) === key(endRow)
                ? "Both rows share key " + key(i) + ", so slot " + slot + " still holds C" + j + ". Try starting on an odd row."
                : "The key changes from " + key(i) + " to " + key(endRow) + ". In row " + endRow +
                  ", slot " + slot + " holds column " + slot + " ⊕ " + key(endRow) + " = " + endCol + ".");
        } else {
            note = "Two chunks fill one row. With no XOR, adding two reaches column " + j + " in the next row.";
        }
        find("[data-note]").textContent = note;
    }

    fig.addEventListener("change", draw);
    draw();
    find(".ra-body").hidden = false;
})();
