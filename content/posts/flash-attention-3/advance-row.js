(() => {
    const fig = document.getElementById("fig-advance-row");
    if (!fig) return;
    const find = selector => fig.querySelector(selector);
    const value = name => Number(find('input[name="ra-' + name + '"]:checked').value);
    const choose = (name, n) => { find('input[name="ra-' + name + '"][value="' + n + '"]').checked = true; };
    const paths = fig.querySelectorAll(".ra-bridge path");
    const rows = fig.querySelectorAll(".ra-row");

    function calculation(selector, call, formula, substitution, total) {
        const panel = find(selector);
        panel.querySelector("b").textContent = call;
        panel.querySelector("span").textContent = formula;
        panel.querySelector("div").textContent = substitution;
        panel.querySelector("strong").textContent = total;
    }

    function draw() {
        const mode = value("mode");
        const stride = mode / 16;
        const linear = mode === 32;
        // The swizzled helpers accept four rows or a multiple of eight.
        if (!linear && value("step") < 4) choose("step", 4);
        fig.querySelectorAll('[name="ra-step"]').forEach(input => {
            input.parentElement.hidden = !linear && Number(input.value) < 4;
        });
        const step = value("step");
        const i = value("i");
        const j = value("j") % stride;
        choose("j", j);
        fig.querySelectorAll('[name="ra-j"]').forEach(input => {
            input.parentElement.hidden = Number(input.value) >= stride;
        });
        const end = i + step;
        const key = row => mode === 128 ? row % 8 : mode === 64 ? Math.floor(row / 2) % 4 : 0;
        const from = j ^ key(i);
        const to = j ^ key(end);
        const offset = i * stride + from;

        // Compute the two sides independently. Only the shortcut starts from offset.
        const mask = step === 4 && !linear ? stride / 2 : 0;
        const advanced = (offset ^ mask) + step * stride;
        const recomputed = end * stride + to;

        fig.style.setProperty("--ra-count", stride);
        find("[data-stride-label]").textContent = "Stride " + stride + " × 16 B";
        find("[data-jump]").textContent = "+" + step + " rows";
        find("[data-mask]").textContent = mask ? "⊕ " + mask + " (" + mask.toString(2) + "₂)" : "No XOR";
        fig.querySelectorAll(".ra-axis .ra-cells span").forEach((label, s) => {
            label.hidden = s >= stride;
        });

        rows.forEach((row, n) => {
            const r = n ? end : i;
            row.querySelector("b").textContent = "Row " + r;
            row.querySelector("small").textContent = linear ? "Linear" : "Key " + key(r);
            row.querySelector(".ra-bits").textContent = linear ? "" :
                key(r).toString(2).padStart(Math.log2(stride), "0") + "₂";
            row.querySelector(".ra-cells").setAttribute("aria-label", "Row " + r + " in physical order");
            row.querySelectorAll("button").forEach((cell, slot) => {
                cell.hidden = slot >= stride;
                if (cell.hidden) return;
                const col = slot ^ key(r);
                const address = r * stride + slot;
                cell.querySelector("span").textContent = "C" + col;
                cell.querySelector("b").textContent = address;
                cell.setAttribute("aria-pressed", col === j);
                cell.setAttribute("aria-label", "Row " + r + ", column " + col + ", slot " + slot + ", offset " + address);
                // The column radios expose the same choices to keyboard users.
                cell.onclick = () => find('[name="ra-j"][value="' + col + '"]').click();
            });
        });

        // Each path follows one logical column. Paint the selected path on top.
        const center = slot => (slot + .5) * 800 / stride;
        paths.forEach((path, col) => {
            if (col >= stride) {
                path.removeAttribute("d");
                return;
            }
            const x = center(col ^ key(i)), y = center(col ^ key(end));
            path.setAttribute("d", "M" + x + " 0 C" + x + " 32 " + y + " 32 " + y + " 64");
        });
        paths[j].parentNode.append(paths[j]);

        const flip = term => mask ? "(" + term + " ⊕ " + mask + ")" : term;
        calculation("[data-advance]", "advance_offset_by_row<" + step + ">(" + offset + ")",
            flip("offset") + " + " + step + " × stride",
            flip(offset) + " + " + step + " × " + stride,
            (offset ^ mask) + " + " + step * stride + " = " + advanced);

        const slotExpr = (r, c) => {
            if (linear) return c;
            const k = mode === 128 ? r + " % 8" : "⌊" + r + " / 2⌋ % 4";
            return "(" + c + " ⊕ (" + k + "))";
        };
        calculation("[data-recompute]", "get_permuted_offset(" + end + ", " + j + ")",
            "i × stride + " + slotExpr("i", "j"),
            end + " × " + stride + " + " + slotExpr(end, j),
            end * stride + " + " + to + " = " + recomputed);

        find("[data-coordinates]").textContent = "A[" + i + ", " + j + "] → A[" + end + ", " + j + "]";
        find("[data-slots]").textContent = "Slot " + from + " → " + to;
        find("[data-offsets]").textContent = "Offset " + offset + " → " + advanced;
        const why = linear ? "k32B uses a linear layout, so column " + j + " always occupies slot " + j + "."
            : !mask ? "The key repeats every eight rows. Both rows use key " + key(i) + ", so the slot stays the same."
            : (mode === 128 ? "Advancing four rows flips the 4s bit" : "Advancing two row pairs flips the 2s bit") +
              " of the key (" + key(i) + " → " + key(end) + "). XOR with " + mask + " flips that same bit in the offset.";
        find("[data-note]").textContent = why + " The row base advances by " + step * stride + " chunks.";
    }
    fig.addEventListener("change", draw);
    draw();
    find(".ra-body").hidden = false;
})();
