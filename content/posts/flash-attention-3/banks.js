(() => {
    const choice = (fig, name) => fig.querySelector('input[name="' + name + '"]:checked').value;
    const show = (fig, key, text) => { fig.querySelector("[data-" + key + "]").textContent = text; };
    const span = (start, count) => count === 1 ? String(start) : start + "–" + (start + count - 1);

    function bankMap(fig) {
        const strip = fig.querySelector(".bf-bank-map");
        const cells = [...strip.querySelectorAll("[data-bank]")];
        let selected = 0;
        function revealSelection() {
            if (!strip.clientWidth || strip.scrollWidth <= strip.clientWidth) return;
            const active = strip.querySelectorAll('[aria-pressed="true"]');
            if (!active.length) return;
            // Include the grid gap beside the pinned labels, even for the first bank.
            const left = strip.firstElementChild.getBoundingClientRect().right
                + parseFloat(getComputedStyle(strip).columnGap);
            const right = strip.getBoundingClientRect().right;
            const first = active[0].getBoundingClientRect().left;
            const last = active[active.length - 1].getBoundingClientRect().right;
            if (first < left) strip.scrollLeft -= Math.ceil(left - first);
            else if (last > right) strip.scrollLeft += Math.ceil(last - right);
        }
        function draw() {
            const words = Number(choice(fig, "bank-width"));
            const start = selected - selected % words;
            cells.forEach((cell, i) => {
                cell.setAttribute("aria-pressed", i >= start && i < start + words);
            });
            revealSelection();
            show(fig, "destination", (words === 1 ? "Bank " : "Banks ") + span(start, words));
            show(fig, "offsets", "Bytes " + span(start * 4, words * 4) + " and " + span(128 + start * 4, words * 4));
            show(fig, "note", words === 1
                ? "Both words use bank " + start + ". Their addresses differ by 32 words, exactly one trip through the banks."
                : "Each highlighted row is one aligned uint4. Its four words occupy consecutive banks. The next 128-byte region repeats that pattern.");
        }
        cells.forEach((cell, i) => cell.onclick = () => { selected = i; draw(); });
        fig.addEventListener("change", draw);
        fig.addEventListener("figure-reset", () => {
            selected = 0;
            strip.scrollLeft = 0;
            draw();
        });
        // Moving the figure into a dialog can reset scroll even at the same width.
        fig.addEventListener("figure-moved", revealSelection);
        new ResizeObserver(revealSelection).observe(strip);
        draw();
    }

    function warpStride(fig) {
        const slider = fig.querySelector('input[type="range"]');
        const columns = [...fig.querySelectorAll("[data-bank]")];
        const lanes = Array.from({length: 32}, (_, i) => {
            const tag = document.createElement("button");
            tag.type = "button";
            tag.tabIndex = -1; // The slider provides keyboard access to every lane.
            tag.setAttribute("aria-label", "Select lane " + i);
            tag.onclick = () => {
                slider.value = i;
                slider.dispatchEvent(new Event("input", {bubbles: true}));
            };
            tag.textContent = i;
            return tag;
        });
        function draw() {
            const stride = Number(choice(fig, "bank-stride"));
            const lane = Number(slider.value);
            const word = lane * stride;
            const bank = word % 32;
            const group = [];
            for (const [i, column] of columns.entries()) {
                column.classList.toggle("bf-picked", i === bank);
                column.lastElementChild.replaceChildren();
            }
            for (const [i, tag] of lanes.entries()) {
                const target = (i * stride) % 32;
                if (target === bank) group.push(i);
                tag.classList.toggle("bf-active", i === lane);
                if (stride) columns[target].lastElementChild.append(tag);
            }
            // All lanes share one word in the broadcast case.
            if (!stride) columns[0].lastElementChild.textContent = "All";
            show(fig, "hint", stride ? "Bank IDs on top · select a lane below" : "Bank 0 supplies every lane");
            fig.dataset.stride = stride;
            show(fig, "expression", !stride ? "smem[0]" : stride === 1 ? "smem[tid]" : "smem[tid * " + stride + "]");
            show(fig, "degree", !stride ? "Broadcast" : stride === 1 ? "Conflict-free" : stride + "-way conflict");
            show(fig, "route", "Lane " + lane + " → word " + word + " → bank " + bank);
            show(fig, "others", !stride ? "All 32 lanes read word 0." : stride === 1
                ? "Only lane " + lane + " uses this bank."
                : "Lanes " + group.join(", ") + " read words " + group.map(i => i * stride).join(", ") + ".");
            show(fig, "note", !stride ? "One word is read once and broadcast to all 32 lanes. Sharing the same word causes no conflict."
                : stride === 1 ? "Each bank serves one word. Try stride 2 and watch lanes 0 and 16 meet at bank 0."
                : (32 / stride) + " banks are busy. Each stack holds " + stride + " lanes asking for different words, so each busy bank serves " + stride + " separate reads.");
        }
        fig.addEventListener("input", draw);
        draw();
    }

    function tileBanks(fig) {
        const tiles = [...fig.querySelectorAll('input[name="bank-group"]')];
        const rows = [...fig.querySelectorAll(".bf-row")];
        let selected = 0;
        function draw() {
            const count = Number(choice(fig, "bank-load"));
            const spread = choice(fig, "bank-layout") === "spread";
            if (count === 2 && (tiles[2].checked || tiles[3].checked)) {
                tiles[tiles[2].checked ? 0 : 1].checked = true;
            }
            tiles.forEach((tile, i) => {
                tile.disabled = i >= count;
                tile.parentElement.hidden = tile.disabled;
            });
            const group = Number(choice(fig, "bank-group"));
            const firstRow = (group % 2) * 8;
            const chunk = Math.floor(group / 2);
            fig.dataset.load = count;
            fig.dataset.layout = spread ? "spread" : "linear";
            show(fig, "patch", "16 × " + (count * 4) + " patch · " + count * 128 + " B");
            show(fig, "region", "G" + group + " · rows " + span(firstRow, 8) + " · cols " + span(chunk * 8, 8));
            show(fig, "degree", spread ? "32 banks · conflict-free" : "4 banks · 8-way conflict");
            rows.forEach((button, i) => {
                const lane = group * 8 + i;
                const row = firstRow + i;
                const physical = spread ? (chunk ^ (row % 8)) : chunk;
                const bytes = row * 256 + physical * 16;
                const bank = (bytes / 4) % 32;
                button.children[0].textContent = lane;
                button.children[1].textContent = row;
                button.setAttribute("aria-pressed", i === selected);
                button.setAttribute("aria-label", "Lane " + lane + ", row " + row + ", banks " + span(bank, 4));
                button.querySelectorAll("i").forEach((block, j) => {
                    block.classList.toggle("bf-hit", j === bank / 4);
                });
                if (i === selected) {
                    show(fig, "route", "Lane " + lane + " → &hugeTile[" + row + "][" + physical + "] → banks " + span(bank, 4));
                    show(fig, "offset", "Offset = " + row + " × 256 + " + physical + " × 16 = " + bytes + " B");
                    show(fig, "math", "First bank = (" + bytes + " / 4) % 32 = " + bank);
                }
            });
            show(fig, "note", spread
                ? "The logical tile stays the same. Each row now uses a different set of four banks, so all eight rows fit in one conflict-free request."
                : "Moving down one row adds 256 bytes. After two full trips through the banks, we’re back at banks " + span(chunk * 4, 4) + ".");
        }
        rows.forEach((row, i) => row.onclick = () => { selected = i; draw(); });
        fig.addEventListener("change", draw);
        fig.addEventListener("figure-reset", () => { selected = 0; draw(); });
        draw();
    }

    function bankSwizzle(fig) {
        const columns = fig.querySelectorAll('input[name="swizzle-column"]');
        const layouts = fig.querySelectorAll(".bf-layout");
        let row = 2;
        function draw() {
            const j = Number(choice(fig, "swizzle-column"));
            layouts.forEach(layout => {
                const counts = Array(columns.length).fill(0);
                for (const cell of layout.querySelectorAll("button")) {
                    const read = Number(cell.dataset.j) === j;
                    if (read) counts[cell.dataset.bank]++;
                    cell.classList.toggle("bf-read", read);
                    cell.setAttribute("aria-pressed", read && Number(cell.dataset.i) === row);
                    // The column picker and the highlighted cells reach every word by keyboard.
                    cell.tabIndex = read ? 0 : -1;
                }
                layout.querySelectorAll(".bf-slots b").forEach((count, bank) => {
                    count.textContent = counts[bank];
                    count.classList.toggle("bf-read", counts[bank] > 0);
                });
            });
            show(fig, "cell", "A[" + row + ", " + j + "]");
            show(fig, "linear", "Row-major → bank " + j);
            show(fig, "swizzled", "XOR · j ⊕ i = " + j + " ⊕ " + row + " → bank " + (j ^ row));
            show(fig, "note", "Follow C" + j + " down the rows. All eight reads hit bank " + j +
                " in row-major order. With XOR, the reads go to banks " + Array.from(columns, (_, i) => j ^ i).join(", ") +
                " in that order, one word per bank.");
        }
        layouts.forEach((layout, swizzled) => {
            for (const cell of layout.querySelectorAll("button")) {
                const i = Number(cell.dataset.i);
                const bank = Number(cell.dataset.bank);
                // Invert the permutation to label each physical slot with its logical column.
                const j = swizzled ? bank ^ i : bank;
                cell.dataset.j = j;
                cell.textContent = "C" + j;
                cell.setAttribute("aria-label", "Row " + i + ", logical column " + j + ", bank " + bank);
                cell.onclick = () => {
                    row = i;
                    columns[j].checked = true;
                    draw();
                };
            }
        });
        fig.addEventListener("change", draw);
        fig.addEventListener("figure-reset", () => { row = 2; draw(); });
        draw();
        fig.querySelector(".bf-swizzle").hidden = false;
    }

    for (const [id, setup] of [["bank-map", bankMap], ["bank-stride", warpStride], ["tile-banks", tileBanks], ["bank-swizzle", bankSwizzle]]) {
        const fig = document.getElementById("fig-" + id);
        if (fig) setup(fig);
    }
})();
