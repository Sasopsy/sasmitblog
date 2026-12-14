(() => {
    const fig = document.getElementById("fig-shared-address");
    if (!fig) return;
    const choice = name => Number(fig.querySelector('input[name="sa-' + name + '"]:checked').value);
    const select = (name, n) => { fig.querySelector('input[name="sa-' + name + '"][value="' + n + '"]').checked = true; };
    const show = (field, text) => { fig.querySelector("[data-" + field + "]").textContent = text; };

    // All paths use the same 800-unit axis. Two source chunks, eight physical slots and four register pairs.
    function connect(path, from, to) {
        path.setAttribute("d", "M" + from + " 0 C" + from + " 32 " + to + " 32 " + to + " 64");
    }

    const routes = [...fig.querySelectorAll(".sa-swizzle path")];
    const pairs = fig.querySelectorAll(".sa-distribute path");

    const coordinate = (row, chunk) => "c[" + row + "," + chunk + "]";
    const laneInputs = fig.querySelectorAll(".sa-lanes input");
    const globalInputs = fig.querySelectorAll(".sa-global input");
    const slotInputs = fig.querySelectorAll(".sa-slots input");

    function draw(event) {
        const control = event?.target.name;
        const local = choice("lane") % 8;
        let tile = choice("tile");
        if (control === "sa-lane") {
            tile = Math.floor(choice("lane") / 8);
        } else if (control === "sa-global" || control === "sa-slot") {
            // Both selectors identify the logical chunk, even when XOR reverses their order.
            const chunk = control === "sa-slot" ? choice("slot") : choice("global");
            tile = tile % 2 + 2 * chunk;
        }
        const lane = 8 * tile + local;
        select("tile", tile);
        select("lane", lane);
        const i = 8 * (tile % 2) + local;
        const j = Math.floor(tile / 2);
        const slot = j ^ (i % 8);
        const offset = 8 * i + slot;
        const address = "&smem[" + i + "][" + slot + "]";
        const col = j * 8;
        const firstLane = 4 * local;

        for (const input of laneInputs) {
            const n = Number(input.value);
            const row = n % 16;
            const chunk = Math.floor(n / 16);
            input.nextElementSibling.textContent = coordinate(row, chunk);
            input.parentElement.classList.toggle("sa-same-row", row === i);
        }
        globalInputs.forEach((input, chunk) => {
            input.nextElementSibling.textContent = coordinate(i, chunk);
        });
        show("tile-row", "Tile row " + i + " · 16 FP16 values");
        show("slot", j + " ⊕ (" + i + " % 8) = " + slot);
        show("offset", i + " × 8 + " + slot + " = " + offset);
        show("source", "Row " + i + " · cols " + col + "–" + (col + 7));
        show("transfer", coordinate(i, j) + " → slot " + slot);
        show("row", "Row " + i + " · banks " + 4 * slot + "–" + (4 * slot + 3));
        show("reg", "FP16 pairs · R" + tile);
        show("write", address);
        show("read", address);

        select("global", j);
        select("slot", j);
        // Only two slots of the eight-slot shared stride belong to this tile row.
        routes.forEach((path, chunk) => {
            const physical = chunk ^ local;
            const input = slotInputs[chunk];
            input.parentElement.style.gridColumn = physical + 1;
            input.nextElementSibling.textContent = physical;
            connect(path, 400 * chunk + 200, 100 * physical + 50);
        });
        routes[j].parentNode.append(routes[j]);
        const x = 100 * slot + 50;
        fig.querySelectorAll(".sa-pairs div").forEach((pair, n) => {
            connect(pairs[n], x, 200 * n + 100);
            pair.querySelector("b").textContent = "Lane " + (firstLane + n);
            pair.querySelector("span").textContent = "Cols " + (col + 2 * n) + "–" + (col + 2 * n + 1);
        });
        show("note", "Lane " + lane + " copies " + coordinate(i, j) + " (columns " + col + "–" + (col + 7) + ")" +
            " to base + " + offset + " (banks " + 4 * slot + "–" + (4 * slot + 3) +
            "). It supplies that address to ldmatrix.x4. Lanes " + firstLane + "–" + (firstLane + 3) +
            " each receive one FP16 pair in R" + tile + ", in column order.");
    }
    fig.addEventListener("change", draw);
    draw();
    fig.querySelector(".sa-body").hidden = false;
})();
