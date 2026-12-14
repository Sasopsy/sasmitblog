(() => {
    const bits = n => n.toString(2).padStart(4, "0");

    const operand = (op, n) => op + " " + n + " (" + bits(n) + ")";

    function drawPath(fig, side, values, ops, formula, difference = 0) {
        const path = fig.querySelector('[data-side="' + side + '"]');
        if (formula) path.querySelector(".xor-side span").textContent = formula;
        path.querySelectorAll(".xor-arrow").forEach((el, i) => el.textContent = ops[i]);
        path.querySelectorAll(".xor-state").forEach((state, i) => {
            const value = values[i];
            const changed = i ? value ^ values[i - 1] : 0;
            state.querySelector("b").textContent = value;
            state.querySelectorAll("i").forEach((bit, b) => {
                const place = 8 >> b;
                bit.textContent = bits(value)[b];
                bit.classList.toggle("xor-changed", Boolean(changed & place));
                bit.classList.toggle("xor-diff", i === values.length - 1 && Boolean(difference & place));
            });
        });
    }

    function jump(fig, get, explain) {
        const j = get("col");
        const key = get("key");
        const end = (j + 8) ^ key;
        const add = operand("+", 8);
        const mask = operand("⊕", key);
        drawPath(fig, "LHS", [j, j + 8, end], [add, mask]);
        drawPath(fig, "RHS", [j, j ^ key, (j ^ key) + 8], [mask, add]);
        explain("Both paths reach column " + end,
            "(" + j + " + 8) ⊕ " + key + " = (" + j + " ⊕ " + key + ") + 8 = " + end,
            "Underlines mark the bits that changed. Adding 8 flips the block bit. " +
            (key ? "XOR with " + key + " moves position " + j + " to " + (j ^ key) + " within either block."
                 : "XOR with 0 leaves position " + j + " unchanged in both blocks."));
    }

    function flip(fig, get, explain) {
        const i = get("row");
        const step = get("step");
        const sum = i + step;
        const lhs = sum % 8;
        const rhs = (i % 8) ^ step;
        const match = lhs === rhs;
        const mod = operand("%", 8);
        drawPath(fig, "LHS", [i, sum, lhs], [operand("+", step), mod],
            "(i + " + step + ") % 8", lhs ^ rhs);
        drawPath(fig, "RHS", [i, i % 8, rhs], [mod, operand("⊕", step)],
            "(i % 8) ⊕ " + step, lhs ^ rhs);
        const rows = [...fig.querySelectorAll('input[name="xor-flip-row"]')];
        const matches = rows.filter(({value}) => (+value + step) % 8 === (+value ^ step));
        fig.querySelector(".xor-matches").textContent = matches.length + " of 8 rows match";
        fig.toggleAttribute("data-different", !match);
        let note;
        if (!match) {
            note = sum >= 8
                ? "The carry flips the 4s bit from 1 to 0 before reaching the 8s bit. Modulo 8 discards the 8s bit, but the change to the 4s bit remains."
                : "Adding 2 carries into the 4s bit. Modulo 8 keeps that bit, while XOR with 2 leaves it unchanged.";
        } else if (sum >= 8) {
            note = "The carry lands in the 8s bit. Modulo 8 drops it, leaving only the 4s bit flipped.";
        } else {
            note = "The " + step + "s bit starts at 0. Adding " + step + " sets it to 1 without a carry, just like XOR.";
        }
        note += step === 4 ? " Try +2 with row 2 to see a carry survive." :
            match ? " Try row 2 to see where the two results differ." : " Switch to +4 to see why the identity holds for every row.";
        explain(match ? "LHS = RHS = " + lhs : "LHS ≠ RHS · " + lhs + " ≠ " + rhs,
            "(" + i + " + " + step + ") % 8 " + (match ? "=" : "≠") + " (" + i + " % 8) ⊕ " + step, note);
    }

    function inverse(fig, get, explain) {
        const j = get("col");
        const key = get("key");
        const physical = j ^ key;
        const back = physical ^ key;
        const route = [j, physical, back];
        fig.querySelectorAll(".xor-level").forEach((row, index) => {
            row.querySelectorAll("button").forEach((cell, n) => {
                cell.classList.toggle("xor-selected", n === route[index]);
                // The logical-column radio group provides keyboard access to all paths.
                const source = index === 1 ? n ^ key : n;
                cell.onclick = () => fig.querySelector('input[name="xor-inverse-col"][value="' + source + '"]').click();
            });
        });
        fig.querySelectorAll(".xor-connector").forEach((bridge, index) => {
            bridge.querySelector("span").textContent = "⊕ " + key;
            // Put the active route last in SVG paint order so it stays visible at crossings.
            const sources = [0,1,2,3,4,5,6,7].filter(n => n !== route[index]);
            sources.push(route[index]);
            bridge.querySelectorAll("path").forEach((path, k) => {
                const x = sources[k] * 100 + 50;
                const y = (sources[k] ^ key) * 100 + 50;
                path.setAttribute("d", "M" + x + " 0 C" + x + " 30 " + y + " 30 " + y + " 60");
            });
        });
        explain(j + " → " + physical + " → " + back,
            j + " ⊕ " + key + " = " + physical + "   ·   " + physical + " ⊕ " + key + " = " + back,
            key ? "Key " + key + " (" + bits(key).slice(1) + " in binary) flips the same bits twice. Every column returns to its starting position."
                : "Key 0 flips no bits. All eight columns stay in place.");
    }

    for (const [kind, render] of Object.entries({jump, flip, inverse})) {
        const fig = document.getElementById("fig-xor-" + kind);
        if (!fig) continue;
        const get = field => Number(fig.querySelector('input[name="xor-' + kind + '-' + field + '"]:checked').value);
        function explain(title, equation, note) {
            fig.querySelector(".bf-result strong").textContent = title;
            fig.querySelector(".bf-result span").textContent = equation;
            fig.querySelector("[data-note]").textContent = note;
        }
        const update = () => render(fig, get, explain);
        fig.addEventListener("change", update);
        update();
        fig.querySelector(".xor-body").hidden = false;
    }
})();
