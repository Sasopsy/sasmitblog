// Optional regeneration from the repository root with Node, Chrome and playwright-core.
// The rendered PNGs are Hugo page resources. A normal Hugo build needs no browser.
import { chromium } from "playwright-core";
import { readFileSync, readdirSync, writeFileSync, existsSync } from "node:fs";

const browser = await chromium.launch({channel: "chrome"});
try {
    const page = await browser.newPage();
    for (const [family, path] of [["DM Sans", "dm-sans"], ["JetBrains Mono", "jetbrains-mono"]]) {
        const data = readFileSync("static/fonts/" + path + "/normal.woff2").toString("base64");
        await page.evaluate(async ({family, data}) => {
            const face = new FontFace(family, "url(data:font/woff2;base64," + data + ")", {weight:"100 800"});
            document.fonts.add(await face.load());
        }, {family,data});
    }
    const save = (file, image) => writeFileSync(file, Buffer.from(image.split(",")[1], "base64"));
    for (const [size, file] of [[16,"favicon-16x16.png"], [32,"favicon-32x32.png"], [180,"apple-touch-icon.png"]]) {
        save("static/" + file, await page.evaluate(draw, {size}));
    }
    const icon = readFileSync("static/favicon-32x32.png");
    const header = Buffer.from("00000100010020200000010020000000000016000000", "hex");
    header.writeUInt32LE(icon.length, 14);
    writeFileSync("static/favicon.ico", Buffer.concat([header, icon]));

    for (const slug of readdirSync("content/posts")) {
        const folder = "content/posts/" + slug + "/";
        if (!existsSync(folder + "index.md")) continue;
        const source = readFileSync(folder + "index.md","utf8");
        const field = key => source.match(new RegExp("^" + key + "\\s*=\\s*['\"](.+)['\"]", "m"))?.[1];
        const title = field("title");
        const [series,chapter] = title.split(": ");
        save(folder + "featured.png", await page.evaluate(draw, {
            slug: slug.toLowerCase(), title: chapter || title, series: chapter ? series : "", topic: field("topic")
        }));
    }
} finally {
    await browser.close();
}

function draw({size, slug, title, series, topic}) {
    const canvas = document.createElement("canvas");
    canvas.width = size || 1200;
    canvas.height = size || 630;
    const c = canvas.getContext("2d");
    const ink = "#e6ebee", muted = "#a2afb4", mint = "#91dace", line = "#35444c";
    const accent = topic === "GPU programming" ? "#90cf25" : topic === "Deep Learning" ? "#ebb578" : "#bbacf7";
    function box(x,y,w,h,color) { c.fillStyle=color; c.fillRect(x,y,w,h); }
    function dot(x,y,r,color) { c.fillStyle=color; c.beginPath(); c.arc(x,y,r,0,2*Math.PI); c.fill(); }
    function stroke(x,y,u,v,color,w=2) {
        c.beginPath(); c.moveTo(x,y); c.lineTo(u,v); c.strokeStyle=color; c.lineWidth=w; c.stroke();
    }
    function text(str,x,y,font,color) { c.fillStyle=color; c.font=font; c.fillText(str,x,y); }
    box(0,0,canvas.width,canvas.height,"#14191e");
    const scale = size ? size/16 : 2.6;
    [9,5,8,12].forEach((h,i)=>box((size?0:60)+(2+i*3.5)*scale,(size?0:46)+(14-h)*scale,2*scale,h*scale,mint));
    if (size) return canvas.toDataURL();
    text("Sasmit Datta",120,80,"500 30px JetBrains Mono",ink);
    stroke(64,120,1136,120,line);
    text(topic,64,187,"500 26px JetBrains Mono",accent);
    if (series) text(series,64,270,"500 28px JetBrains Mono",muted);
    const font = "700 72px DM Sans";
    c.font=font;
    const lines = [""];
    for (const word of title.split(" ")) {
        const more = (lines.at(-1)+" "+word).trim();
        if (lines.at(-1) && c.measureText(more).width>656) lines.push(word);
        else lines[lines.length-1]=more;
    }
    const baseline = Math.min(series ? 365 : 344, 459 - (lines.length - 1) * 80);
    lines.forEach((s,i)=>text(s,60,baseline+i*80,font,ink));
    stroke(64,510,1136,510,line);
    for(let i=0;i<24;i++) box(64+i*45,552,38, i%4===0 ? 13:8, i<6 ? accent : line);
    c.translate(768,168);
    for(let i=0;i<=12;i++) {
        stroke(i*29,0,i*29,290,"#222c33",1);
        if(i<=10) stroke(0,i*29,348,i*29,"#222c33",1);
    }
    if (slug.startsWith("flash-attention")) {
        const part = Number(slug.slice(-1));
        for(let r=0;r<8;r++) for(let k=0;k<8;k++) {
            const active = part===1 ? r===2 || r===5 : part===2 ? (r===3 || r===7) && (k===2 || k===3) : k===(r^3);
            box(6+k*43,6+r*36,38,31,active ? accent : line);
        }
        if (part===1) for(let i=0;i<5;i++) box(6+i*43,6+36*6,38,31,"#5d8031");
        if (part===2) for(let k=0;k<8;k++) stroke(6+k*43,46,44+k*43,46,"#e3b187",4);
        text(["","cp.async","ldmatrix.x2","col ^ row"][part],6,330,"500 24px JetBrains Mono",accent);
    } else if(slug==="ddpm") {
        let seed=42;
        const random=()=> (seed=seed*16807%2147483647)/2147483647;
        for(let i=0;i<340;i++){
            const x=random()*344;
            const y=145+Math.sin(x/48)*58+(random()-.5)*(15+x*.55);
            dot(x,y,3+random()*2,random()>.25?accent:ink);
        }
        text("x₀   →   xₜ   →   xT",4,330,"500 23px JetBrains Mono",accent);
    } else if(slug==="word2vec") {
        for (const [x,y,w] of [[170,36,"cat"],[245,70,"dog"],[304,227,"king"],[228,195,"queen"]]) {
            stroke(18,274,x,y,accent,3); dot(x,y,6,ink);
            text(w,x-16,y-16,"500 20px JetBrains Mono",ink);
        }
        dot(18,274,7,accent);
    } else {
        const layers = slug==="vae"?[6,4,2,4,6]:[3,5,6,4,1];
        const nodes=layers.map((n,j)=>Array.from({length:n},(_,i)=>[14+j*80,145+(i-(n-1)/2)*50]));
        nodes.slice(1).forEach((layer,j)=>layer.forEach(([x,y])=>nodes[j].forEach(([u,v])=>stroke(x,y,u,v,line))));
        nodes.forEach((layer,j)=>layer.forEach(([x,y])=>dot(x,y,10,j===2?ink:accent)));
        text(slug==="vae"?"x    →   z   →   x′":"z   →   G   →   D",4,330,"500 25px JetBrains Mono",accent);
    }
    return canvas.toDataURL();
}
