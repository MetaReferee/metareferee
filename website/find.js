/* Draw a wanted curve, and find the cell of the data set whose crushing curve comes closest. */
(() => {
  const find = (id) => document.getElementById(id);
  const N = 96, KNOBS = [2, 4, 7, 10, 15, 20, 25, 30, 35, 40], SHOWN = 5;
  const graph = { left: 46, right: 548, low: 330, high: 16 };
  const WISHES = {
    "Level": [2, 4, 4, 4, 4, 4, 4, 4, 4, 4], "Rising": [1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9],
    "Falling": [5, 9, 10, 9.5, 8.5, 7.5, 6.5, 6, 5.5, 5], "Two steps": [2, 3, 3, 3, 3, 3.2, 6, 7, 7, 7],
  };
  let wish = [...WISHES.Level], top = 15, cells = null, best = [], chosen = 0;

  /* ---- a smooth line through the knobs, which never overshoots them ---- */
  function line(knobs) {
    const x = [0, ...KNOBS], y = [0, ...knobs], n = x.length;
    const rise = x.slice(1).map((v, k) => (y[k + 1] - y[k]) / (v - x[k]));
    const slope = y.map((_, k) => (k === 0 ? rise[0] : k === n - 1 ? rise[n - 2]
      : rise[k - 1] * rise[k] <= 0 ? 0 : (2 * rise[k - 1] * rise[k]) / (rise[k - 1] + rise[k])));
    return Array.from({ length: 40 }, (_, i) => {
      const at = i + 1, k = Math.min(x.findLastIndex((v) => v <= at), n - 2), h = x[k + 1] - x[k], t = (at - x[k]) / h;
      return (1 + 2 * t) * (1 - t) ** 2 * y[k] + t * (1 - t) ** 2 * h * slope[k] + t * t * (3 - 2 * t) * y[k + 1] + t * t * (t - 1) * h * slope[k + 1];
    });
  }

  /* ---- the search: the distance of all curves from the wish ---- */
  function search() {
    const wanted = line(wish), size = wanted.reduce((a, v) => a + v * v, 0), found = [];
    for (let c = 0; c < cells.count; c++) {
      let off = 0;
      for (let k = 0; k < 40; k++) off += (cells.stress[c * 40 + k] / 1000 - wanted[k]) ** 2;
      found.push([Math.sqrt(off / size), c]);
    }
    found.sort((a, b) => a[0] - b[0]);
    best = found.slice(0, SHOWN);
    chosen = 0;
    show();
  }

  /* ---- pictures of cells ---- */
  const dot = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const colour = (name) => {
    dot.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name);
    dot.fillRect(0, 0, 1, 1);
    return dot.getImageData(0, 0, 1, 1).data;
  };
  function paint(canvas, c, copies) {
    const solid = colour("--solid"), empty = colour("--sheet"), pen = canvas.getContext("2d");
    canvas.width = canvas.height = N * copies;
    const image = pen.createImageData(canvas.width, canvas.height);
    for (let row = 0; row < canvas.height; row++) for (let x = 0; x < canvas.width; x++) {
      const k = (row % N) * N + (x % N), full = (cells.bits[c * (N * N) / 8 + (k >> 3)] >> (7 - (k & 7))) & 1;
      image.data.set([...(full ? solid : empty).slice(0, 3), 255], 4 * (row * canvas.width + x));
    }
    pen.putImageData(image, 0, 0);
  }
  const address = (c) => {
    const bytes = cells.bits.subarray(c * (N * N) / 8, (c + 1) * (N * N) / 8);
    return `own.html#${btoa(String.fromCharCode(...bytes)).replaceAll("+", "-").replaceAll("/", "_")}`;
  };

  /* ---- the graph ---- */
  const px = (percent) => graph.left + (percent / 40) * (graph.right - graph.left);
  const py = (stress) => graph.low - (Math.min(Math.max(stress, 0), top * 1.03) / top) * (graph.low - graph.high);
  const points = (list) => [[0, 0], ...list.map((v, k) => [k + 1, v])].map(([e, s]) => `${px(e).toFixed(1)},${py(s).toFixed(1)}`).join(" ");
  const say = (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)} MPa`;
  const knobs = KNOBS.map((percent, k) => {
    const knob = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    const facts = { class: "knob", r: 8, cx: px(percent), tabindex: 0, role: "slider", "aria-label": `Wanted stress when ${percent}% of the height is gone`, "aria-valuemin": 0 };
    for (const [name, value] of Object.entries(facts)) knob.setAttribute(name, value);
    knob.addEventListener("keydown", (e) => {
      const step = { ArrowUp: 0.01, ArrowRight: 0.01, ArrowDown: -0.01, ArrowLeft: -0.01, PageUp: 0.1, PageDown: -0.1 }[e.key];
      if (!step) return;
      e.preventDefault();
      set(k, wish[k] + step * top);
      changed();
    });
    find("wish").append(knob);
    return knob;
  });
  const set = (k, value) => { wish[k] = Math.min(Math.max(value, 0.02 * top), top); };
  function changed() {
    find("wanted").setAttribute("points", points(line(wish)));
    knobs.forEach((knob, k) => {
      knob.setAttribute("cy", py(wish[k]));
      knob.setAttribute("aria-valuemax", top);
      knob.setAttribute("aria-valuenow", wish[k].toFixed(2));
      knob.setAttribute("aria-valuetext", say(wish[k]));
    });
    [1, 0.5, 0].forEach((share, k) => { find(`mark${k}`).textContent = +(share * top).toPrecision(3); });
    if (cells) search();
  }

  /* Draw over the graph, and the knobs follow. */
  const board = find("wish");
  let last = null;
  const place = (e) => {
    const box = board.getBoundingClientRect(), s = 560 / box.width;
    const percent = (((e.clientX - box.left) * s - graph.left) / (graph.right - graph.left)) * 40;
    return [Math.min(Math.max(percent, 0), 40), ((graph.low - (e.clientY - box.top) * s) / (graph.low - graph.high)) * top];
  };
  const near = (percent) => KNOBS.reduce((a, v, k) => (Math.abs(v - percent) < Math.abs(KNOBS[a] - percent) ? k : a), 0);
  board.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    e.preventDefault();
    board.setPointerCapture(e.pointerId);
    last = place(e);
    set(near(last[0]), last[1]);
    knobs[near(last[0])].focus({ preventScroll: true, focusVisible: false });
    changed();
  });
  board.addEventListener("pointermove", (e) => {
    if (!last) return;
    const now = place(e), [a, b] = [last[0], now[0]].sort((u, v) => u - v);
    KNOBS.forEach((v, k) => {
      if (v >= a && v <= b && b > a) set(k, last[1] + ((v - last[0]) / (now[0] - last[0])) * (now[1] - last[1]));
    });
    if (near(now[0]) === near(last[0])) set(near(now[0]), now[1]);
    last = now;
    changed();
  });
  for (const kind of ["pointerup", "pointercancel"]) board.addEventListener(kind, () => { last = null; });

  /* ---- buttons ---- */
  for (const [name, values] of Object.entries(WISHES)) {
    const button = Object.assign(document.createElement("button"), { type: "button", className: "quiet", textContent: name });
    button.addEventListener("click", () => { wish = values.map((v) => (v * top) / 15); changed(); });
    find("wishes").append(button);
  }
  const real = Object.assign(document.createElement("button"), { type: "button", className: "quiet", textContent: "Copy a random cell", disabled: true });
  real.addEventListener("click", () => {
    const c = Math.floor(Math.random() * cells.count), values = KNOBS.map((v) => cells.stress[c * 40 + v - 1] / 1000);
    top = [5, 15, 40].find((v) => Math.max(...values) <= v) ?? 40;
    document.querySelector(`input[name=top][value="${top}"]`).checked = true;
    values.forEach((v, k) => set(k, v));
    changed();
  });
  find("wishes").append(real);
  document.querySelectorAll("input[name=top]").forEach((b) => b.addEventListener("change", () => {
    const factor = +b.value / top;
    top = +b.value;
    wish = wish.map((v) => v * factor);
    changed();
  }));

  /* ---- the answer ---- */
  function show() {
    const [error, c] = best[chosen], percent = Math.round(100 * error);
    find("found").setAttribute("points", points(Array.from(cells.stress.subarray(c * 40, (c + 1) * 40), (v) => v / 1000)));
    paint(find("cell"), c, 2);
    find("answer").textContent = `${chosen ? `Number ${chosen + 1} of ${cells.count.toLocaleString("en")}` : `The closest of ${cells.count.toLocaleString("en")} cells`}. ` +
      `Its curve lies ${percent}% away from yours. ${percent > 25 ? "So no cell of the collection really behaves like this. Perhaps none can, or perhaps nobody has drawn it yet." : `${Math.round(100 * cells.solid[c])}% of the cell is solid.`}`;
    find("crush").href = address(c);
    find("name").textContent = `Cell ${cells.families[cells.family[c]]} ${cells.number[c]} of the data set MR-2D`;
    const row = find("others");
    if (row.children.length !== best.length) {
      row.replaceChildren(...best.map((_, k) => {
        const button = Object.assign(document.createElement("button"), { type: "button" });
        button.append(document.createElement("canvas"), document.createElement("span"));
        button.addEventListener("click", () => { chosen = k; show(); });
        return button;
      }));
    }
    best.forEach(([e, other], k) => {
      const button = row.children[k];
      paint(button.firstChild, other, 1);
      button.lastChild.textContent = `${Math.round(100 * e)}% away`;
      button.setAttribute("aria-pressed", k === chosen);
    });
  }

  async function load() {
    const answer = await fetch("cells.bin");
    if (!answer.ok) throw new Error("not found");
    const bytes = await new Response(answer.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    const size = new DataView(bytes).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, size)));
    const count = head.number.length, start = 4 + size, pictures = (count * N * N) / 8;
    cells = { ...head, count, bits: new Uint8Array(bytes, start, pictures), stress: new Uint16Array(bytes, start + pictures, count * 40) };
    real.disabled = false;
    find("result").hidden = false;
    changed();
  }
  find("draw").hidden = false;
  changed();
  load().catch(() => { find("answer").textContent = location.protocol === "file:" ? "This page only works on a website, not from a file on your computer." : "The collection of cells could not be loaded. An older browser may not be able to unpack it."; });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (cells) show(); });
})();
