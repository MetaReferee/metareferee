/* Draw one cell, and crush it with the program of the referee. Everything happens inside the browser. */
(() => {
  const find = (id) => document.getElementById(id);
  const data = JSON.parse(find("collection").textContent), patterns = JSON.parse(find("patterns").textContent);
  const N = 96, EDGE = 24, VIEW = N + 2 * EDGE, STRAIN = 0.4;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const board = find("board"), brush = board.getContext("2d", { willReadFrequently: true });
  const image = brush.createImageData(VIEW, VIEW);
  const wrap = (v) => ((v % N) + N) % N;
  let cell = new Uint8Array(N * N), before = [], tool = "strut";

  /* ---- pictures as text ---- */
  const unpack = (text) => {
    const bytes = Uint8Array.from(atob(text.replaceAll("-", "+").replaceAll("_", "/")), (c) => c.charCodeAt(0));
    return Uint8Array.from({ length: N * N }, (_, k) => (bytes[k >> 3] >> (7 - (k & 7))) & 1);
  };
  const pack = (cells) => {
    const bytes = new Uint8Array((N * N) / 8);
    cells.forEach((v, k) => { if (v) bytes[k >> 3] |= 128 >> (k & 7); });
    return btoa(String.fromCharCode(...bytes)).replaceAll("+", "-").replaceAll("/", "_");
  };

  /* ---- drawing ---- */
  const dot = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const colour = (name) => {
    dot.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name);
    dot.fillRect(0, 0, 1, 1);
    return dot.getImageData(0, 0, 1, 1).data;
  };
  function paint(cells = cell) {
    const solid = colour("--solid"), empty = colour("--sheet"), around = colour("--enamel");
    for (let row = 0; row < VIEW; row++) for (let x = 0; x < VIEW; x++) {
      const inside = row >= EDGE && row < EDGE + N && x >= EDGE && x < EDGE + N;
      const full = cells[wrap(row - EDGE) * N + wrap(x - EDGE)], at = 4 * (row * VIEW + x);
      for (let c = 0; c < 3; c++) {
        image.data[at + c] = inside ? (full ? solid[c] : empty[c]) : full ? 0.45 * solid[c] + 0.55 * around[c] : around[c];
      }
      image.data[at + 3] = 255;
    }
    brush.putImageData(image, 0, 0);
    find("share").textContent = `${Math.round((100 * cells.reduce((a, b) => a + b, 0)) / (N * N))}% solid`;
  }
  const twins = (a, b) => (find("mirror").checked
    ? [[1, 1], [-1, 1], [1, -1], [-1, -1]].map(([i, j]) => [a, b].map(([x, y]) => [i > 0 ? x : N - x, j > 0 ? y : N - y]))
    : [[a, b]]);
  function line(cells, from, to, value) {
    const half = find("thick").valueAsNumber / 2;
    for (const [a, b] of twins(from, to)) {
      const [dx, dy] = [b[0] - a[0], b[1] - a[1]], long = dx * dx + dy * dy;
      for (let y = Math.floor(Math.min(a[1], b[1]) - half); y <= Math.max(a[1], b[1]) + half; y++) {
        for (let x = Math.floor(Math.min(a[0], b[0]) - half); x <= Math.max(a[0], b[0]) + half; x++) {
          const t = long ? Math.max(0, Math.min(1, ((x + 0.5 - a[0]) * dx + (y + 0.5 - a[1]) * dy) / long)) : 0;
          if (Math.hypot(x + 0.5 - a[0] - t * dx, y + 0.5 - a[1] - t * dy) <= half) cells[wrap(y) * N + wrap(x)] = value;
        }
      }
    }
  }
  const place = (e) => {
    const box = board.getBoundingClientRect();
    return [((e.clientX - box.left) / box.width) * VIEW - EDGE, ((e.clientY - box.top) / box.height) * VIEW - EDGE];
  };
  const remember = () => {
    before = [...before.slice(-19), cell.slice()];
    find("undo").disabled = false;
  };
  let from = null, last = null;
  board.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    e.preventDefault();
    board.setPointerCapture(e.pointerId);
    remember();
    from = last = place(e);
    if (tool !== "strut") line(cell, from, from, tool === "pen" ? 1 : 0);
    paint();
  });
  board.addEventListener("pointermove", (e) => {
    if (!from) return;
    const now = place(e);
    if (tool === "strut") {
      const trial = cell.slice();
      line(trial, from, now, 1);
      paint(trial);
    } else {
      line(cell, last, now, tool === "pen" ? 1 : 0);
      paint();
    }
    last = now;
  });
  const lift = (e) => {
    if (!from) return;
    if (tool === "strut" && e.type === "pointerup") line(cell, from, place(e), 1);
    from = null;
    paint();
    changed();
  };
  board.addEventListener("pointerup", lift);
  board.addEventListener("pointercancel", lift);
  document.querySelectorAll("input[name=tool]").forEach((b) => b.addEventListener("change", () => { tool = b.value; }));
  find("undo").addEventListener("click", () => {
    cell = before.pop() || cell;
    find("undo").disabled = !before.length;
    paint();
    changed();
  });
  const use = (cells) => { remember(); cell = cells; paint(); changed(); };
  find("clear").addEventListener("click", () => use(new Uint8Array(N * N)));
  find("surprise").addEventListener("click", () => use(unpack(data.surprises[Math.floor(Math.random() * data.surprises.length)])));
  for (const [name, text] of Object.entries(patterns)) {
    const button = document.createElement("button"), small = button.appendChild(document.createElement("canvas"));
    const cells = unpack(text), solid = colour("--solid"), empty = colour("--sheet");
    small.width = small.height = N;
    const picture = small.getContext("2d").createImageData(N, N);
    cells.forEach((v, k) => picture.data.set([...(v ? solid : empty).slice(0, 3), 255], 4 * k));
    small.getContext("2d").putImageData(picture, 0, 0);
    button.type = "button";
    button.append(name);
    button.addEventListener("click", () => use(cells.slice()));
    find("starts").append(button);
  }

  /* ---- the test ---- */
  const go = find("go"), stage = find("stage"), answer = find("answer"), after = find("after"), slider = find("strain");
  let worker = null, film = null, press = null, clock = 0, best = 0, tested = "", busy = false;
  const say = (text) => { stage.textContent = text; };
  const word = () => Array.from(cell).join("");

  /* Before a test, the plates hold the lattice as it was drawn: a block of 2 x 2 cells, like in the test itself. */
  function rest() {
    const small = document.createElement("canvas"), pen = small.getContext("2d");
    const solid = colour("--solid"), empty = colour("--sheet"), picture = pen.createImageData(N, N);
    small.width = small.height = N;
    cell.forEach((v, k) => picture.data.set([...(v ? solid : empty).slice(0, 3), 255], 4 * k));
    pen.putImageData(picture, 0, 0);
    const copies = [0, 220].flatMap((x) => [0, 220].map((y) => `<use href="#drawn" x="${x}" y="${y}"/>`)).join("");
    find("press").innerHTML = `<defs><image id="drawn" width="220.5" height="220.5" href="${small.toDataURL()}"/></defs>` +
      `${copies}<rect class="plate" x="0" y="-16" width="440" height="16"/>`;
  }

  function changed() {
    if (busy) return;
    forget();
    later();
    if (film) {
      old = { list: points, top: Math.max(...points.map((p) => p[1])) };
      grey();
      film = null;
      answer.textContent = "";
      after.hidden = true;
      points = [[0, 0]];
      for (const id of ["line", "area"]) find(id).setAttribute("points", "");
      find("dot").setAttribute("visibility", "hidden");
      say("The grey line shows your last test.");
    }
    rest();
  }

  go.addEventListener("click", () => {
    if (busy) {
      worker.terminate();
      worker = null;
      stop("The test was stopped.");
      return;
    }
    if (!open()) return;
    if (film && word() === tested) return play(film.curve.strain);
    const seen = guess;
    changed();
    clearTimeout(pause);
    if (seen) expected(seen);
    busy = true;
    tested = word();
    go.textContent = "Stop";
    worker.postMessage({ job: "crush", cell: tested });
  });

  function open() {
    if (worker) return true;
    try { worker = new Worker("own-worker.js", { type: "module" }); }
    catch { stop("This page only works on a website, not from a file on your computer."); return false; }
    worker.onmessage = hear;
    worker.onerror = () => { worker = null; stop("The program could not be loaded. This copy of the website may not contain it."); };
    return true;
  }

  /* ---- the quick guess, which needs no test ---- */
  const wish = find("foresee"), guessed = find("guessed");
  let guess = null, asked = "", pause = 0;
  const later = () => { clearTimeout(pause); pause = setTimeout(ask, 250); };
  function ask() {
    if (!wish.checked || busy || asked || !open()) return;  // the answer to an earlier question comes first
    asked = word();
    if (!guessed.textContent) guessed.textContent = "The guess is on its way.";
    worker.postMessage({ job: "guess", cell: asked });
  }
  function forget() {
    guess = null;
    for (const id of ["band", "guess"]) find(id).setAttribute("points", "");
  }
  function expected(g) {
    guess = g;
    const step = g.strain / (g.stress.length - 1), line = (y) => y.map((s, k) => [k * step, s]);
    draw(points, points[points.length - 1][0]);
    const text = (list) => list.map(([e, s]) => `${px(e).toFixed(1)},${py(s).toFixed(1)}`).join(" ");
    find("band").setAttribute("points", `${text(line(g.high))} ${text(line(g.low).reverse())}`);
    find("guess").setAttribute("points", text(line(g.stress)));
  }
  function hearGuess(what) {
    const about = asked;
    asked = "";
    if (about !== word()) return later();  // the visitor went on drawing
    if (what.refused) { guessed.textContent = what.refused; return; }
    const [low, middle, high] = what.guess.energy.map((v) => v.toPrecision(2));
    guessed.textContent = [`Quick guess: it will take in about ${middle} joules per cubic centimetre (${low} to ${high}).`, ...what.guess.notes].join(" ");
    if (!film) expected(what.guess);
  }
  wish.addEventListener("change", () => {
    guessed.textContent = "";
    if (wish.checked) ask();
    else forget();
  });

  function stop(text) {
    busy = false;
    asked = "";
    go.textContent = "Crush it";
    say(text);
  }

  function hear({ data: { kind, what } }) {
    if (kind === "stage") say(`${what} …`);
    if (kind === "started") clock = performance.now();
    if (kind === "frame") {
      if (!film) {
        film = { frames: [], curve: { strain: STRAIN, stress: [0] } };
        film.frames.push(what);
        press = new Press(find("press"), film, "drawn");
      } else {
        film.frames.push(what);
        press.show(what.strain);
      }
      draw(film.frames.map((f) => [f.strain, f.stress]), what.strain);
      say(`Crushing: ${Math.round(100 * what.strain)}% of the height is gone.`);
    }
    if (kind === "broken") { worker.terminate(); worker = null; stop(`The program stopped with an error: ${what}`); }
    if (kind === "end") what.refused ? stop(what.refused) : finish(what.result);
    if (kind === "guess") hearGuess(what);
  }

  function finish(result) {
    const step = result.strain / (result.stress.length - 1);
    film.curve = { strain: result.strain, stress: result.stress };
    draw(result.stress.map((s, k) => [k * step, s]), result.strain);
    stop(`The calculation took ${Math.max((performance.now() - clock) / 1000, 1.1).toFixed(1)} seconds.`);
    slider.max = result.strain;
    slider.value = result.strain;
    after.hidden = false;
    const near = data.density.map((d, k) => [Math.abs(d / result.density - 1), data.energy[k]]).filter(([d]) => d < 0.1);
    const text = [];
    if (result.strain < STRAIN - 0.005) {
      text.push(`The test ended early, at ${Math.round(100 * result.strain)}% of the height, so this cell gets no place in the comparison. ${result.reason}`);
    } else {
      text.push(`Your cell takes in ${result.energy.toPrecision(3)} joules per cubic centimetre.`);
      if (near.length >= 20) {
        const beaten = near.filter(([, e]) => e < result.energy).length, share = Math.round((100 * beaten) / near.length);
        text.push(beaten === near.length ? `That is more than all ${near.length} cells of our collection with about the same weight.`
          : `That is more than ${share}% of the ${near.length} cells of our collection with about the same weight.`);
        if (best && share > best) text.push("This is your best place so far.");
        best = Math.max(best, share);
      } else text.push("Our collection has too few cells of this weight for a comparison.");
    }
    if (result.loose) text.push("Loose pieces of your drawing were left out, because nothing holds them.");
    if (guess && result.strain > STRAIN - 0.005) {
      const at = guess.stress.map((_, k) => result.stress[Math.round((k * (result.stress.length - 1)) / (guess.stress.length - 1))]);
      const off = Math.sqrt(at.reduce((a, s, k) => a + (s - guess.stress[k]) ** 2, 0) / at.reduce((a, s) => a + s * s, 0));
      text.push(`The quick guess lies ${Math.round(100 * off)}% away from this curve.`);
    }
    answer.textContent = text.join(" ");
    find("facts").replaceChildren(...[
      ["Solid", `${(100 * result.density).toFixed(1)}%`],
      ["Highest stress", `${result.highest.toPrecision(3)} MPa`],
      ["Walls could fold from", result.folds === null || result.folds > STRAIN ? "no folding expected" : `${(100 * result.folds).toFixed(1)}% of the height`],
    ].flatMap(([a, b]) => [["dt", a], ["dd", b]].map(([tag, t]) => Object.assign(document.createElement(tag), { textContent: t }))));
    const file = new Blob([result.design], { type: "application/json" });
    URL.revokeObjectURL(find("save").href);
    find("save").href = URL.createObjectURL(file);
    if (!calm.matches) play(result.strain);
  }

  function play(end) {
    const start = performance.now(), mine = film;
    const step = (time) => {
      const share = Math.min(Math.max((time - start) / 3500, 0), 1);
      if (film !== mine) return;
      slider.value = share * end;
      press.show(share * end);
      mark(share * end);
      if (share < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  slider.addEventListener("input", () => { film = { ...film }; press.film = film; press.show(+slider.value); mark(+slider.value); });

  /* ---- the curve ---- */
  const graph = { wide: 440, high: 190, left: 44, low: 158, top: 14 };
  let points = [[0, 0]], most = 1, old = { list: [], top: 0 };
  const px = (strain) => graph.left + (strain / STRAIN) * (graph.wide - graph.left - 10);
  const py = (stress) => graph.low - (Math.max(stress, 0) / most) * (graph.low - graph.top);
  function draw(list, now) {
    points = list;
    const before = most, highest = Math.max(...list.map((p) => p[1]), old.top, ...(guess ? guess.high : []), 1e-6), power = 10 ** Math.floor(Math.log10(highest));
    most = [1, 2, 5, 10].map((v) => v * power).find((v) => v >= highest);
    if (before !== most) {
      grey();
      if (guess) setTimeout(() => guess && expected(guess));  // the axis has changed, so draw it again
    }
    find("top").textContent = most >= 1 ? most : most.toPrecision(1);
    find("line").setAttribute("points", list.map(([e, s]) => `${px(e).toFixed(1)},${py(s).toFixed(1)}`).join(" "));
    mark(now);
  }
  const grey = () => find("old").setAttribute("points", old.list.map(([e, s]) => `${px(e).toFixed(1)},${py(s).toFixed(1)}`).join(" "));
  function mark(now) {
    const part = points.filter(([e]) => e <= now + 1e-9);
    if (!part.length) return;
    const flat = part.map(([e, s]) => `${px(e).toFixed(1)},${py(s).toFixed(1)}`), end = part[part.length - 1];
    find("area").setAttribute("points", `${px(0)},${graph.low} ${flat.join(" ")} ${px(end[0]).toFixed(1)},${graph.low}`);
    find("dot").setAttribute("visibility", "visible");
    find("dot").setAttribute("cx", px(end[0]));
    find("dot").setAttribute("cy", py(end[1]));
  }

  /* ---- links ---- */
  find("link").addEventListener("click", async () => {
    const address = `${location.origin}${location.pathname}#${pack(cell)}`;
    history.replaceState(null, "", address);
    try { await navigator.clipboard.writeText(address); find("link").textContent = "The link is copied"; }
    catch { find("link").textContent = "The link is in the address bar"; }
    setTimeout(() => { find("link").textContent = "Copy a link to this cell"; }, 4000);
  });
  const sent = location.hash.slice(1);
  let first = Object.values(patterns)[0];
  if (/^[\w-]{1536}$/.test(sent)) first = sent;
  cell = unpack(first);
  paint();
  rest();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { paint(); if (!film) rest(); });
  find("own").hidden = false;
})();
