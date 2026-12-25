/* The lattice on the first page. All shapes and stresses come from one real calculation (film.json, already in the page). */
(() => {
  const film = JSON.parse(document.getElementById("film").textContent);
  const find = (id) => document.getElementById(id);
  const cell = find("cell"), slider = find("slider"), headline = find("headline");
  const { frames, curve, unit, view, graph } = film;
  const last = frames.length - 1, end = frames[last].strain;

  const between = (a, b, t) => a.map((v, k) => v + (b[k] - v) * t);
  const path = (p, s) => "M" + p.reduce((out, v, k) => out + (k % 2 ? "," : k ? "L" : "") + (v * s).toFixed(1), "") + "Z";

  function at(strain) {
    const place = Math.min(Math.max(strain / end, 0), 1) * last;
    const k = Math.min(Math.floor(place), last - 1), t = place - k, a = frames[k], b = frames[k + 1];
    return { size: between(a.size, b.size, t), holes: a.holes.map((h, i) => between(h, b.holes[i], t)),
             bent: (t < 0.5 ? a : b).bent };
  }

  function stress(strain) {
    const x = (strain / curve.strain) * (curve.stress.length - 1), k = Math.min(Math.floor(x), curve.stress.length - 2);
    return curve.stress[k] + (curve.stress[k + 1] - curve.stress[k]) * (x - k);
  }

  function energy(strain) {
    const step = curve.strain / (curve.stress.length - 1), whole = Math.floor(strain / step);
    let sum = 0;
    for (let k = 0; k < whole; k++) sum += 0.5 * (curve.stress[k] + curve.stress[k + 1]) * step;
    return sum + 0.5 * (stress(whole * step) + stress(strain)) * (strain - whole * step);
  }

  function show(strain) {
    const { size, holes, bent } = at(strain), s = view.scale / unit, high = size[1] * s, wide = size[0] * s;
    find("solid").setAttribute("y", view.high - high * view.rows);
    find("solid").setAttribute("height", high * view.rows);
    find("holes").setAttribute("d", holes.map((h) => path(h, s)).join(""));
    let lines = "";
    holes.forEach((h, i) => {
      for (let k = 0; k < h.length / 2; k++) if (bent[i][k] === "1") {
        const j = ((k + 1) % (h.length / 2)) * 2;
        lines += `M${(h[2 * k] * s).toFixed(1)},${(h[2 * k + 1] * s).toFixed(1)}L${(h[j] * s).toFixed(1)},${(h[j + 1] * s).toFixed(1)}`;
      }
    });
    find("bent").setAttribute("d", lines);
    cell.querySelectorAll("use").forEach((u) => {
      const [i, j] = u.dataset.copy.split(" ").map(Number);
      u.setAttribute("transform", `translate(${view.left + i * wide - 0.5 * (wide - view.first)} ${view.high - (j + 1) * high})`);
    });
    find("clip").setAttribute("y", view.high - high * view.rows);
    find("clip").setAttribute("height", high * view.rows);
    find("plate").setAttribute("transform", `translate(0 ${view.high - high * view.rows - view.plate})`);

    const now = stress(strain), x = graph.x0 + strain * graph.sx, count = Math.round((strain / curve.strain) * (curve.stress.length - 1));
    const line = curve.stress.slice(0, count).map((v, k) =>
      `${(graph.x0 + (k * curve.strain * graph.sx) / (curve.stress.length - 1)).toFixed(1)},${(graph.y0 - v * graph.sy).toFixed(1)}`);
    line.push(`${x.toFixed(1)},${(graph.y0 - now * graph.sy).toFixed(1)}`);
    find("now").setAttribute("points", line.join(" "));
    find("area").setAttribute("points", `${graph.x0},${graph.y0} ${line.join(" ")} ${x.toFixed(1)},${graph.y0}`);
    find("dot").setAttribute("cx", x);
    find("dot").setAttribute("cy", graph.y0 - now * graph.sy);
    find("squeezed").textContent = `${Math.round(100 * strain)}%`;
    find("stress").textContent = `${now.toFixed(2)} MPa`;
    find("energy").textContent = `${energy(strain).toFixed(2)} MJ/m³`;
    slider.value = Math.round(1000 * strain);
    slider.setAttribute("aria-valuetext", `${Math.round(100 * strain)} percent, stress ${now.toFixed(2)} megapascal`);
    headline.style.fontStretch = `${125 - (63 * strain) / end}%`;
  }

  let held = false;
  const pulled = (event) => {
    const box = cell.getBoundingClientRect(), y = ((event.clientY - box.top) / box.height) * (view.high + view.above);
    show(Math.min(Math.max((y - view.above) / view.high, 0), end));
  };
  cell.addEventListener("pointerdown", (e) => { held = true; cell.setPointerCapture(e.pointerId); pulled(e); });
  cell.addEventListener("pointermove", (e) => { if (held) pulled(e); });
  for (const name of ["pointerup", "pointercancel"]) cell.addEventListener(name, () => { held = false; });
  slider.addEventListener("input", () => show(slider.value / 1000));
  slider.max = Math.round(1000 * end);
  find("pull").hidden = false;
  show(film.start);
})();
