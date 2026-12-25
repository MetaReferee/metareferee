/* A cell between two plates, drawn from the shapes of a calculated crushing test. Two pages use it. */
window.Press = (() => {
  const SVG = "http://www.w3.org/2000/svg", SIZE = 440, ABOVE = 30, PLATE = 16;
  const make = (parent, name, attributes) => {
    const e = parent.appendChild(document.createElementNS(SVG, name));
    for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
    return e;
  };
  const between = (a, b, t) => a.map((v, k) => v + (b[k] - v) * t);
  /* A closed and smooth line: it touches the middle of every side and is pulled towards every point. */
  const outline = (p, s) => {
    const n = p.length, half = (a, b) => (((a + b) / 2) * s).toFixed(1);
    let out = `M${half(p[n - 2], p[0])},${half(p[n - 1], p[1])}`;
    for (let k = 0; k < n; k += 2) {
      out += `Q${(p[k] * s).toFixed(1)},${(p[k + 1] * s).toFixed(1)} ${half(p[k], p[(k + 2) % n])},${half(p[k + 1], p[(k + 3) % n])}`;
    }
    return out + "Z";
  };

  /* One cell between its plates. The pattern goes on to the left and to the right. */
  class Press {
    constructor(svg, film, id) {
      Object.assign(this, { svg, film });
      svg.replaceChildren();
      svg.setAttribute("viewBox", `0 ${-ABOVE} ${SIZE} ${SIZE + ABOVE}`);
      const defs = make(svg, "defs", {}), block = make(defs, "g", { id });
      this.clip = make(make(defs, "clipPath", { id: id + "-window" }), "rect", { x: 0, width: SIZE });
      this.holes = make(block, "path", { class: "hole" });
      this.bent = make(block, "path", { class: "bent", "stroke-width": 4 });
      this.solid = make(svg, "rect", { class: "solid", x: 0, width: SIZE });
      const all = make(svg, "g", { "clip-path": `url(#${id}-window)` });
      this.copies = [-1, 0, 1].flatMap((i) => [-1, 0, 1].map((j) => [i, j, make(all, "use", { href: "#" + id })]));
      this.plate = make(svg, "rect", { class: "plate", x: 0, width: SIZE, height: PLATE });
      this.scale = SIZE / film.frames[0].size[1];
      this.show(0);
    }

    show(strain) {
      const { frames } = this.film, last = frames.length - 1, s = this.scale;
      const place = last ? Math.min(strain / frames[last].strain, 1) * last : 0;
      const k = Math.max(Math.min(Math.floor(place), last - 1), 0), a = frames[k], b = frames[k + 1] || a, t = place - k;
      const [wide, high] = between(a.size, b.size, t).map((v) => v * s);
      const holes = a.holes.map((h, i) => between(h, b.holes[i], t)), marks = (t < 0.5 ? a : b).bent;
      this.holes.setAttribute("d", holes.map((h) => outline(h, s)).join(""));
      let lines = "";
      holes.forEach((h, i) => {
        for (let n = 0; n < h.length / 2; n++) if (marks[i][n] === "1") {
          const m = ((n + 1) % (h.length / 2)) * 2;
          lines += `M${(h[2 * n] * s).toFixed(1)},${(h[2 * n + 1] * s).toFixed(1)}L${(h[m] * s).toFixed(1)},${(h[m + 1] * s).toFixed(1)}`;
        }
      });
      this.bent.setAttribute("d", lines);
      for (const [i, j, copy] of this.copies) {
        copy.setAttribute("transform", `translate(${(SIZE - wide) / 2 + i * wide} ${SIZE - (j + 1) * high})`);
      }
      for (const box of [this.solid, this.clip]) {
        box.setAttribute("y", SIZE - high);
        box.setAttribute("height", high);
      }
      this.plate.setAttribute("y", SIZE - high - PLATE);
    }

    energy(strain) {
      const { stress, strain: end } = this.film.curve, step = end / (stress.length - 1);
      const whole = Math.min(Math.floor(strain / step), stress.length - 2);
      const at = stress[whole] + (stress[whole + 1] - stress[whole]) * (strain / step - whole);
      let sum = 0;
      for (let k = 0; k < whole; k++) sum += 0.5 * (stress[k] + stress[k + 1]) * step;
      return sum + 0.5 * (stress[whole] + at) * (strain - whole * step);
    }
  }

  return Press;
})();
