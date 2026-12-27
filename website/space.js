/* A lattice in space that visitors can turn and squeeze. The shapes come from space.bin, see make_space.py. */
(() => {
  const root = document.getElementById("space"), canvas = document.getElementById("view");
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
  const say = (id, text) => { document.getElementById(id).textContent = text; };
  root.hidden = false;
  if (!gl) return say("told", "Your browser cannot draw in three dimensions, so this page shows nothing here.");

  /* ---- small matrices: rows of three numbers, because nothing needs perspective ---- */
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const axes = (turn, tilt) => {
    const right = [Math.cos(turn), Math.sin(turn), 0];
    const ahead = [-Math.sin(turn) * Math.cos(tilt), Math.cos(turn) * Math.cos(tilt), -Math.sin(tilt)];
    return { right, ahead, up: cross(right, ahead) };
  };

  /* ---- the two drawing programs ---- */
  const COMMON = `#version 300 es
precision highp float;
uniform vec3 right, up, ahead, middle;
uniform float scale, share, squeeze;
out vec3 normal;
out float bent, depth;
vec4 place(vec3 p) {
  vec3 q = p - middle;
  depth = dot(q, ahead) * scale;
  return vec4(dot(q, right) * scale, dot(q, up) * scale, depth * 0.4, 1.0);
}`;
  const WALLS = COMMON + `
layout(location=0) in vec3 p0; layout(location=1) in vec3 p1;
layout(location=2) in vec3 n0; layout(location=3) in vec3 n1;
layout(location=4) in float b0; layout(location=5) in float b1;
void main() { normal = mix(n0, n1, share); bent = mix(b0, b1, share); gl_Position = place(mix(p0, p1, share)); }`;
  /* every piece of a strut is a rod with round ends: along = 0 or 1, and the direction on the ball around this end */
  const STRUTS = COMMON + `
uniform float radius;
layout(location=0) in vec3 a0; layout(location=1) in vec3 a1;
layout(location=2) in vec3 e0; layout(location=3) in vec3 e1;
layout(location=4) in vec2 b0; layout(location=5) in vec2 b1; layout(location=6) in vec4 ball;
void main() {
  vec3 a = mix(a0, a1, share), e = mix(e0, e1, share), z = normalize(e - a);
  vec3 x = normalize(cross(z, abs(z.z) < 0.9 ? vec3(0, 0, 1) : vec3(1, 0, 0))), y = cross(z, x);
  normal = x * ball.x + y * ball.y + z * ball.z;
  vec2 b = mix(b0, b1, share);
  bent = mix(b.x, b.y, ball.w);
  gl_Position = place(mix(a, e, ball.w) + radius * normal);
}`;
  const LIGHT = `#version 300 es
precision highp float;
uniform vec3 ahead, front, back, yield_, paper;
in vec3 normal;
in float bent, depth;
out vec4 colour;
void main() {
  vec3 n = normalize(normal);
  float seen = dot(n, ahead);
  float bright = 0.45 + 0.62 * max(dot(seen < 0.0 ? n : -n, normalize(vec3(-0.35, -0.7, 0.62))), 0.0);
  vec3 c = mix(seen < 0.0 ? front : back, yield_, smoothstep(0.1, 0.75, bent)) * bright;
  colour = vec4(mix(c, paper, clamp(depth * 0.5 + 0.35, 0.0, 1.0) * 0.4), 1.0);
}`;
  const LINES = COMMON + `
layout(location=0) in vec3 p;
void main() { normal = vec3(0); bent = 0.0; gl_Position = place(p); }`;
  const FLAT = `#version 300 es
precision highp float;
uniform vec4 paint;
out vec4 colour;
void main() { colour = paint; }`;
  const program = (vertex, fragment) => {
    const p = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const s = gl.createShader(kind);
      gl.shaderSource(s, text);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const at = {};
    for (let k = 0; k < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); k++) {
      const { name } = gl.getActiveUniform(p, k);
      at[name] = gl.getUniformLocation(p, name);
    }
    return { p, at };
  };
  const use = { walls: program(WALLS, LIGHT), struts: program(STRUTS, LIGHT), lines: program(LINES, FLAT) };

  const store = (data, target = gl.ARRAY_BUFFER) => {
    const b = gl.createBuffer();
    gl.bindBuffer(target, b);
    gl.bufferData(target, data, gl.STATIC_DRAW);
    return b;
  };
  const feed = (place, buffer, size, { stride = 0, offset = 0, each = 0, type = gl.FLOAT, whole = false } = {}) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(place);
    gl.vertexAttribPointer(place, size, type, whole, stride, offset);
    gl.vertexAttribDivisor(place, each);
  };

  /* a rod with round ends, as a list of (direction on the ball, end) */
  const rod = (() => {
    const around = 10, rings = [[-1, 0], [-0.7071, 0], [0, 0], [0, 1], [0.7071, 1], [1, 1]], out = [];
    const point = (r, k) => {
      const [z, end] = rings[r], wide = Math.sqrt(1 - z * z), w = (2 * Math.PI * k) / around;
      return [wide * Math.cos(w), wide * Math.sin(w), z, end];
    };
    for (let r = 0; r + 1 < rings.length; r++) for (let k = 0; k < around; k++) {
      out.push(...point(r, k), ...point(r, k + 1), ...point(r + 1, k), ...point(r, k + 1), ...point(r + 1, k + 1), ...point(r + 1, k));
    }
    return { buffer: store(new Float32Array(out)), count: out.length / 4 };
  })();

  /* ---- reading the file ---- */
  const read = (buffer) => {
    const size = new DataView(buffer).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)));
    let at = 4 + size;
    const take = (Kind, count) => {
      const out = new Kind(buffer.slice(at, at + count * Kind.BYTES_PER_ELEMENT));
      at += count * Kind.BYTES_PER_ELEMENT;
      return out;
    };
    return head.films.map((film) => {
      const { nodes: n, points: m, frames, corners } = film;
      const start = take(Uint16Array, 3 * n), steps = take(Int16Array, 3 * n * frames), node = take(Uint16Array, m);
      const index = take(Uint16Array, corners), cell = take(Int8Array, 3 * m), colour = take(Uint8Array, m * frames);
      at += (4 - (at % 4)) % 4;
      const moved = new Float32Array(3 * n), places = [];
      for (let f = 0; f < frames; f++) {
        const p = new Float32Array(3 * m);
        for (let d = 0; d < 3; d++) {
          for (let k = 0; k < n; k++) moved[d * n + k] += steps[(3 * f + d) * n + k];
          for (let k = 0; k < m; k++) {
            const j = d * n + node[k];
            p[3 * k + d] = ((start[j] * 2) / 65535 - 0.5 + (moved[j] * head.widest) / 32767 + cell[3 * k + d]) * film.size[f][d];
          }
        }
        places.push(p);
      }
      const colours = places.map((_, f) => store(colour.subarray(f * m, (f + 1) * m)));
      const shapes = film.kind === "walls" ? places.map((p) => store(slopes(p, index))) : [];
      return { ...film, places: places.map((p) => store(p)), shapes, colours, index: corners ? indices(index) : null };
    });
  };
  const indices = (data) => {
    gl.bindVertexArray(null);
    return store(data, gl.ELEMENT_ARRAY_BUFFER);
  };
  /* mean direction of the wall at every corner, which gives smooth shades */
  const slopes = (p, index) => {
    const out = new Float32Array(p.length);
    for (let k = 0; k < index.length; k += 3) {
      const [a, b, c] = [3 * index[k], 3 * index[k + 1], 3 * index[k + 2]];
      const n = cross([p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]], [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]]);
      for (const v of [a, b, c]) for (let d = 0; d < 3; d++) out[v + d] += n[d];
    }
    return out;
  };

  /* ---- drawing ---- */
  let films = [], now = 0, strain = 0.2, turn = 0.56, tilt = 0.42, waiting = false;
  const array = gl.createVertexArray(), box = gl.createBuffer();
  const colour = (name) => {
    const probe = document.createElement("canvas").getContext("2d");
    probe.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    probe.fillRect(0, 0, 1, 1);
    return [...probe.getImageData(0, 0, 1, 1).data].slice(0, 3).map((v) => v / 255);
  };
  const draw = () => {
    waiting = false;
    const film = films[now];
    if (!film) return;
    const pixels = Math.round(canvas.clientWidth * Math.min(window.devicePixelRatio || 1, 2));
    if (canvas.width !== pixels) canvas.width = canvas.height = pixels;
    gl.viewport(0, 0, pixels, pixels);
    gl.clearColor(0, 0, 0, 0);
    gl.enable(gl.DEPTH_TEST);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const last = film.frames - 1;
    let k = 0;
    while (k < last - 1 && film.strains[k + 1] <= strain) k++;
    const share = Math.min(Math.max((strain - film.strains[k]) / (film.strains[k + 1] - film.strains[k]), 0), 1);
    const size = film.size[k].map((v, d) => v + (film.size[k + 1][d] - v) * share), whole = film.size[0];
    const { right, up, ahead } = axes(turn, tilt), solid = colour("--solid"), paper = colour("--sheet"), plate = colour("--plate");
    const set = ({ p, at }) => {
      gl.useProgram(p);
      gl.uniform3fv(at.right, right);
      gl.uniform3fv(at.up, up);
      gl.uniform3fv(at.ahead, ahead);
      gl.uniform3f(at.middle, size[0] / 2, size[1] / 2, whole[2] * 0.47);
      gl.uniform1f(at.scale, 1.12 / whole[2]);
      if (at.share) gl.uniform1f(at.share, share);
      return at;
    };
    gl.bindVertexArray(array);
    const at = set(use[film.kind]);
    gl.uniform3fv(at.front, solid);
    gl.uniform3fv(at.back, solid.map((v) => v + (1 - v) * 0.45));
    gl.uniform3fv(at.yield_, colour("--yield"));
    gl.uniform3fv(at.paper, paper);
    if (film.kind === "walls") {
      [film.places[k], film.places[k + 1], film.shapes[k], film.shapes[k + 1]].forEach((b, i) => feed(i, b, 3));
      [film.colours[k], film.colours[k + 1]].forEach((b, i) => feed(4 + i, b, 1, { type: gl.UNSIGNED_BYTE, whole: true }));
      gl.disableVertexAttribArray(6);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, film.index);
      gl.drawElements(gl.TRIANGLES, film.corners, gl.UNSIGNED_SHORT, 0);
    } else {
      gl.uniform1f(at.radius, film.radius);
      [0, 1].forEach((end) => [k, k + 1].forEach((f, i) => feed(2 * end + i, film.places[f], 3, { stride: 24, offset: 12 * end, each: 1 })));
      [k, k + 1].forEach((f, i) => feed(4 + i, film.colours[f], 2, { type: gl.UNSIGNED_BYTE, whole: true, each: 1 }));
      feed(6, rod.buffer, 4);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, rod.count, film.points / 2);
    }
    /* the block as a thin frame, and the height that it had at the start */
    const [x, y, z] = size, corner = (i) => [i & 1 ? x : 0, i & 2 ? y : 0];
    const ring = (h) => [0, 1, 1, 3, 3, 2, 2, 0].flatMap((i) => [...corner(i), h]);
    const lines = new Float32Array([...ring(0), ...ring(z), ...[0, 1, 2, 3].flatMap((i) => [...corner(i), 0, ...corner(i), whole[2]]), ...ring(whole[2])]);
    for (let i = 1; i < 7; i++) gl.disableVertexAttribArray(i);
    gl.bindBuffer(gl.ARRAY_BUFFER, box);
    gl.bufferData(gl.ARRAY_BUFFER, lines, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);
    gl.uniform4f(set(use.lines).paint, ...plate, 1);
    gl.drawArrays(gl.LINES, 0, lines.length / 3);
  };
  const later = () => { if (!waiting) { waiting = true; requestAnimationFrame(draw); } };

  /* ---- the curve and the numbers ---- */
  const graph = document.getElementById("force"), line = document.getElementById("whole"), done = document.getElementById("done");
  const area = document.getElementById("area"), dot = document.getElementById("dot"), slider = document.getElementById("push");
  const X = (e) => 46 + (502 * e) / 0.5, Y = (s, top) => 236 - (220 * s) / top;
  const stress = (film, e) => {
    const at = (Math.min(e, film.end) / film.end) * (film.stress.length - 1), k = Math.min(Math.floor(at), film.stress.length - 2);
    return film.stress[k] + (film.stress[k + 1] - film.stress[k]) * (at - k);
  };
  const three = (v) => (v === 0 ? "0" : v >= 100 ? v.toFixed(0) : v.toPrecision(3).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, ""));
  const show = () => {
    const film = films[now], n = film.stress.length - 1, points = [];
    let energy = 0, before = [0, 0];
    for (let k = 0; k <= n; k++) {
      const e = (film.end * k) / n;
      if (e < strain) points.push([e, film.stress[k]]);
    }
    points.push([strain, stress(film, strain)]);
    for (const p of points) { energy += 0.5 * (p[1] + before[1]) * (p[0] - before[0]); before = p; }
    const text = (list) => list.map(([e, s]) => `${X(e).toFixed(1)},${Y(s, film.top).toFixed(1)}`).join(" ");
    done.setAttribute("points", text(points));
    area.setAttribute("points", `${X(0)},236 ${text(points)} ${X(strain).toFixed(1)},236`);
    dot.setAttribute("cx", X(strain));
    dot.setAttribute("cy", Y(before[1], film.top));
    say("squeezed", `${Math.round(strain * 100)}%`);
    say("stress", `${three(before[1])} MPa`);
    say("energy", `${three(energy)} MJ/m³`);
    slider.value = Math.round(strain * 1000);
    slider.setAttribute("aria-valuetext", `${Math.round(strain * 100)} percent of the height is squeezed away`);
    later();
  };
  const choose = (k) => {
    now = k;
    const film = films[k], n = film.stress.length - 1;
    film.top = Math.max(...film.stress) * 1.08;
    line.setAttribute("points", film.stress.map((s, i) => `${X((film.end * i) / n).toFixed(1)},${Y(s, film.top).toFixed(1)}`).join(" "));
    say("top", `${three(film.top)} MPa`);
    document.querySelectorAll("#kinds button").forEach((b, i) => b.setAttribute("aria-pressed", i === k));
    say("told", document.querySelectorAll("#kinds button")[k].dataset.about);
    show();
  };

  /* ---- hands ---- */
  let held = null, running = 0;
  const stop = () => { cancelAnimationFrame(running); running = 0; say("play", "Squeeze it"); };
  canvas.addEventListener("pointerdown", (e) => { held = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!held) return;
    turn += (e.clientX - held[0]) * 0.008;
    tilt = Math.min(Math.max(tilt + (e.clientY - held[1]) * 0.008, -0.2), 1.45);
    held = [e.clientX, e.clientY];
    later();
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = null; });
  canvas.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key];
    if (!step) return;
    e.preventDefault();
    turn += step[0];
    tilt = Math.min(Math.max(tilt + step[1], -0.2), 1.45);
    later();
  });
  slider.addEventListener("input", () => { stop(); strain = slider.value / 1000; show(); });
  document.getElementById("play").addEventListener("click", () => {
    if (running) return stop();
    const from = performance.now(), begin = strain >= 0.499 ? 0 : strain;
    say("play", "Stop");
    const move = (t) => {
      strain = Math.min(begin + (t - from) / 11000, 0.5);
      show();
      if (strain < 0.5) running = requestAnimationFrame(move);
      else stop();
    };
    running = requestAnimationFrame(move);
  });
  document.querySelectorAll("#kinds button").forEach((b, k) => b.addEventListener("click", () => { stop(); choose(k); }));
  window.addEventListener("resize", later);
  matchMedia("(prefers-color-scheme:dark)").addEventListener("change", later);

  fetch("space.bin").then((r) => {
    if (!r.ok) throw new Error(r.status);
    return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }).then((buffer) => {
    films = read(buffer);
    graph.removeAttribute("hidden");
    choose(0);
  }).catch(() => say("told", "The lattices could not be loaded. Please try again later."));
})();
