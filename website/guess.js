/* The guessing game: two cells of equal weight, one choice, and then the calculated test of both. */
(() => {
  const { pairs } = JSON.parse(document.getElementById("films").textContent);
  const find = (id) => document.getElementById(id);
  const SECONDS = 4.5, calm = matchMedia("(prefers-reduced-motion: reduce)");
  const sides = ["left", "right"], buttons = sides.map(find);
  const verdict = find("verdict"), next = find("next");
  let round = 0, points = 0, presses = [], films = [], done = true;

  function begin() {
    films = Math.random() < 0.5 ? pairs[round] : [...pairs[round]].reverse();
    presses = films.map((f, k) => new Press(buttons[k].querySelector("svg"), f, "cell-" + sides[k]));
    find("round").textContent = `Pair ${round + 1} of ${pairs.length}`;
    verdict.textContent = "Choose the cell that takes in more energy.";
    buttons.forEach((b) => { b.disabled = false; b.className = "choice"; });
    measure(0);
    next.hidden = true;
    done = false;
  }

  function measure(strain) {
    const most = Math.max(...films.map((f) => f.energy));
    presses.forEach((p, k) => {
      const now = strain ? p.energy(strain) : 0;
      buttons[k].querySelector(".bar i").style.width = `${(100 * now) / most}%`;
      buttons[k].querySelector(".value").textContent = strain ? `${now.toFixed(2)} J/cm³` : "";
    });
  }

  function choose(chosen) {
    if (done) return;
    done = true;
    buttons.forEach((b, k) => { b.disabled = true; b.classList.toggle("chosen", k === chosen); });
    verdict.textContent = "Both cells are squeezed to half of their height.";
    const end = Math.min(...films.map((f) => f.curve.strain));
    const start = performance.now(), length = calm.matches ? 0 : 1000 * SECONDS;
    const step = (time) => {
      const share = length ? Math.min((time - start) / length, 1) : 1;
      presses.forEach((p) => p.show(Math.max(share, 0) * end));
      measure(Math.max(share, 0) * end);
      if (share < 1) requestAnimationFrame(step);
      else finish(chosen);
    };
    requestAnimationFrame(step);
  }

  const times = (v) => (v >= 10 ? Math.round(v) : v.toFixed(1)).toString();

  function finish(chosen) {
    const best = films[0].energy > films[1].energy ? 0 : 1, stiff = films[0].stiffness > films[1].stiffness ? 0 : 1;
    if (chosen === best) points += 1;
    buttons[best].classList.add("best");
    const more = films[best].energy / films[1 - best].energy, harder = films[stiff].stiffness / films[1 - stiff].stiffness;
    const about = stiff === best ? "It was also the stiffer one at the first touch, by a factor of "
                                 : `But at the first touch, the ${sides[stiff]} one was stiffer, by a factor of `;
    verdict.textContent = `${chosen === best ? "Right." : "Not this time."} The ${sides[best]} cell took in ${times(more)} times ` +
      `as much energy. ${about}${times(harder)}.`;
    round += 1;
    next.textContent = round < pairs.length ? "Next pair" : "See how you did";
    next.hidden = false;
    next.focus({ preventScroll: true });
  }

  function end() {
    verdict.textContent = `You were right in ${points} of ${pairs.length} pairs. Somebody who always chooses the stiffer cell gets ${find("game").dataset.stiffer}.`;
    find("round").textContent = "Result";
    round = 0;
    points = 0;
    next.textContent = "Play again";
  }

  buttons.forEach((b, k) => b.addEventListener("click", () => choose(k)));
  let finished = false;
  next.addEventListener("click", () => {
    if (round >= pairs.length) { end(); finished = true; }
    else { finished = false; begin(); }
  });
  find("game").hidden = false;
  begin();
})();
