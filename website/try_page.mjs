/* Opens the page "Draw a lattice and crush it" in a real browser and runs the test, as a visitor would do it.

     npm install puppeteer-core
     node website/try_page.mjs _site picture.jpg Honeycomb Foam

   Prints the answer of the page for each pattern, and saves a picture of the last one. */
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import puppeteer from "puppeteer-core";

const [folder, picture, ...names] = process.argv.slice(2);
const kinds = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".css": "text/css",
                ".json": "application/json", ".svg": "image/svg+xml" };
const server = http.createServer((ask, answer) => {
  const file = path.join(folder, path.normalize(decodeURIComponent(ask.url.split("?")[0])));
  if (!fs.existsSync(file)) { answer.writeHead(404); answer.end(); return; }
  answer.writeHead(200, { "Content-Type": kinds[path.extname(file)] ?? "application/octet-stream" });
  answer.end(fs.readFileSync(file));
}).listen(8123);
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", args: ["--no-sandbox"] });
const page = await browser.newPage();
await page.setViewport({ width: 1200, height: 1500 });
let bad = 0;
page.on("pageerror", (e) => { bad += 1; console.log("ERROR", String(e).slice(0, 400)); });
page.on("requestfailed", (r) => console.log("NOT LOADED", r.url()));
await page.goto("http://localhost:8123/own.html", { waitUntil: "load" });
const text = (id) => page.evaluate((i) => document.getElementById(i).textContent, id);
for (const name of names) {
  await page.evaluate((n) => [...document.querySelectorAll("#starts button")].find((b) => b.textContent === n).click(), name);
  const began = Date.now();
  await page.click("#go");
  let before = "";
  for (let k = 0; k < 1500; k++) {
    await new Promise((done) => setTimeout(done, 200));
    const now = await text("stage");
    if (now !== before && !now.startsWith("Crushing")) console.log(((Date.now() - began) / 1000).toFixed(1), now);
    before = now;
    if ((await text("go")) !== "Stop") break;
  }
  const answer = await text("answer");
  if (!answer) bad += 1;
  console.log("ANSWER", name, "|", answer, "|", await text("facts"));
}
/* the quick guess, which needs no test */
await page.click("#foresee");
await page.evaluate((n) => [...document.querySelectorAll("#starts button")].find((b) => b.textContent === n).click(), names[0]);
const asked = Date.now();
while (!(await text("guessed")).startsWith("Quick guess") && Date.now() - asked < 60000) await new Promise((done) => setTimeout(done, 200));
const band = await page.evaluate(() => document.getElementById("band").getAttribute("points"));
if (!band) bad += 1;
console.log("GUESS", names[0], ((Date.now() - asked) / 1000).toFixed(1), "s |", await text("guessed"));
await page.screenshot({ path: picture, type: "jpeg", quality: 60 });
await browser.close();
server.close();
process.exit(bad ? 1 : 0);
