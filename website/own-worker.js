/* Runs the program of the referee beside the page, so that the page stays quick. All files come from this website. */
import { loadPyodide } from "./python/pyodide.mjs";

const say = (kind, what) => postMessage({ kind, what });

async function start() {
  say("stage", "Starting Python");
  const python = await loadPyodide({ indexURL: new URL("./python/", import.meta.url).href });
  say("stage", "Loading the tools for mathematics");
  await python.loadPackage(["numpy", "scipy", "pyyaml", "jsonschema"], { messageCallback: () => {}, checkIntegrity: true });
  say("stage", "Loading the referee");
  const get = async (name) => new Uint8Array(await (await fetch(new URL("./python/" + name, import.meta.url))).arrayBuffer());
  const [referee, engine] = await Promise.all([get("metareferee.zip"), get("fast.so")]);
  python.unpackArchive(referee, "zip", { extractDir: "/referee" });
  python.FS.mkdirTree("/engines");
  python.FS.writeFile("/engines/fast.so", engine);
  python.runPython(`
import os, sys
os.environ["METAREFEREE_FAST_FILES"] = "/engines"
sys.path.insert(0, "/referee")
import in_browser
`);
  return python.runPython("in_browser.from_page");
}

let ready = null;
onmessage = async ({ data }) => {
  try {
    ready ??= start();
    const crush = await ready;
    say("started", null);
    say("end", JSON.parse(crush(data, (kind, what) => say(kind, JSON.parse(what)))));
  } catch (problem) {
    ready = null;
    say("broken", String(problem.message || problem).trim().split("\n").pop().slice(0, 300));
  }
};
