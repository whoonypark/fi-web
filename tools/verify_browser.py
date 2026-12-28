"""Open the finished HTML file from disk, without a network, and check it through the page itself:

    python tools/verify_browser.py build/demo      (index.html)
    python tools/verify_browser.py private/real    (newest file in private/share)

Runs Google Chrome and WebKit, the engine of Safari. It types made-up values into the form,
presses Calculate and compares the result with scikit-learn and the original JavaScript.
Add --timing to measure only how long the first opening takes.
"""
import json
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from export_model import ROOT, build, load_source
from impute import fill_blanks
from verify import LIMIT, ONNX_LIMIT, as_typed, python_scores, random_rows, run_js, split_rows, with_blanks

BROWSERS = {"Chrome": ("chromium", {"channel": "chrome"}), "WebKit": ("webkit", {})}
SEED = 11
CASES = 1000
READY = "#form:not([hidden])"

# Fills in the form as a person would, presses Calculate and reads what the page shows.
CALCULATE = """async (cases) => {
  const $ = (id) => document.getElementById(id);
  const form = $("form"), results = [];
  for (const typed of cases) {
    form.reset();
    for (const [name, text] of Object.entries(typed)) {
      // A list box takes "1", not "1.0"; an unknown value would silently leave it blank.
      const value = $(name).tagName === "SELECT" && text ? String(Number(text)) : text;
      $(name).value = value;
      if ($(name).value !== value) throw new Error(`${name} did not accept ${text}`);
    }
    $(Object.keys(typed)[0]).dispatchEvent(new Event("input", { bubbles: true }));
    form.requestSubmit();
    const until = performance.now() + 10000;
    while ($("result").hidden && $("problems").hidden && $("status").hidden) {
      if (performance.now() > until) throw new Error("no answer after 10 seconds");
      await new Promise((done) => { const c = new MessageChannel(); c.port1.onmessage = done; c.port2.postMessage(0); });
    }
    results.push({
      result: !$("result").hidden, problems: $("problems").hidden ? [] : [...$("problem-list").children].map((e) => e.textContent),
      status: $("status").hidden ? "" : $("status").textContent, score: Number($("score").dataset.score),
      decision: $("decision").textContent, title: $("replaced-title").textContent,
      values: [...$("replaced-list").children].map((e) => Number(e.dataset.value)),
    });
  }
  return results;
}"""


def expected_results(source, exported, imputer, rows):
    features = source["features"]
    filled = fill_blanks(rows, source["preprocessing"]["median"], features, imputer)
    return filled, python_scores(source, filled)


def finished_file(source):
    if source["demo"]:
        return ROOT / "index.html"
    files = sorted((ROOT / "private" / "share").glob("FI_calculator_study_model_*.html"))
    if not files:
        raise SystemExit("STOPPED: run node tools/build_html.mjs study first")
    return files[-1]


def check_browser(job):
    """All checks in one browser. Returns lines of (passed, name, detail)."""
    name, page_file, folder, plan = job
    lines = []
    report = lambda passed, title, detail: lines.append((bool(passed), f"{name}: {title}", detail))
    engine, options = BROWSERS[name]
    with sync_playwright() as p:
        browser = getattr(p, engine).launch(**options)
        version = browser.version

        # With a network: whatever the page asks for would show up here.
        context = browser.new_context()
        page = context.new_page()
        requests, messages = [], []
        page.on("request", lambda r: requests.append(r.url[:80]))
        page.on("console", lambda m: messages.append(m.text) if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: messages.append(str(e)))
        page.goto(page_file.as_uri())
        page.wait_for_selector(READY, timeout=30000)
        page.evaluate(CALCULATE, [plan["good"]])
        outside = [u for u in requests if not u.startswith((page_file.as_uri()[:80], "data:"))]
        report(not outside, "requests outside the file", f"{len(outside)} {outside[:3] if outside else ''}(version {version})")
        report(not messages, "errors in the console", f"{len(messages)} {messages[:2] if messages else ''}")
        blocked = page.evaluate("""async () => {
          const seen = [];
          document.addEventListener("securitypolicyviolation", (e) => seen.push(e.effectiveDirective));
          await fetch("https://example.com/").catch(() => {});
          new Image().src = "https://example.com/x.png";
          try { new WebSocket("wss://example.com/"); } catch {}
          await new Promise((done) => setTimeout(done, 300));
          return seen;
        }""")
        report({"connect-src", "img-src"} <= set(blocked), "the page's own rules block connections", ", ".join(blocked))
        context.close()

        context = browser.new_context(offline=True)
        page = context.new_page()
        page.goto(page_file.as_uri())
        page.wait_for_selector(READY, timeout=30000)
        demo_shown = page.locator("#demo-banner").is_visible()
        confidential = page.get_by_text("confidential test copy").count() == 1
        report(demo_shown == plan["demo"] and confidential != plan["demo"], "banner",
               "DEMO MODEL" if demo_shown else "confidential test copy" if confidential else "MISSING")

        for title, part in plan["parts"].items():
            results = page.evaluate(CALCULATE, part["typed"])
            refused = sum(not r["result"] for r in results)
            if refused:
                report(False, title, f"{refused} of {len(results)} valid inputs gave no result")
                continue
            difference = np.abs(np.array([r["score"] for r in results]) - np.array(part["python"])).max()
            old = np.abs(np.array([r["score"] for r in results]) - np.array(part["javascript"])).max()
            above = [r["decision"].startswith("Above") for r in results]
            equal = sum(a == b for a, b in zip(above, part["above"]))
            values = max((abs(a - b) for r, want in zip(results, part["replaced"]) for a, b in zip(r["values"], want)), default=0)
            counts = all(len(r["values"]) == len(want) for r, want in zip(results, part["replaced"]))
            report(difference <= ONNX_LIMIT and old <= ONNX_LIMIT and equal == len(results) and values <= LIMIT and counts, title,
                   f"{len(results)} inputs, largest difference to Python {difference:.2e}, to the original JavaScript {old:.2e} "
                   f"(limit {ONNX_LIMIT:.0e}), decisions equal {equal}/{len(results)}, replaced values {values:.2e} (limit {LIMIT:.0e})")

        wrong = page.evaluate(CALCULATE, [case for _, case, _ in plan["wrong"]])
        for (title, _, text), r in zip(plan["wrong"], wrong):
            report(not r["result"] and len(r["problems"]) == 1 and text in r["problems"][0], f"refused, {title}",
                   "; ".join(r["problems"]) or "A RESULT WAS SHOWN")
        repeated = page.evaluate(CALCULATE, [plan["good"]] * 5)
        report(all(r == repeated[0] for r in repeated), "same input, same result", f"{len(repeated)} times")

        # Changing a value while or after calculating must remove the old result.
        page.evaluate("""() => { document.getElementById("form").requestSubmit();
          document.getElementById("age").dispatchEvent(new Event("input", { bubbles: true })); }""")
        page.wait_for_timeout(200)
        report(page.locator("#result").is_hidden(), "no old result next to changed inputs", "hidden")

        ties = 0
        for case in plan["ties"]:
            page.goto((Path(folder) / f"{case['name']}.html").as_uri())
            page.wait_for_selector(READY, timeout=30000)
            ties += page.evaluate(CALCULATE, [case["typed"]])[0]["decision"].startswith("Above") == case["above"]
        report(ties == len(plan["ties"]), "score equal to the threshold, or 1e-9 beside it", f"{ties}/{len(plan['ties'])} decisions correct")

        page.goto((Path(folder) / "broken-model.html").as_uri())
        page.get_by_text("The model file could not be loaded").wait_for(timeout=30000)
        report(page.locator("#form").is_hidden() and page.locator("#result").is_hidden(), "damaged model",
               "error shown, no form and no result")
        browser.close()
    return lines


def make_plan(source, exported, model_file, imputer, imputer_file):
    features, fields = source["features"], exported["fields"]
    rng = np.random.default_rng(SEED)
    order = np.argsort([f["order"] for f in fields])  # The page lists replaced values in screen order.

    def part(rows):
        filled, scores = expected_results(source, exported, imputer, rows)
        old = run_js(model_file, features, rows, imputer_file)
        return {"typed": as_typed(features, rows), "python": scores.tolist(), "javascript": [r["score"] for r in old],
                "above": (scores >= source["threshold"]).tolist(),
                "replaced": [[float(filled[k, i]) for i in order if np.isnan(row[i])] for k, row in enumerate(rows)]}

    random, _ = with_blanks(rng, fields, random_rows(rng, fields, CASES))
    edges = split_rows(rng, fields, exported["trees"], CASES)
    parts = {"random inputs": part(random), "inputs on tree splits": part(edges)}
    good = as_typed(features, np.where([f["required"] for f in fields], np.array(source["preprocessing"]["median"]), np.nan)[None])[0]
    good = {k: (str(round(float(v))) if v and next(f for f in fields if f["name"] == k).get("integer") else v) for k, v in good.items()}
    wrong = [("a required field is blank", {**good, "creatinine_max": ""}, "Required."),
             ("age 17", {**good, "age": "17"}, "Must be between 18 and 120."),
             ("day 15 of enteral nutrition", {**good, "day_index": "15"}, "Outside the range of the model"),
             ("text instead of a number", {**good, "platelet_avg": "abc"}, "Enter a number"),
             ("a comma as decimal sign", {**good, "creatinine_max": "1,2"}, "Enter a number"),
             ("a negative volume", {**good, "grv_prev1d": "-1"}, "Must be between")]
    ties, thresholds = [], {}
    first = parts["random inputs"]
    for k in (0, 1, 2):  # Every field filled, all optional blank, partly blank.
        for label, shift, above in (("equal", 0.0, True), ("higher", 1e-9, False), ("lower", -1e-9, True)):
            thresholds[f"{label}-{k}"] = first["python"][k] + shift
            ties.append({"name": f"{label}-{k}", "typed": first["typed"][k], "above": above})
    return {"demo": source["demo"], "parts": parts, "good": good, "wrong": wrong, "ties": ties}, thresholds


def timing(page_file):
    """Time from opening the file to the form being ready, each time in a new browser."""
    with sync_playwright() as p:
        for name, slowdown in (("Chrome", 1), ("Chrome", 4), ("WebKit", 1)):
            engine, options = BROWSERS[name]
            times = []
            for _ in range(5):
                browser = getattr(p, engine).launch(**options)
                context = browser.new_context(offline=True)
                page = context.new_page()
                if slowdown > 1:
                    context.new_cdp_session(page).send("Emulation.setCPUThrottlingRate", {"rate": slowdown})
                start = time.perf_counter()
                page.goto(page_file.as_uri(), wait_until="commit")
                page.wait_for_selector(READY, timeout=60000)
                times.append(time.perf_counter() - start)
                browser.close()
            label = f"{name}, processor slowed {slowdown} times" if slowdown > 1 else name
            print(f"{label}: median {statistics.median(times):.2f} s, slowest {max(times):.2f} s ({len(times)} openings)")


def main():
    args = [a for a in sys.argv[1:] if a != "--timing"]
    if len(args) != 1:
        raise SystemExit(__doc__)
    source = load_source(args[0])
    page_file = finished_file(source)
    print(f"File: {page_file.relative_to(ROOT)}, {page_file.stat().st_size / 1e6:.1f} MB "
          f"({'practice' if source['demo'] else 'REAL'} model)")
    if "--timing" in sys.argv:
        timing(page_file)
        return
    target, name = ("demo", ".demo") if source["demo"] else ("study", "")
    exported = json.loads(json.dumps(build(source)))
    use_mice = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))[target] == "mice"
    imputer_file = ROOT / f"imputer{name}.json" if use_mice else None
    imputer = json.loads(imputer_file.read_text(encoding="utf-8")) if use_mice else None
    plan, thresholds = make_plan(source, exported, ROOT / f"model{name}.json", imputer, imputer_file)
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["node", str(ROOT / "tools" / "build_test_pages.mjs"), target, folder],
                       input=json.dumps(thresholds), text=True, check=True)
        same = (Path(folder) / "same.html").read_bytes() == page_file.read_bytes()
        lines = [(same, "file is up to date", "compared with a fresh build")]
        with ProcessPoolExecutor(len(BROWSERS)) as pool:
            for result in pool.map(check_browser, [(b, page_file, folder, plan) for b in BROWSERS]):
                lines += result
    for passed, title, detail in lines:
        print(f"[{'PASS' if passed else 'FAIL'}] {title}: {detail}")
    failures = sum(not passed for passed, _, _ in lines)
    print("\nALL CHECKS PASSED" if not failures else f"\n{failures} CHECK(S) FAILED")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
