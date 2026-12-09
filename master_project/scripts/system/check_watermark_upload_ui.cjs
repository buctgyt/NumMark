// Historical v0.4 acceptance: assumes the 8 MiB, shopper-schema-only service.
// For the current generic importer use check_watermark_generic_ui.cjs instead.
// Run against an isolated local service: this check creates a dataset and a run.
// Uses the same external Playwright installation as check_watermark_web_ui.cjs.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");

const base = process.argv[2] || "http://127.0.0.1:8765";
const output = path.resolve(process.argv[3] || "reports/system_maintenance/web_upload_v1");
if (!["127.0.0.1", "localhost"].includes(new URL(base).hostname))
  throw new Error("This acceptance check only targets a local service.");

(async () => {
  await fs.mkdir(output, {recursive: true});
  const browser = await chromium.launch({args: ["--no-sandbox", "--disable-dev-shm-usage"]});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}, reducedMotion: "reduce"});
    const errors = [], uploads = [], detections = [], checks = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", r => {
      if (r.method() !== "POST") return;
      const name = new URL(r.url()).pathname;
      if (name === "/api/datasets") uploads.push(r.url());
      if (name.endsWith("/detect")) detections.push(r.url());
    });
    const upload = async (name, buffer) => {
      await page.setInputFiles("#csv-file", {name, mimeType: "text/csv", buffer});
      await page.waitForSelector("#csv-file:not([disabled])");
    };
    const errorText = async () => {
      await page.waitForSelector("#global-error:not([hidden])");
      return page.locator("#global-error").innerText();
    };
    // Construct the large file inside Chromium instead of copying it through CDP.
    const largeFile = async (selector, size, drag = false) => {
      await page.locator(selector).evaluate((element, {size, drag}) => {
        const bytes = new Uint8Array(size).fill(10);
        bytes.set(new TextEncoder().encode("a,b\n1,2\n"));
        const data = new DataTransfer();
        data.items.add(new File([bytes], "large.csv", {type: "text/csv"}));
        if (drag) element.dispatchEvent(new DragEvent("drop", {dataTransfer: data, bubbles: true}));
        else {element.files = data.files; element.dispatchEvent(new Event("change", {bubbles: true}));}
      }, {size, drag});
    };

    await page.goto(base);
    await page.waitForSelector("#column option", {state: "attached"});
    await page.click("#sample-button");
    await page.waitForSelector("#run-button:not([disabled])");
    const sample = await (await page.request.get(base + "/api/sample.csv")).body();
    const oldDataset = await page.locator("#dataset-summary").innerText();
    const count = uploads.length;

    await largeFile("#csv-file", 70 * 1024 * 1024);
    assert.match(await errorText(), /文件过大.*73,400,320.*8 MiB/);
    assert.equal(uploads.length, count);
    assert.equal(await page.locator("#dataset-summary").innerText(), oldDataset);
    assert.match(await page.locator("#run-status").innerText(), /当前仍选择「online_shoppers_sample.csv」/);
    checks.push("70 MiB file blocked before POST; selected dataset preserved explicitly");
    await page.screenshot({path: path.join(output, "oversized-upload-desktop.png"), fullPage: true});

    await largeFile("#drop-zone", 8 * 1024 * 1024 + 1, true);
    assert.match(await errorText(), /文件过大.*8,388,609/);
    assert.equal(uploads.length, count);
    checks.push("drag and drop enforces the same byte limit");

    await upload("empty.csv", Buffer.alloc(0));
    assert.match(await errorText(), /空文件/);
    assert.equal(uploads.length, count);
    checks.push("empty file blocked before POST");

    await largeFile("#csv-file", 8 * 1024 * 1024);
    await page.waitForSelector("#csv-file:not([disabled])");
    assert.match(await errorText(), /字段不匹配/);
    assert.equal(uploads.length, count + 1);
    checks.push("exact 8 MiB boundary reaches server validation");

    await upload("forest-schema.csv", Buffer.from("Elevation,Cover_Type\n2500,2\n"));
    assert.match(await errorText(), /尚不支持任意 CSV.*字段不匹配.*Elevation/);
    checks.push("unregistered dataset schema produces an explicit compatibility error");
    await page.setViewportSize({width: 390, height: 844});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.screenshot({path: path.join(output, "schema-error-mobile.png"), fullPage: true});
    checks.push("long schema errors fit a narrow screen");
    await page.setViewportSize({width: 1440, height: 1000});

    await upload("non-utf8.csv", Buffer.from([0xff, 0xfe, 0x41, 0x00]));
    assert.match(await errorText(), /UTF-8/);
    checks.push("encoding error retains server explanation");

    const endpoint = "**/api/datasets?*";
    await page.route(endpoint, route => route.abort("connectionreset"));
    await upload("retry.csv", sample);
    assert.match(await errorText(), /连接已中断.*SSH/);
    assert.equal(await page.inputValue("#csv-file"), "");
    checks.push("interrupted upload provides service and SSH recovery guidance");
    await page.unroute(endpoint);
    await upload("retry.csv", sample);
    await page.waitForSelector('#dataset-summary strong:has-text("retry.csv")');
    await page.waitForSelector("#run-button:not([disabled])");
    assert(await page.locator("#global-error").isHidden());
    checks.push("same file can be selected again and uploaded after recovery");

    await page.route(endpoint, route => route.fulfill({status: 502, contentType: "text/html", body: "<h1>Bad Gateway</h1>"}));
    await upload("retry.csv", sample);
    assert.match(await errorText(), /无法读取的响应（HTTP 502）/);
    await page.unroute(endpoint);
    checks.push("non-JSON service failure shows HTTP status instead of a parser exception");

    await page.fill("#message", "上传修复验证");
    await page.click("#run-button");
    await page.waitForSelector("#result-section:not([hidden])");
    const link = await page.locator('#result-section a[href$="/watermarked.csv"]').getAttribute("href");
    const report = await (await page.request.get(base + link.replace("/files/watermarked.csv", "/report"))).json();
    assert.equal(report.detection.watermarked.extracted_text, "上传修复验证");
    assert.equal(report.detection.watermarked.payload_ber, 0);
    assert(report.task.original && report.task.watermarked);
    checks.push("valid uploaded file still completes QIM, Chinese extraction and paired classification");

    await page.click('[data-view="verify"]');
    await page.waitForSelector(`#verify-run option[value="${report.id}"]`, {state: "attached"});
    await page.selectOption("#verify-run", report.id);
    await largeFile("#verify-file", 70 * 1024 * 1024);
    await page.click("#verify-button");
    assert.match(await page.locator("#verify-result").innerText(), /文件过大/);
    assert.equal(detections.length, 0);
    checks.push("independent verification also blocks 70 MiB before POST");

    const marked = await (await page.request.get(base + link)).body();
    await page.setInputFiles("#verify-file", {name: "watermarked.csv", mimeType: "text/csv", buffer: marked});
    await page.click("#verify-button");
    await page.waitForSelector("#verify-result .extracted-message");
    assert.equal(await page.locator("#verify-result .extracted-message").textContent(), "上传修复验证");
    checks.push("independent verification recovers after rejected large file");
    assert.deepEqual(errors, []);
    checks.push("no uncaught JavaScript errors");

    await fs.writeFile(path.join(output, "browser-acceptance.json"), JSON.stringify({
      checked_at: new Date().toISOString(), browser: browser.version(), base_url: base,
      checks, run_id: report.id, payload_ber: report.detection.watermarked.payload_ber,
      scope: "Synthetic 70 MiB file and forest-like headers; user's actual forest CSV not supplied",
    }, null, 2) + "\n");
    console.log(JSON.stringify({status: "passed", checks: checks.length, output}));
  } finally {await browser.close();}
})().catch(e => {console.error(e); process.exitCode = 1;});
