// Historical v0.6 continuous-page UI check. For v0.7 use check_watermark_workflow_ui.cjs.
// Optional browser acceptance check against an already running local service.
// Requires Playwright and its Chromium; installs are kept outside this project.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");

const base = process.argv[2] || "http://127.0.0.1:8765";
const output = path.resolve(process.argv[3] || "reports/system_maintenance/web_text_v2");
if (!["127.0.0.1", "localhost"].includes(new URL(base).hostname))
  throw new Error("This acceptance check only targets a local service.");

(async () => {
  await fs.mkdir(output, {recursive: true});
  const browser = await chromium.launch({args: ["--no-sandbox", "--disable-dev-shm-usage"]});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}, reducedMotion: "reduce"});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    const json = async endpoint => {
      const response = await page.request.get(base + endpoint);
      assert.equal(response.status(), 200);
      return response.json();
    };
    const noOverflow = async () => assert(await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth + 1), "Page overflows viewport");
    const currentReport = async () => {
      await page.waitForSelector("#result-section:not([hidden])");
      const link = await page.locator('#result-section a[href$="/watermarked.csv"]').getAttribute("href");
      return json(link.replace("/files/watermarked.csv", "/report"));
    };
    await page.goto(base);
    await page.waitForSelector("#column option", {state: "attached"});
    await noOverflow();
    await page.screenshot({path: path.join(output, "workspace-desktop.png"), fullPage: true});
    await page.click("#sample-button");
    await page.waitForSelector("#run-button:not([disabled])");
    const watermarkMessage = "数据所有者：张三 <b>2026</b>🙂";
    await page.fill("#message", watermarkMessage);
    assert.equal(await page.inputValue("#message"), watermarkMessage);
    await page.click("#run-button");
    const first = await currentReport();
    assert.equal(first.detection.watermarked.extracted_text, watermarkMessage);
    assert.equal(first.detection.watermarked.payload_ber, 0);
    assert.equal(first.detection.watermarked.coded_ber, 0);
    assert.equal(await page.locator(".extracted-message").textContent(), watermarkMessage);
    assert.equal(await page.locator(".extracted-message b").count(), 0);
    assert(!(await page.locator("#result-section").innerText()).includes("接受"));
    assert(first.distortion.protected_columns_unchanged);
    assert(first.task.original && first.task.watermarked);
    for (const value of Object.values(first.task.delta)) {
      if (value != null && value !== 0 && Math.abs(value) < 0.0001)
        assert((await page.locator("#result-section").innerText()).includes(value.toExponential(2)));
    }
    await page.waitForSelector("#run-button:not([disabled])");
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.locator('#result-section a[href$="/watermarked.csv"]').click(),
    ]);
    const downloaded = path.join(output, "downloaded-watermarked.csv");
    await download.saveAs(downloaded);
    await noOverflow();
    await page.evaluate(() => window.scrollTo({top: 0, behavior: "instant"}));
    await page.screenshot({path: path.join(output, "joint-results-desktop.png"), fullPage: true});

    await page.click('[data-view="verify"]');
    await page.waitForSelector(`#verify-run option[value="${first.id}"]`, {state: "attached"});
    await page.selectOption("#verify-run", first.id);
    await page.setInputFiles("#verify-file", downloaded);
    await page.click("#verify-button");
    await page.waitForSelector("#verify-result .notice");
    const verificationText = await page.locator("#verify-result").innerText();
    assert(verificationText.includes("水印提取完成") && verificationText.includes("字节完全一致"));
    assert.equal(await page.locator("#verify-result .extracted-message").textContent(), watermarkMessage);
    await page.screenshot({path: path.join(output, "file-verification.png"), fullPage: true});

    await page.click('[data-view="history"]');
    await page.locator(`[data-replay="${first.id}"]`).click();
    await page.waitForSelector(`#result-section:not([hidden]) a[href$="/watermarked.csv"]:not([href*="${first.id}"])`);
    const replay = await currentReport();
    assert.equal(replay.artifact_sha256, first.artifact_sha256);
    assert.deepEqual(replay.task, first.task);
    await page.waitForSelector("#run-button:not([disabled])");

    await page.fill("#message", "中".repeat(30));
    assert(await page.locator("#run-button").isDisabled());
    assert((await page.locator("#capacity-info").innerText()).includes("最多容纳"));
    await page.selectOption("#repetition", "1");
    await page.waitForSelector("#run-button:not([disabled])");
    const longMessage = "可扩展数据水印系统：中文消息用于下游分类任务对照验证。".repeat(2);
    await page.fill("#message", longMessage);
    await page.waitForSelector("#run-button:not([disabled])");
    const rawResponse = await page.request.get(base + "/api/sample.csv");
    const raw = await rawResponse.text();
    const unlabelled = raw.trimEnd().split(/\r?\n/).map(line => line.slice(0, line.lastIndexOf(","))).join("\r\n") + "\r\n";
    await page.setInputFiles("#csv-file", {name: "unlabelled.csv", mimeType: "text/csv", buffer: Buffer.from(unlabelled)});
    await page.waitForSelector('#dataset-summary strong:has-text("unlabelled.csv")');
    await page.waitForSelector("#run-button:not([disabled])");
    await page.click("#run-button");
    const noLabels = await currentReport();
    assert.equal(noLabels.detection.watermarked.extracted_text, longMessage);
    assert.equal(noLabels.detection.watermarked.payload_ber, 0);
    assert.equal(noLabels.configuration.watermark.repetition, 1);
    assert.equal(noLabels.task.original, null);
    assert.equal(noLabels.task.delta, null);
    assert((await page.locator("#result-section").innerText()).includes("未评价"));
    await page.waitForSelector("#run-button:not([disabled])");

    await page.setViewportSize({width: 390, height: 844});
    await page.evaluate(() => window.scrollTo({top: 0, behavior: "instant"}));
    await noOverflow();
    await page.screenshot({path: path.join(output, "joint-results-mobile.png"), fullPage: true});
    await page.setInputFiles("#csv-file", {name: "invalid.csv", mimeType: "text/csv", buffer: Buffer.from("a,b\n1\n")});
    await page.waitForSelector("#global-error:not([hidden])");
    assert((await page.locator("#global-error").innerText()).includes("列"));
    await noOverflow();
    assert.deepEqual(errors, []);
    const evidence = {
      checked_at: new Date().toISOString(), browser: browser.version(), base_url: base,
      checks: ["sample upload", "editable Chinese UTF-8 message", "extracted message and zero BER", "literal HTML characters escaped", "capacity limit and repetition selection", "long Chinese message", "QIM and paired classification", "browser download", "independent verification",
        "configuration replay reproduces bytes and metrics", "unlabelled file upload and no invented metrics",
        "invalid CSV error", "desktop and mobile overflow", "no uncaught browser errors"],
      run_id: first.id, replay_run_id: replay.id, unlabelled_run_id: noLabels.id,
      artifact_sha256: first.artifact_sha256, message: watermarkMessage, long_message: longMessage, long_message_bytes: noLabels.configuration.watermark.payload_bytes,
      detection: first.detection, classification: first.task, distortion: first.distortion,
      screenshots: ["workspace-desktop.png", "joint-results-desktop.png", "file-verification.png", "joint-results-mobile.png"],
    };
    await fs.writeFile(path.join(output, "browser-acceptance.json"), JSON.stringify(evidence, null, 2) + "\n");
    console.log(JSON.stringify({status: "passed", run_id: first.id, checks: evidence.checks.length, output}));
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
