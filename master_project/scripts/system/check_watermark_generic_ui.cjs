// Historical v0.6 continuous-page UI check. For v0.7 use check_watermark_workflow_ui.cjs.
// Browser acceptance for generic CSV import, task configuration and full-size CoverType.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const base = process.argv[2] || "http://127.0.0.1:8766";
const output = path.resolve(process.argv[3] || "reports/system_maintenance/web_csv_v1");
const forest = process.argv[4];
if (!["127.0.0.1", "localhost"].includes(new URL(base).hostname)) throw new Error("Local service required");

(async () => {
  await fs.mkdir(output, {recursive: true});
  const browser = await chromium.launch({args: ["--no-sandbox", "--disable-dev-shm-usage"]});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1100}, reducedMotion: "reduce"});
    page.setDefaultTimeout(180000);
    const errors = [], checks = [];
    page.on("pageerror", e => errors.push(e.message));
    const report = async () => {
      await page.waitForSelector("#result-section:not([hidden])");
      const href = await page.locator('#result-section a[href$="/report.json"]').getAttribute("href");
      const response = await page.request.get(base + href);
      assert.equal(response.status(), 200);
      const result = await response.json();
      await page.waitForSelector("#run-button:not([disabled])");
      return result;
    };
    const noOverflow = async () => assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.goto(base);
    await page.waitForSelector('#upload-limits:has-text("256 MiB")');
    await page.setInputFiles("#csv-file", {name: "broken.csv", mimeType: "text/csv", buffer: Buffer.from("x,y\n1\n")});
    await page.waitForSelector('#global-error:not([hidden]):has-text("应为 2 列")');
    checks.push("malformed CSV becomes a persisted, understandable import failure");

    const rows = ["row_id,height,slope,flag,target,comment"];
    for (let i = 0; i < 1600; i++) rows.push(`r${i},${2000+i},${i%60},${i%2},${i%60<30 ? "森林甲" : "森林乙"},备注`);
    await page.setInputFiles("#csv-file", {name: "自有中文.csv", mimeType: "text/csv", buffer: Buffer.from(rows.join("\n"))});
    await page.waitForSelector('#dataset-summary strong:has-text("自有中文.csv")');
    await page.waitForSelector("#run-button:not([disabled])");
    assert.equal(await page.inputValue("#label-column"), "target");
    assert.equal(await page.inputValue("#id-column"), "row_id");
    assert.equal(await page.inputValue("#task-type"), "none");
    assert.equal(await page.locator('#column option[value="flag"]').count(), 0);
    assert.equal(await page.locator('#column option[value="target"]').count(), 0);
    checks.push("generic Chinese CSV preview, type inference, label/ID roles and binary protection");
    await page.fill("#message", "自有数据 <b>中文</b>");
    await page.click("#run-button");
    const only = await report();
    assert.equal(only.task.status, "not_requested");
    assert.equal(only.task.prediction_changed_count, null);
    assert.equal(only.detection.watermarked.payload_ber, 0);
    assert.equal(await page.locator(".extracted-message b").count(), 0);
    assert((await page.locator("#result-section").innerText()).includes("本次未配置下游任务"));
    checks.push("watermark-only pipeline extracts literal UTF-8 text and leaves task metrics unmeasured");

    await page.reload();
    await page.waitForSelector(`#dataset-select option[value="${only.dataset.id}"]`, {state: "attached"});
    await page.locator('details:has(#dataset-select) summary').click();
    await page.selectOption("#dataset-select", only.dataset.id);
    await page.click("#load-dataset");
    await page.waitForSelector("#run-button:not([disabled])");
    checks.push("uploaded dataset can be reopened after browser reload");
    await page.selectOption("#task-type", "numeric_ridge_holdout");
    assert.equal(await page.locator('#feature-fields input[value="target"]').count(), 0);
    assert.equal(await page.locator('#feature-fields input[value="row_id"]').count(), 0);
    assert.equal(await page.locator("#feature-fields input:checked").count(), 3);
    await page.click("#clear-features");
    assert(await page.locator("#run-button").isDisabled());
    await page.click("#select-features");
    await page.waitForSelector("#run-button:not([disabled])");
    await page.locator('details:has(#protected-fields) summary').click();
    await page.locator('#protected-fields input[value="height"]').check();
    assert.equal(await page.locator('#column option[value="height"]').count(), 0);
    await page.locator('#protected-fields input[value="height"]').uncheck();
    await page.selectOption("#column", "height");
    await page.waitForSelector("#run-button:not([disabled])");
    await page.fill("#message", "分类对照测试");
    await page.click("#run-button");
    const classified = await report();
    assert(classified.task.original && classified.task.watermarked);
    assert.equal(classified.task.training_rows + classified.task.evaluation_rows, 1600);
    assert.equal(classified.task.split.group_overlap, 0);
    assert.equal(classified.distortion.integer_preserved, true);
    checks.push("configurable features/protected columns and clean-trained paired holdout classification");
    await page.click('[data-view="history"]');
    await page.locator(`[data-replay="${classified.id}"]`).click();
    await page.waitForSelector(`#result-section:not([hidden]) a[href$="/report.json"]:not([href*="${classified.id}"])`);
    const replay = await report();
    assert.equal(replay.artifact_sha256, classified.artifact_sha256);
    assert.deepEqual(replay.task, classified.task);
    checks.push("configuration replay reuses model, key and held-out rows exactly");
    await page.evaluate(() => scrollTo({top: 0, behavior: "instant"}));
    await page.screenshot({path: path.join(output, "generic-classification-desktop.png"), fullPage: true});

    let full = null;
    if (forest) {
      await page.selectOption("#csv-preset", "forest");
      assert.equal(await page.inputValue("#csv-header"), "no");
      const started = Date.now();
      await page.setInputFiles("#csv-file", path.resolve(forest));
      await page.waitForSelector('#dataset-summary:has-text("581,012")');
      await page.waitForSelector("#run-button:not([disabled])");
      assert.equal(await page.inputValue("#label-column"), "Cover_Type");
      await page.selectOption("#task-type", "numeric_ridge_holdout");
      await page.waitForSelector("#run-button:not([disabled])");
      assert.equal(await page.locator("#feature-fields input:checked").count(), 54);
      await page.selectOption("#column", "Elevation");
      await page.fill("#strength", "2");
      await page.fill("#message", "森林覆盖率数据所有权验证");
      await page.waitForSelector("#run-button:not([disabled])");
      await page.click("#run-button");
      full = await report();
      assert.equal(full.dataset.rows, 581012);
      assert.equal(full.dataset.columns.length, 55);
      assert.equal(full.model.classes.length, 7);
      assert.equal(full.detection.watermarked.payload_ber, 0);
      assert.equal(full.detection.watermarked.extracted_text, "森林覆盖率数据所有权验证");
      assert(full.distortion.integer_preserved && full.distortion.protected_columns_unchanged);
      assert.equal(full.task.evaluation_rows + full.task.training_rows, 581012);
      assert.equal(full.task.original.auroc, null);
      await fs.writeFile(path.join(output, "forest-report.json"), JSON.stringify(full, null, 2) + "\n");
      console.log(JSON.stringify({forest_run: full.id, bytes: full.dataset.source_bytes, rows: full.dataset.rows,
        wall_seconds: (Date.now()-started)/1000, backend_timings: full.timings, ber: full.detection.watermarked.payload_ber}));
      checks.push("complete 71.69 MiB / 581,012-row CoverType import, integer QIM and 7-class evaluation");
      await page.evaluate(() => scrollTo({top: 0, behavior: "instant"}));
      await page.screenshot({path: path.join(output, "forest-results-desktop.png"), fullPage: true});
      const downloaded = "/tmp/datamark-forest-watermarked-acceptance.csv";
      const [download] = await Promise.all([page.waitForEvent("download"), page.locator('#result-section a[href$="/watermarked.csv"]').click()]);
      await download.saveAs(downloaded);
      await page.click('[data-view="verify"]');
      await page.waitForSelector(`#verify-run option[value="${full.id}"]`, {state: "attached"});
      await page.selectOption("#verify-run", full.id);
      await page.setInputFiles("#verify-file", downloaded);
      await page.click("#verify-button");
      await page.waitForSelector("#verify-result .extracted-message");
      assert.equal(await page.locator("#verify-result .extracted-message").textContent(), "森林覆盖率数据所有权验证");
      assert((await page.locator("#verify-result").innerText()).includes("字节完全一致"));
      checks.push("large exported CSV downloads and independently reuploads for exact extraction");
      await page.click('[data-view="workspace"]');
    }
    await page.setViewportSize({width: 390, height: 844});
    await page.evaluate(() => scrollTo({top: 0, behavior: "instant"}));
    await noOverflow();
    await page.screenshot({path: path.join(output, "generic-mobile.png"), fullPage: true});
    assert.deepEqual(errors, []);
    checks.push("responsive layout and no uncaught JavaScript errors");
    await fs.writeFile(path.join(output, "browser-acceptance.json"), JSON.stringify({
      checked_at: new Date().toISOString(), browser: browser.version(), base, checks,
      watermark_only_run: only.id, classification_run: classified.id, replay_run: replay.id,
      forest_run: full?.id, forest_source: "Existing repository UCI CoverType source; not the user's unprovided local file",
    }, null, 2) + "\n");
    console.log(JSON.stringify({status: "passed", checks: checks.length, output}));
  } finally {await browser.close();}
})().catch(e => {console.error(e); process.exitCode=1;});
