import assert from "node:assert/strict";
import test from "node:test";
import backend from "../api/backend.mjs";

const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+iM1sAAAAASUVORK5CYII=";
const report = {
  study: { region: "chest", view: "frontal" },
  findings: [],
  impression: "Example interpretation.",
  recommendations: [],
  limitations: [],
};

function request(operation, input) {
  const url = new URL("https://portfolio.example/api/backend");
  url.searchParams.set("operation", operation);
  return input ? new Request(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", Origin: url.origin, "x-vercel-ip-country": "TR" },
    body: JSON.stringify(input),
  }) : new Request(url, { headers: { "x-vercel-ip-country": "TR" } });
}

test("production serves config, analysis and follow-up with no shared sessions", async (t) => {
  const settings = { VERCEL_ENV: "production", GEMINI_API_KEY: "test-only", NVIDIA_API_KEY: undefined, GROQ_API_KEY: undefined };
  for (const [name, value] of Object.entries(settings)) {
    const previous = process.env[name];
    t.after(() => {
      if (previous === undefined) delete process.env[name];
      else process.env[name] = previous;
    });
    if (value === undefined) delete process.env[name];
    else process.env[name] = value;
  }
  const fetch = t.mock.method(globalThis, "fetch", async (_url, options) => {
    const payload = JSON.parse(options.body);
    const text = payload.generationConfig.responseFormat ? JSON.stringify(report) : "Example follow-up.";
    return Response.json({ candidates: [{ finishReason: "STOP", content: { parts: [{ text }] } }] });
  });
  const config = await backend.fetch(request("config"));
  assert.equal(config.status, 200);
  assert.equal(config.headers.get("Cache-Control"), "no-store");
  const configText = await config.text();
  assert.equal(JSON.parse(configText).ready, true);
  assert.doesNotMatch(configText, /test-only/);

  const input = { session_id: "case-1", image_data_url: image };
  const analysis = await backend.fetch(request("analyze", input));
  assert.match(analysis.headers.get("Content-Type"), /text\/event-stream/);
  assert.match(await analysis.text(), /event: report[\s\S]*Example interpretation\.[\s\S]*"status":"completed"/);
  const answer = await backend.fetch(request("ask", { ...input, report, question: "What do you see?" }));
  assert.match(await answer.text(), /event: token[\s\S]*Example follow-up\.[\s\S]*"status":"completed"/);
  assert.equal(fetch.mock.callCount(), 2);

  assert.equal((await backend.fetch(request("sessions"))).status, 404);
  assert.equal((await backend.fetch(request("config", input))).status, 405);
  assert.equal((await backend.fetch(request("analyze"))).status, 405);
});
