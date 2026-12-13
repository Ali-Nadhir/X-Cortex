import test from "node:test";
import assert from "node:assert/strict";
import { generateAnalysis, generateFollowup, publicConfig, handleAPIRequest, validateReport } from "./demo-gateway.mjs";

const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+iM1sAAAAASUVORK5CYII=";
const input = { session_id: "case-1", image_data_url: image, history: "Educational image review" };
const report = { study: { region: "chest", view: "frontal" }, findings: [{ structure: "Lungs", observation: "Limited evaluation." }], impression: "An educational interpretation.", recommendations: [], limitations: ["A single image."] };
const gemini = value => Response.json({ candidates: [{ finishReason: "STOP", content: { parts: [{ text: typeof value === "string" ? value : JSON.stringify(value) }] } }] });
const nvidia = value => Response.json({ choices: [{ finish_reason: "stop", message: { content: typeof value === "string" ? value : JSON.stringify(value) } }] });

test("one Modal request stages both tools and supplies original plus unnamed evidence to the model", async () => {
  const options = {
    XCORTEX_MODAL_TOOLS_URL: "https://tools.example/",
    XCORTEX_MODAL_PROXY_KEY: "proxy-fixture",
    XCORTEX_MODAL_PROXY_SECRET: "secret-fixture",
    GEMINI_API_KEY: "model-fixture",
  };
  const jpeg = "data:image/jpeg;base64,AAAA";
  const events = [
    { event: "accepted" },
    { event: "stage", step: "retrieval", status: "running" },
    { event: "stage", step: "retrieval", status: "done", count: 1 },
    { event: "stage", step: "anomaly_detection", status: "running" },
    { event: "stage", step: "anomaly_detection", status: "done", count: 1 },
    { event: "evidence", images: [
      { kind: "reference", image_data_url: jpeg },
      { kind: "anomaly_map", image_data_url: jpeg, score: 0.90, label: "fixture label" },
    ] },
  ];
  const received = [];
  const call = async (url, request) => {
    received.push(url);
    if (url === options.XCORTEX_MODAL_TOOLS_URL) {
      assert.equal(request.headers["Modal-Key"], options.XCORTEX_MODAL_PROXY_KEY);
      assert.equal(JSON.parse(request.body).image_data_url, image);
      const content = events.map(event => JSON.stringify(event)).join("\n");
      return new Response(content, { headers: { "Content-Type": "application/x-ndjson" } });
    }
    assert.equal(new URL(url).hostname, "generativelanguage.googleapis.com");
    const parts = JSON.parse(request.body).contents[0].parts;
    if (received.length === 2) {
      assert.equal(parts[0].inlineData.mimeType, "image/png");
      assert.equal(parts[1].inlineData.mimeType, "image/jpeg");
      assert.equal(parts[2].inlineData.mimeType, "image/jpeg");
      assert.match(parts[3].text, /unnamed detector heatmap/);
      assert.doesNotMatch(parts[3].text, /fixture label|0\.90/);
      return gemini(report);
    }
    assert.equal(parts.length, 2);
    return gemini("Follow-up.");
  };
  const send = (operation, payload) => handleAPIRequest(new Request(`https://demo.example/api/${operation}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  }), options, operation, call);
  const stream = await (await send("analyze", input)).text();
  assert.match(stream, /Modal · MedSigLIP retrieval[\s\S]*Modal · AnomalyCLIP[\s\S]*Model response[\s\S]*event: report/);
  assert.match(stream, /Report ready/);
  assert.doesNotMatch(stream, /secret-fixture|fixture label|data:image\/jpeg/);
  assert.match(await (await send("ask", { ...input, question: "Discuss this image." })).text(), /Follow-up\./);
  assert.equal(received.length, 3);
  assert.equal(received.filter(url => url === options.XCORTEX_MODAL_TOOLS_URL).length, 1);
});

test("an interrupted Modal stream never produces a report", async () => {
  const env = {
    XCORTEX_MODAL_TOOLS_URL: "https://tools.example/",
    XCORTEX_MODAL_PROXY_KEY: "fixture",
    XCORTEX_MODAL_PROXY_SECRET: "fixture",
    GEMINI_API_KEY: "fixture",
  };
  const incoming = new Request("https://demo.example/api/analyze", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input),
  });
  let calls = 0;
  const response = await handleAPIRequest(incoming, env, "analyze", async () => {
    calls++;
    return new Response('{"event":"stage","step":"retrieval","status":"running"}\n', {
      headers: { "Content-Type": "application/x-ndjson" },
    });
  });
  const stream = await response.text();
  assert.match(stream, /event: error[\s\S]*"status":"failed"/);
  assert.doesNotMatch(stream, /event: report/);
  assert.equal(calls, 1);
});

test("analysis sends the actual image and schema, validates report, and reports provider", async () => {
  let calls = 0;
  const result = await generateAnalysis(input, { GEMINI_API_KEY: "secret" }, async (url, options) => {
    calls++;
    assert.match(url, /gemini-3\.1-flash-lite:generateContent$/);
    const body = JSON.parse(options.body);
    assert.equal(body.contents[0].parts[0].inlineData.data, image.split(",")[1]);
    assert.equal(body.generationConfig.responseFormat.text.schema.type, "object");
    return gemini(report);
  });
  assert.equal(calls, 1);
  assert.equal(result.provider, "Gemini");
  assert.equal(result.report.triage_summary, null);
  assert.deepEqual(result.report.findings[0].evidence_ids, ["Q0"]);
  assert.deepEqual(result.report.findings[0].measurements, []);
  assert.deepEqual(result.evidence, []);
  assert.deepEqual(result.report.limitations, report.limitations);
});

test("quota unavailability makes exactly one NVIDIA backup call", async () => {
  const urls = [];
  const result = await generateAnalysis(input, { GEMINI_API_KEY: "secret1", NVIDIA_API_KEY: "secret2" }, async (url, options) => {
    urls.push(url);
    if (urls.length === 1) return new Response("quota exhausted", { status: 429 });
    assert.match(options.headers.Authorization, /^Bearer /);
    assert.equal(JSON.parse(options.body).messages[1].content[1].image_url.url, image);
    assert.equal(JSON.parse(options.body).chat_template_kwargs.enable_thinking, false);
    return nvidia(report);
  });
  assert.equal(urls.length, 2);
  assert.equal(result.provider, "NVIDIA NIM");
});

test("invalid completed JSON is not repaired or sent to a second model", async () => {
  let calls = 0;
  await assert.rejects(generateAnalysis(input, { GEMINI_API_KEY: "secret", NVIDIA_API_KEY: "secret" }, async () => { calls++; return gemini('{"study":'); }), /complete structured report/);
  assert.equal(calls, 1);
});

test("a truncated provider output is not accepted or retried", async () => {
  let calls = 0;
  await assert.rejects(generateAnalysis(input, { GEMINI_API_KEY: "secret", NVIDIA_API_KEY: "secret" }, async () => {
    calls++;
    return Response.json({ candidates: [{ finishReason: "MAX_TOKENS", content: { parts: [{ text: JSON.stringify(report) }] } }] });
  }), /did not complete/);
  assert.equal(calls, 1);
});

test("nontransient provider errors do not trigger fallback", async () => {
  let calls = 0;
  await assert.rejects(generateAnalysis(input, { GEMINI_API_KEY: "secret", NVIDIA_API_KEY: "secret" }, async () => { calls++; return new Response("bad request", { status: 400 }); }), /HTTP 400/);
  assert.equal(calls, 1);
});

test("invalid image and long context are rejected before any provider call", async () => {
  let calls = 0;
  const fetcher = async () => { calls++; return gemini(report); };
  await assert.rejects(generateAnalysis({ ...input, image_data_url: "data:image/png;base64,AAAA" }, { GEMINI_API_KEY: "secret" }, fetcher), /does not match/);
  await assert.rejects(generateAnalysis({ ...input, history: "a".repeat(8001) }, { GEMINI_API_KEY: "secret" }, fetcher), /8000/);
  assert.equal(calls, 0);
});

test("report validation rejects wrong shapes and oversized findings", () => {
  assert.throws(() => validateReport(JSON.stringify({ ...report, impression: null })), /invalid impression/);
  assert.throws(() => validateReport(JSON.stringify({ ...report, findings: Array(7).fill(report.findings[0]) })), /invalid findings/);
});

test("public config contains no API secrets and reports missing configuration", () => {
  assert.equal(publicConfig({}).ready, false);
  const config = publicConfig({ GEMINI_API_KEY: "never-leak-this", NVIDIA_API_KEY: "or-this" });
  assert.equal(config.ready, true);
  assert.equal(config.mode, "portfolio");
  assert.equal(config.providers.length, 2);
  assert.doesNotMatch(JSON.stringify(config), /never-leak-this|or-this/);
});

test("follow-up re-sends the image and prior context, with actual provider", async () => {
  const result = await generateFollowup({ ...input, question: "What is visible?", report, prior_turns: [{ role: "user", content: "A previous question" }] }, { NVIDIA_API_KEY: "secret" }, async (_url, options) => {
    const body = JSON.parse(options.body);
    assert.match(body.messages[1].content[0].text, /A previous question/);
    assert.equal(body.messages[1].content[1].image_url.url, image);
    return nvidia("The image remains limited.");
  });
  assert.equal(result.provider, "NVIDIA NIM");
  assert.equal(result.text, "The image remains limited.");
});

test("SSE emits start/provider/report/completed only after valid completion", async () => {
  const request = new Request("https://demo.test/api/analyze", { method: "POST", headers: { "Content-Type": "application/json", Origin: "https://demo.test" }, body: JSON.stringify(input) });
  const response = await handleAPIRequest(request, { GEMINI_API_KEY: "secret" }, "analyze", async () => gemini(report));
  const raw = await response.text();
  assert.match(response.headers.get("content-type"), /text\/event-stream/);
  assert.match(raw, /event: start/);
  assert.match(raw, /event: provider/);
  assert.match(raw, /event: report/);
  assert.match(raw, /"status":"completed"/);
});

test("upstream failure emits error and failed completion without a fabricated report", async () => {
  const request = new Request("https://demo.test/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input) });
  const response = await handleAPIRequest(request, {}, "analyze");
  const raw = await response.text();
  assert.match(raw, /event: error/);
  assert.match(raw, /"status":"failed"/);
  assert.doesNotMatch(raw, /event: report/);
});

test("cross-origin and oversized HTTP requests are rejected", async () => {
  const request = new Request("https://demo.test/api/analyze", { method: "POST", headers: { "Content-Type": "application/json", Origin: "https://evil.test" }, body: JSON.stringify(input) });
  assert.equal((await handleAPIRequest(request, {}, "analyze")).status, 403);
  const large = new Request("https://demo.test/api/analyze", { method: "POST", headers: { "Content-Type": "application/json", "Content-Length": "3000000" }, body: "{}" });
  assert.equal((await handleAPIRequest(large, {}, "analyze")).status, 413);
});

const router = { XCORTEX_ROUTER_URL: "https://router.example/v1/", FREELLM_API_KEY: "router-secret" };
const direct = { GEMINI_API_KEY: "google-secret", NVIDIA_API_KEY: "nim-secret" };
const modal = {
  XCORTEX_MODAL_TOOLS_URL: "https://tools.example/", XCORTEX_MODAL_PROXY_KEY: "proxy-secret",
  XCORTEX_MODAL_PROXY_SECRET: "tools-secret",
};
const google = "gemini-3.1-flash-lite";
const qwen = "qwen/qwen3.8-27b";
function completion(model, content = JSON.stringify(report), finish_reason = "stop") {
  const headers = { "X-Routed-Via": (model === google ? "google/" : "groq/") + model };
  return Response.json({ model, choices: [{ finish_reason, message: { content, reasoning: "private-thought" } }] }, { headers });
}
function post(env, call, { operation = "analyze", payload = input, country, signal } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (country) headers["x-vercel-ip-country"] = country;
  return handleAPIRequest(new Request("https://demo.example/api/" + operation, {
    method: "POST", headers, body: JSON.stringify(payload), signal,
  }), env, operation, call);
}

test("router-only analysis and follow-up use the curated chain and preserve the server contract", async () => {
  const env = { ...router, XCORTEX_ROUTER_URL: "https://router.example/v1/chat/completions/" };
  const requests = [];
  const call = async (url, options) => {
    const body = JSON.parse(options.body);
    requests.push({ url, options, body });
    return completion(qwen, requests.length === 1 ? JSON.stringify(report) : "Answer.");
  };
  assert.equal(publicConfig(env).ready, true);
  const stream = await (await post(env, call, { payload: {
    ...input, model: "untrusted", XCORTEX_ROUTER_URL: "https://untrusted.example", evidence: [input],
  } })).text();
  const followup = await (await post({ ...env, ...modal }, call, { operation: "ask", payload: {
    ...input, report, question: "What changed?", prior_turns: [{ role: "user", content: "Previous question" }],
  } })).text();
  assert.match(stream, /event: report[\s\S]*"status":"completed"/);
  assert.match(stream, /"provider":"Groq","model":"qwen\/qwen3.8-27b"/);
  assert.match(followup, /event: token[\s\S]*Answer\.[\s\S]*"status":"completed"/);
  assert.doesNotMatch(stream + followup + JSON.stringify(publicConfig(env)), /-secret|router\.example|private-thought|X-Routed/);
  assert.equal(requests.length, 2);
  for (const { url, body, options } of requests) {
    assert.equal(url, "https://router.example/v1/chat/completions");
    assert.equal(options.redirect, "error");
    assert.equal(options.headers.Authorization, "Bearer router-secret");
    assert.equal(options.headers["X-FreeLLM-Cache"], "off");
    assert.equal(options.headers["X-FreeLLM-Compress"], "off");
    assert.equal(body.stream, false);
    assert.equal(body.model, "auto:vision");
    assert.deepEqual(body.messages[1].content.slice(1), [{ type: "image_url", image_url: { url: image } }]);
  }
  assert.equal(requests[0].body.response_format.json_schema.strict, true);
  assert.equal(requests[0].body.response_format.json_schema.schema.properties.findings.type, "array");
  assert.equal(requests[1].body.response_format, undefined);
  assert.match(requests[1].body.messages[1].content[0].text, /educational interpretation[\s\S]*Previous question[\s\S]*What changed/);
});

const evidence = ["AAAA", "BBBB", "CCCC"].map((data, i) => ({
  kind: i === 2 ? "anomaly_map" : "reference", image_data_url: "data:image/jpeg;base64," + data,
}));
function toolStream() {
  return new Response([
    { event: "stage", step: "retrieval", status: "done", count: 2 },
    { event: "stage", step: "anomaly_detection", status: "done", count: 1 },
    { event: "evidence", images: evidence },
  ].map(x => JSON.stringify(x)).join("\n"), { headers: { "Content-Type": "application/x-ndjson" } });
}

for (const offline of [false, true]) {
  test("four images pin Google and preserve order " + (offline ? "on 503 failover" : "with router alone"), async () => {
    const calls = [];
    const stream = await (await post({ ...router, ...modal, ...(offline ? direct : {}) }, async (url, options) => {
      calls.push({ url, body: JSON.parse(options.body) });
      if (url === modal.XCORTEX_MODAL_TOOLS_URL) return toolStream();
      if (calls.length === 2) return offline ? new Response("router-secret", { status: 503 }) : completion(google);
      return nvidia(report);
    })).text();
    assert.match(stream, /event: report[\s\S]*"status":"completed"/);
    assert.doesNotMatch(stream, /-secret|data:image/);
    assert.equal(calls.length, offline ? 3 : 2);
    assert.equal(calls[1].body.model, "google:" + google);
    if (offline) assert.match(calls[2].url, /^https:\/\/integrate.api.nvidia.com/);
    for (const { body } of calls.slice(1)) {
      assert.deepEqual(body.messages[1].content.slice(1).map(part => part.image_url.url),
        [image, ...evidence.map(x => x.image_data_url)]);
    }
  });
}

test("quota failure skips the shared Google account and hides router errors", async () => {
  const calls = [];
  const stream = await (await post({ ...router, ...direct }, async url => {
    calls.push(url);
    return new Response("private quota details router-secret", { status: 429 });
  })).text();
  assert.equal(calls.length, 2);
  assert.match(calls[1], /nvidia/);
  assert.match(stream, /"status":"failed"/);
  assert.doesNotMatch(stream, /private quota|-secret|event: report/);
});

test("router timeout cancels its fetch, then tries each available direct provider once", async () => {
  const calls = [];
  const result = await generateAnalysis(input, { ...router, ...direct, XCORTEX_ROUTER_TIMEOUT_MS: "5" }, async (url, opts) => {
    calls.push(new URL(url).hostname);
    if (calls.length === 1) {
      await new Promise((_, reject) => {
        const timer = setTimeout(reject, 1000);
        opts.signal.addEventListener("abort", () => { clearTimeout(timer); reject(opts.signal.reason); });
      });
    }
    if (calls.length === 2) throw new TypeError("network");
    return gemini(report);
  });
  assert.deepEqual(calls, ["router.example", "integrate.api.nvidia.com", "generativelanguage.googleapis.com"]);
  assert.equal(result.provider, "Gemini");
});

test("cancelling the SSE reader aborts generation without a backup call", async () => {
  const signals = [];
  const response = await post({ ...router, ...direct }, (_, options) => {
    signals.push(options.signal);
    return new Promise((_, reject) => options.signal.addEventListener("abort", () => reject(options.signal.reason)));
  });
  await response.body.cancel();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(signals.length, 1);
  assert.equal(signals[0].aborted, true);
});

test("router rejects incompatible, truncated, malformed and unverified answers without retries", async () => {
  for (const reply of [completion(qwen, "{}"), completion(qwen, JSON.stringify(report), "length"),
    completion("unknown"), completion(google, "incomplete"), new Response("private", { status: 400 })]) {
    let count = 0;
    await assert.rejects(generateAnalysis(input, { ...router, ...direct }, async () => { count++; return reply; }));
    assert.equal(count, 1);
  }
});

test("a mixed-chain response cannot masquerade as the pinned four-image provider", async () => {
  const stream = await (await post({ ...router, ...modal, ...direct }, async url => {
    if (url === modal.XCORTEX_MODAL_TOOLS_URL) return toolStream();
    if (url.includes("router.example")) return completion(qwen);
    return nvidia(report);
  })).text();
  assert.match(stream, /"status":"failed"/);
  assert.doesNotMatch(stream, /event: report/);
});

test("disconnect during upload stops the request before any tool or provider runs", async () => {
  const disconnect = new AbortController();
  let calls = 0;
  const request = new Request("https://demo.example/api/analyze", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: new ReadableStream(), duplex: "half", signal: disconnect.signal,
  });
  const response = handleAPIRequest(request, { ...router, ...modal }, "analyze", async () => { calls++; });
  disconnect.abort();
  assert.equal((await response).status, 408);
  assert.equal(calls, 0);
});

test("ineligible regions cannot reach Google through either path, even on fallback", async () => {
  const env = { ...router, GEMINI_API_KEY: "fixture" };
  for (const country of ["GB", "DE", "IS", "CH"]) {
    const calls = [];
    const stream = await (await post(env, async (_, options) => {
      calls.push(JSON.parse(options.body).model);
      return new Response("", { status: 503 });
    }, { country })).text();
    assert.deepEqual(calls, ["groq:" + qwen]);
    assert.match(stream, /"status":"failed"/);
  }
  const calls = [];
  const stream = await (await post({ ...env, ...modal }, async url => {
    calls.push(url);
    return toolStream();
  }, { country: "DE" })).text();
  assert.deepEqual(calls, [modal.XCORTEX_MODAL_TOOLS_URL]);
  assert.match(stream, /"status":"failed"/);
});

test("long prompts avoid the mixed chain, unsafe endpoints and unapproved models are skipped", async () => {
  const result = await generateAnalysis({ ...input, history: "x".repeat(8000) }, router, async (_, opts) => {
    assert.equal(JSON.parse(opts.body).model, "google:" + google);
    return completion(google);
  });
  assert.equal(result.provider, "Gemini");
  for (const url of ["http://router.example/v1", "https://user@router.example/v1", "https://router.example/v1?secret"]) {
    assert.equal(publicConfig({ ...router, XCORTEX_ROUTER_URL: url }).ready, false);
  }
  const local = { ...router, XCORTEX_ROUTER_URL: "http://127.0.0.1:3001/v1" };
  assert.equal(publicConfig(local).ready, true);
  assert.equal(publicConfig({ ...local, VERCEL_ENV: "production" }).ready, false);
  assert.equal(publicConfig({ ...router, XCORTEX_ROUTER_MODEL: "auto:fast" }).ready, false);
});

const embedded = {
  ...router, ...direct, VERCEL_ENV: "preview", GROQ_API_KEY: "groq-secret",
  GEMINI_MODEL: "unexpected", NVIDIA_MODEL: "unexpected",
};

test("DeepSeek requests evidence at most once and follow-ups never launch a GPU", async () => {
  const env = { ...embedded, ...modal, DEEPSEEK_API_KEY: "demo-secret" };
  const calls = [];
  const model = "deepseek-v4.1-flash";
  const send = async (url, options) => {
    const body = JSON.parse(options.body);
    calls.push({ url, body });
    if (url === modal.XCORTEX_MODAL_TOOLS_URL) return toolStream();
    if (calls.length === 1) return Response.json({ model, choices: [{
      finish_reason: "tool_calls", message: { tool_calls: [
        { type: "function", function: { name: "get_chest_evidence", arguments: "{}" } },
      ] },
    }] });
    return completion(model, calls.length === 3 ? JSON.stringify(report) : "Answer.");
  };
  const analysis = await (await post(env, send)).text();
  const answer = await (await post(env, send, {
    operation: "ask", payload: { ...input, report, question: "What do you see?" },
  })).text();
  assert.match(analysis, /"step":"selection"[\s\S]*"step":"modal"[\s\S]*event: report[\s\S]*"status":"completed"/);
  assert.match(answer, /Answer\.[\s\S]*"status":"completed"/);
  assert.equal(calls.length, 4);
  assert.equal(calls[0].url, "https://api.tokenrouter.com/v1/chat/completions");
  assert.equal(calls[0].body.model, "deepseek/deepseek-v4.1-flash-1017-free");
  assert.equal(calls[0].body.tools.length, 1);
  assert.equal(calls[1].body.image_data_url, image);
  assert.equal(calls[2].body.tools, undefined);
  assert.equal(calls[2].body.messages[1].content.length, 5);
  assert.equal(calls[3].body.tools, undefined);
  assert.doesNotMatch(analysis + answer, /-secret|private-thought/);
  const directAnswer = await (await post(env, async () => completion(model))).text();
  assert.match(directAnswer, /"status":"completed"/);
  assert.doesNotMatch(directAnswer, /"step":"modal"/);
});

test("Vercel uses only built-in routes even with external router settings", async () => {
  const calls = [];
  const send = async (url, options) => {
    calls.push({ url, options, body: JSON.parse(options.body) });
    return completion(qwen, calls.length === 1 ? JSON.stringify(report) : "A follow-up.");
  };
  const analysis = await (await post(embedded, send, { country: "TR" })).text();
  const answer = await (await post(embedded, send, {
    country: "TR", operation: "ask", payload: { ...input, report, question: "Describe it." },
  })).text();
  assert.match(analysis, /event: report[\s\S]*"status":"completed"/);
  assert.match(answer, /A follow-up\.[\s\S]*"status":"completed"/);
  assert.equal(calls.length, 2);
  for (const { url, body, options } of calls) {
    assert.equal(url, "https://api.groq.com/openai/v1/chat/completions");
    assert.equal(options.headers.Authorization, "Bearer groq-secret");
    assert.equal(options.headers["X-FreeLLM-Cache"], undefined);
    assert.equal(body.model, qwen);
    assert.equal(body.messages[1].content[1].image_url.url, image);
  }
  assert.equal(calls[0].body.response_format.json_schema.strict, true);
  assert.equal(calls[1].body.response_format, undefined);
  assert.doesNotMatch(analysis + answer + JSON.stringify(publicConfig(embedded)), /-secret|FreeLLMAPI|unexpected/);
});

test("Vercel sends four ordered images directly and reuses evidence if Google fails", async () => {
  const calls = [];
  const stream = await (await post({ ...embedded, ...modal }, async (url, options) => {
    calls.push({ url, body: JSON.parse(options.body) });
    if (url === modal.XCORTEX_MODAL_TOOLS_URL) return toolStream();
    if (calls.length === 2) return new Response(null, { status: 503 });
    return nvidia(report);
  }, { country: "TR" })).text();
  assert.match(stream, /"status":"completed"/);
  assert.deepEqual(calls.map(({ url }) => new URL(url).hostname),
    ["tools.example", "generativelanguage.googleapis.com", "integrate.api.nvidia.com"]);
  assert.ok(calls[1].url.includes(google));
  const ordered = [image, ...evidence.map(x => x.image_data_url)];
  assert.deepEqual(calls[1].body.contents[0].parts.slice(0, -1).map(p => p.inlineData.data), ordered.map(s => s.split(",")[1]));
  assert.deepEqual(calls[2].body.messages[1].content.slice(1).map(p => p.image_url.url), ordered);
});

test("hosted deployments skip Google for unknown or restricted countries", async () => {
  for (const country of [undefined, "GB", "DE", "CH"]) {
    const calls = [];
    const stream = await (await post({ ...embedded, GROQ_API_KEY: undefined }, async url => {
      calls.push(new URL(url).hostname);
      return nvidia(report);
    }, { country })).text();
    assert.match(stream, /"status":"completed"/);
    assert.deepEqual(calls, ["integrate.api.nvidia.com"]);
  }
});

test("a warm instance skips a rate-limited provider until Retry-After expires", async t => {
  const now = Date.now();
  let elapsed = 0;
  t.mock.method(Date, "now", () => now + elapsed);
  const calls = [];
  const send = async url => {
    calls.push(new URL(url).hostname);
    if (calls.length === 1) return new Response(null, { status: 429, headers: { "Retry-After": "10" } });
    return url.includes("groq.com") ? completion(qwen) : gemini(report);
  };
  for (elapsed of [0, 5000, 11000]) {
    assert.match(await (await post(embedded, send, { country: "TR" })).text(), /"status":"completed"/);
  }
  assert.deepEqual(calls, ["api.groq.com", "generativelanguage.googleapis.com", "generativelanguage.googleapis.com", "api.groq.com"]);
});
