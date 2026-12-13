const MAX_STREAM_CHARS = 1_500_000;
const TOOL_NAMES = {
  retrieval: "Modal · MedSigLIP retrieval",
  anomaly_detection: "Modal · AnomalyCLIP",
};

export function modalToolsConfigured(env) {
  return Boolean(env.XCORTEX_MODAL_TOOLS_URL && env.XCORTEX_MODAL_PROXY_KEY && env.XCORTEX_MODAL_PROXY_SECRET);
}

export async function collectModalEvidence(image, env, fetchImpl, onStage, signal) {
  const endpoint = new URL(env.XCORTEX_MODAL_TOOLS_URL);
  if (endpoint.protocol !== "https:") throw new Error("Modal requires HTTPS.");
  const response = await fetchImpl(endpoint.href, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Modal-Key": env.XCORTEX_MODAL_PROXY_KEY,
      "Modal-Secret": env.XCORTEX_MODAL_PROXY_SECRET,
    },
    body: JSON.stringify({ image_data_url: image }),
    redirect: "error",
    signal: AbortSignal.any([signal, AbortSignal.timeout(130_000)]),
  });
  if (!response.ok || !response.body || !response.headers.get("content-type")?.startsWith("application/x-ndjson")) {
    await response.body?.cancel();
    throw new Error("Modal did not return evidence.");
  }

  let pending = "";
  let size = 0;
  let evidence;
  const states = new Map();
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  function consume(line) {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.event === "stage" && Object.hasOwn(TOOL_NAMES, event.step) && ["running", "done", "failed"].includes(event.status)) {
      states.set(event.step, event.status);
      const count = Number.isInteger(event.count) && event.count >= 0 && event.count <= 2 ? event.count : undefined;
      onStage({ step: event.step, label: TOOL_NAMES[event.step], status: event.status, count });
    } else if (event.event === "evidence") {
      if (!Array.isArray(event.images) || event.images.length > 3) throw new Error("Invalid Modal evidence.");
      evidence = event.images.map(({ kind, image_data_url }) => {
        if (!["reference", "anomaly_map"].includes(kind) || typeof image_data_url !== "string"
            || image_data_url.length > 450_000 || !/^data:image\/jpeg;base64,[A-Za-z0-9+/]+={0,2}$/.test(image_data_url)) {
          throw new Error("Invalid Modal image.");
        }
        return { kind, image_data_url };
      });
    }
  }

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.length;
      if (size > MAX_STREAM_CHARS) throw new Error("Modal evidence is too large.");
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) consume(line);
    }
    consume(pending);
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  if (!evidence || Object.keys(TOOL_NAMES).some(step => !["done", "failed"].includes(states.get(step)))) {
    throw new Error("Modal evidence stream ended early.");
  }
  onStage({ step: "modal", label: "Modal · GPU tool request", status: "done" });
  return evidence;
}
