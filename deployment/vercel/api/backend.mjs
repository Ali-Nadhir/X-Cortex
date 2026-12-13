import { handleAPIRequest, publicConfig } from "../lib/demo-gateway.mjs";

// Short-lived counters per warm function. Keep public demo traffic bounded
// without saving images, conversations or visitor records in a database.
const visitors = new Map();
let windowEnd = 0;
let analyses = 0;
function allowRequest(request, operation) {
  const now = Date.now();
  if (now >= windowEnd) {
    visitors.clear();
    analyses = 0;
    windowEnd = now + 60_000;
  }
  const address = request.headers.get("x-real-ip") || "unknown";
  const usage = visitors.get(address) || { analyze: 0, ask: 0 };
  if (operation === "analyze" && (analyses >= 8 || usage.analyze >= 3)) return false;
  if (operation === "ask" && usage.ask >= 12) return false;
  if (visitors.size >= 500 && !visitors.has(address)) return false;
  if (operation === "analyze") analyses++;
  usage[operation]++;
  visitors.set(address, usage);
  return true;
}

export default {
  fetch(request) {
    const operation = new URL(request.url).searchParams.get("operation");
    if (operation === "config") {
      if (request.method !== "GET") {
        return new Response(null, { status: 405, headers: { Allow: "GET" } });
      }
      return Response.json(publicConfig(process.env, request), {
        headers: { "Cache-Control": "no-store" },
      });
    }
    if (operation === "analyze" || operation === "ask") {
      if (request.method === "POST" && process.env.VERCEL_ENV === "production" && !allowRequest(request, operation)) {
        return Response.json({ error: "Please wait a minute before trying again." }, {
          status: 429, headers: { "Retry-After": "60", "Cache-Control": "no-store" },
        });
      }
      return handleAPIRequest(request, process.env, operation);
    }
    return new Response(null, { status: 404 });
  },
};
