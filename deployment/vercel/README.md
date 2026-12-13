# X-Cortex web workspace

The Node.js gateway serves configuration, analysis, and follow-up requests. Case history stays in each visitor’s browser.

The reader examines each new image and can request supporting evidence for a chest
X-ray. The [Modal endpoint](../modal_tools.py) retrieves up to two reference images
and generates an anomaly map in a single GPU invocation. The container shuts down
afterward. The interface shows progress from the running tools. Follow-up questions
use the existing image and report without starting another GPU.
Without a tools endpoint, analysis uses the original image alone.

## Request flow

| Endpoint | Behavior |
| --- | --- |
| `GET /api/config` | Returns the available model choices for this request. |
| `POST /api/analyze` | Collects optional evidence once, selects a compatible model, and validates the report. |
| `POST /api/ask` | Sends the original image, report, recent conversation, and new question. |

Both POST routes stream progress to the browser. Check the final `done` event for
`completed` or `failed`. A successful HTTP connection alone does not confirm a report.

The gateway selects a vision model inside the function based on the image count,
prompt size, and provider eligibility. If a provider times out or reaches its quota,
the next eligible provider receives the same ordered images. Incomplete or malformed
reports stop the request.

## Deployment

For a Git-based deployment in Vercel, choose `deployment/vercel` as the Root Directory
and **Other** as the Framework Preset. The project configuration picks up the static
files in `public/` and the Node.js function in `api/`. Configure the inference service
in the project’s server-side environment before testing analysis.

Use synthetic samples for demonstrations. The deployed gateway keeps short
provider cooldowns and request limits in each warm function instance. These
counters reset on cold starts and are independent across instances.
Run `npm test` with Node.js 22 inside this directory to check the gateway offline.
