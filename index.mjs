// magpie-dify-app: expose one Dify application Service API as a Magpie model.
//
// Magpie converts every agent request to the API declared by the provider
// (`@ai-sdk/openai-compatible`, Chat Completions). The fetch below translates
// that normalized request to Dify's POST /chat-messages and translates the
// answer back to Chat Completions. No daemon, proxy port, or extra process.

const PROVIDER = "dify-app";
const DEFAULT_BASE_URL = "https://api.dify.ai/v1";
const FALLBACK_MODEL = "default";
const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const THINK_RE = /<think(?:\s[^>]*)?>([\s\S]*?)<\/think>\s*/gi;
const ROLE_NAMES = {
  system: "system",
  developer: "system",
  user: "user",
  assistant: "assistant",
  tool: "tool result",
};

/** Validate and normalize the API base URL. A bare host gets Dify's /v1 suffix. */
function normalizeBaseURL(value) {
  const raw = String(value || DEFAULT_BASE_URL).trim().replace(/\/+$/, "");
  let url;
  try {
    url = new URL(raw);
  } catch {
    throw new Error("Dify API Base URL is invalid");
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") {
    throw new Error("Dify API Base URL must use http:// or https://");
  }
  if (url.username || url.password) throw new Error("credentials must not be embedded in Dify API Base URL");
  if (url.search || url.hash) throw new Error("Dify API Base URL must not contain a query string or fragment");
  let path = url.pathname.replace(/\/+$/, "");
  if (!path) path = "/v1";
  return `${url.origin}${path}`;
}

function normalizeModelID(value) {
  const id = String(value || FALLBACK_MODEL).trim();
  if (!MODEL_ID_RE.test(id)) {
    throw new Error("modelId must be 1–64 letters, digits, dots, underscores, or hyphens, starting with a letter or digit");
  }
  return id;
}

function contentText(content) {
  if (typeof content === "string") return content;
  if (content == null) return "";
  if (!Array.isArray(content)) return String(content);
  const parts = [];
  for (const part of content) {
    if (typeof part === "string") {
      parts.push(part);
      continue;
    }
    if (!part || typeof part !== "object") continue;
    if (["text", "input_text", "output_text"].includes(part.type)) {
      parts.push(String(part.text ?? ""));
      continue;
    }
    if (["image_url", "input_image", "input_audio", "file"].includes(part.type) || part.image_url) {
      throw new Error("dify-app supports text content only; image, audio, and file parts are not supported");
    }
  }
  return parts.filter(Boolean).join("\n");
}

/**
 * Dify Chat apps do not accept an OpenAI messages array. Magpie supplies the
 * complete conversation on every call, so flatten role-labelled history into
 * one query while leaving the Dify app's own prompt and model untouched.
 */
function transcript(messages) {
  if (!Array.isArray(messages) || !messages.length) throw new Error("messages must be a nonempty list");
  const rows = [];
  for (const message of messages) {
    if (!message || typeof message !== "object") throw new Error("each message must be an object");
    const role = String(message.role ?? "user");
    let text = contentText(message.content);
    if (!text && role === "assistant" && Array.isArray(message.tool_calls) && message.tool_calls.length) {
      // The model is declared without tool support. Preserve prior tool-call
      // context if a client includes it anyway, without claiming execution.
      text = `[previous assistant tool call] ${JSON.stringify(message.tool_calls)}`;
    }
    if (text) rows.push(`[${ROLE_NAMES[role] ?? role}]\n${text}`);
  }
  if (!rows.length) throw new Error("no text content found in messages");
  if (messages.some((m) => m && m.role === "assistant")) {
    rows.push("[task]\nContinue the conversation above as the assistant. Output only the next assistant message; do not repeat role labels.");
  }
  return rows.join("\n\n");
}

/** Separate Dify's inline thinking block from the final answer. */
function splitThink(answer) {
  const reasoning = [];
  const original = String(answer ?? "");
  const content = original.replace(THINK_RE, (_whole, inner) => {
    const clean = inner.replaceAll("<!--dify-deepseek-reasoning-->", "").trim();
    if (clean) reasoning.push(clean);
    return "";
  }).trim();
  if (!content) return { content: original, reasoning: "" };
  return { content, reasoning: reasoning.join("\n\n") };
}

function errorResponse(status, message, type = "invalid_request_error", code = "dify_error") {
  return new Response(JSON.stringify({ error: { message, type, param: null, code } }), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

function upstreamError(status, raw) {
  let detail = raw.slice(0, 800);
  try {
    const parsed = JSON.parse(raw);
    detail = String(parsed.message || parsed.error || detail).slice(0, 800);
  } catch {
    // Preserve a bounded text excerpt for non-JSON errors.
  }
  return errorResponse(
    status === 401 || status === 403 || status === 429 ? status : 502,
    `Dify upstream returned HTTP ${status}${detail ? `: ${detail}` : ""}`,
    "upstream_error",
    status === 401 ? "invalid_api_key" : "dify_error",
  );
}

function chunk(id, created, model, delta, finish = null, usage = undefined) {
  const value = {
    id,
    object: "chat.completion.chunk",
    created,
    model,
    choices: [{ index: 0, delta, finish_reason: finish }],
  };
  if (usage) value.usage = usage;
  return `data: ${JSON.stringify(value)}\n\n`;
}

/** Convert one normalized Chat Completions request into a Dify answer. */
async function toDifyResponse(openaiRequest, {
  key,
  baseURL = DEFAULT_BASE_URL,
  modelId = FALLBACK_MODEL,
  signal,
  fetchImpl = globalThis.fetch,
} = {}) {
  if (!key || typeof key !== "string") return errorResponse(401, "Dify app API key is missing", "authentication_error", "invalid_api_key");
  let endpoint, model;
  try {
    endpoint = `${normalizeBaseURL(baseURL)}/chat-messages`;
    model = normalizeModelID(modelId);
  } catch (error) {
    return errorResponse(400, error.message, "invalid_request_error", "invalid_plugin_configuration");
  }
  let query;
  try {
    query = transcript(openaiRequest?.messages);
  } catch (error) {
    return errorResponse(400, error.message, "invalid_request_error", "unsupported_request");
  }
  const user = String(openaiRequest?.user || "magpie").replaceAll("\u0000", "").slice(0, 100) || "magpie";
  let upstream;
  try {
    upstream = await fetchImpl(endpoint, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${key}`,
        "Content-Type": "application/json",
        Accept: "application/json",
        "User-Agent": "magpie-dify-app/0.1.0",
      },
      body: JSON.stringify({
        inputs: {},
        query,
        response_mode: "blocking",
        conversation_id: "",
        user,
      }),
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") return errorResponse(499, "Request cancelled", "cancelled", "cancelled");
    return errorResponse(502, `Dify upstream is unreachable: ${error?.name || "network error"}`, "upstream_error", "upstream_unreachable");
  }
  const raw = await upstream.text();
  if (!upstream.ok) return upstreamError(upstream.status, raw);
  let dify;
  try {
    dify = JSON.parse(raw);
  } catch {
    return errorResponse(502, "Dify upstream returned a non-JSON response", "upstream_error", "bad_upstream_response");
  }
  if (typeof dify?.answer !== "string" || !dify.answer) {
    return errorResponse(502, "Dify response did not contain a final text answer", "upstream_error", "bad_upstream_response");
  }
  const { content, reasoning } = splitThink(dify.answer);
  const inputUsage = dify.metadata?.usage || {};
  const usage = {
    prompt_tokens: Number(inputUsage.prompt_tokens || 0),
    completion_tokens: Number(inputUsage.completion_tokens || 0),
    total_tokens: Number(inputUsage.total_tokens || 0),
  };
  const id = `chatcmpl-${crypto.randomUUID()}`;
  const created = Math.floor(Date.now() / 1000);
  if (openaiRequest?.stream === true) {
    const first = { role: "assistant", content: "" };
    if (reasoning) first.reasoning_content = reasoning;
    const events =
      chunk(id, created, model, first) +
      chunk(id, created, model, { content }) +
      chunk(id, created, model, {}, "stop", usage) +
      "data: [DONE]\n\n";
    return new Response(events, {
      status: 200,
      headers: { "content-type": "text/event-stream; charset=utf-8", "cache-control": "no-cache" },
    });
  }
  const message = { role: "assistant", content };
  if (reasoning) message.reasoning_content = reasoning;
  return new Response(JSON.stringify({
    id,
    object: "chat.completion",
    created,
    model,
    choices: [{ index: 0, message, finish_reason: "stop" }],
    usage,
  }), { status: 200, headers: { "content-type": "application/json; charset=utf-8" } });
}

function accountSettings(auth, options = {}) {
  const metadata = auth?.metadata && typeof auth.metadata === "object" ? auth.metadata : {};
  return {
    baseURL: normalizeBaseURL(metadata.baseURL || options.baseURL || DEFAULT_BASE_URL),
    modelId: normalizeModelID(metadata.modelId || options.modelId || FALLBACK_MODEL),
  };
}

function promptBaseURL(value) {
  if (!String(value || "").trim()) return undefined; // blank selects Dify Cloud
  try {
    normalizeBaseURL(value);
    return undefined;
  } catch (error) {
    return error.message;
  }
}

function promptModelID(value) {
  if (!String(value || "").trim()) return undefined; // blank selects "default"
  try {
    normalizeModelID(value);
    return undefined;
  } catch (error) {
    return error.message;
  }
}

/**
 * Magpie/OpenCode provider entry point. `options.fetchImpl` is only for unit
 * tests; production uses the host's fetch so Magpie's proxy policy applies.
 */
export const DifyAppPlugin = async (_input, options = {}) => {
  const settings = options && typeof options === "object" ? options : {};
  const networkFetch = typeof settings.fetchImpl === "function" ? settings.fetchImpl : globalThis.fetch;

  return {
    config: async (config) => {
      config.provider ??= {};
      const provider = (config.provider[PROVIDER] ??= {});
      provider.name ??= "Dify App";
      provider.npm ??= "@ai-sdk/openai-compatible";
      provider.api ??= normalizeBaseURL(settings.baseURL || DEFAULT_BASE_URL);
      provider.models ??= {};
      provider.models[FALLBACK_MODEL] ??= {
        name: "Dify App（登录后显示应用模型）",
        reasoning: false,
        tool_call: false,
        modalities: { input: ["text"], output: ["text"] },
      };
    },
    auth: {
      provider: PROVIDER,
      methods: [{
        type: "api",
        label: "Dify应用 API Key",
        placeholder: "app-…",
        prompts: [
          {
            type: "text",
            key: "baseURL",
            message: "Dify API Base URL（留空使用 https://api.dify.ai/v1；自建实例通常以 /v1 结尾）",
            placeholder: DEFAULT_BASE_URL,
            validate: promptBaseURL,
          },
          {
            type: "text",
            key: "modelId",
            message: "在Magpie里显示的模型ID（留空为 default；例如 deepseek-flash）",
            placeholder: "default",
            validate: promptModelID,
          },
        ],
      }],
      async loader(getAuth) {
        const auth = await getAuth();
        if (auth?.type !== "api" || !auth.key) return {};
        let resolved;
        try {
          resolved = accountSettings(auth, settings);
        } catch {
          return {};
        }
        return {
          baseURL: resolved.baseURL,
          apiKey: auth.key,
          async fetch(input, init) {
            let request;
            try {
              if (init?.body != null) {
                request = JSON.parse(typeof init.body === "string" ? init.body : new TextDecoder().decode(init.body));
              } else if (input instanceof Request) {
                request = await input.clone().json();
              } else {
                return errorResponse(400, "Magpie did not supply a request body");
              }
            } catch {
              return errorResponse(400, "Unable to parse normalized Chat Completions request");
            }
            return toDifyResponse(request, {
              key: auth.key,
              baseURL: resolved.baseURL,
              modelId: resolved.modelId,
              signal: init?.signal,
              fetchImpl: networkFetch,
            });
          },
        };
      },
    },
    provider: {
      id: PROVIDER,
      async models(provider, { auth } = {}) {
        if (auth?.type !== "api" || !auth.key) return provider.models;
        let resolved;
        try {
          resolved = accountSettings(auth, settings);
          const response = await networkFetch(`${resolved.baseURL}/info`, {
            headers: { Authorization: `Bearer ${auth.key}`, Accept: "application/json", "User-Agent": "magpie-dify-app/0.1.0" },
          });
          if (!response.ok) return provider.models;
          const info = await response.json();
          const base = provider.models?.[FALLBACK_MODEL] || {};
          const label = typeof info?.name === "string" && info.name.trim() ? info.name.trim() : resolved.modelId;
          return {
            [resolved.modelId]: {
              ...base,
              id: resolved.modelId,
              name: info?.mode ? `${label} · ${info.mode}` : label,
            },
          };
        } catch {
          return provider.models;
        }
      },
    },
  };
};

// Unit tests use these pure helpers; Magpie itself only calls exported functions
// at module top level as plugin entry points, so keep helpers inside one object.
export const _internal = {
  normalizeBaseURL,
  normalizeModelID,
  transcript,
  splitThink,
  toDifyResponse,
  accountSettings,
};
