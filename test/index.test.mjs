import { describe, expect, test } from "bun:test";
import { DifyAppPlugin, _internal } from "../index.mjs";

const {
  normalizeBaseURL,
  normalizeModelID,
  transcript,
  splitThink,
  toDifyResponse,
} = _internal;

const json = (value, status = 200) => new Response(JSON.stringify(value), {
  status,
  headers: { "content-type": "application/json" },
});
const chat = (overrides = {}) => ({
  model: "deepseek-flash",
  messages: [{ role: "user", content: "hello" }],
  stream: false,
  ...overrides,
});
const okDify = (answer = "PONG", usage = { prompt_tokens: 11, completion_tokens: 2, total_tokens: 13 }) =>
  json({ answer, metadata: { usage } });

describe("configuration validation", () => {
  test("normalizes cloud, self-hosted, and custom-prefix API bases", () => {
    expect(normalizeBaseURL("")).toBe("https://api.dify.ai/v1");
    expect(normalizeBaseURL("https://dify.example.com")).toBe("https://dify.example.com/v1");
    expect(normalizeBaseURL("https://dify.example.com/v1/")).toBe("https://dify.example.com/v1");
    expect(normalizeBaseURL("https://proxy.example.com/dify/v1///")).toBe("https://proxy.example.com/dify/v1");
    expect(normalizeBaseURL("http://127.0.0.1:8080/v1")).toBe("http://127.0.0.1:8080/v1");
  });

  test("rejects unsafe or malformed bases", () => {
    for (const bad of ["ftp://example.com/v1", "not a url", "https://u:p@example.com/v1", "https://example.com/v1?x=1", "https://example.com/v1#x"]) {
      expect(() => normalizeBaseURL(bad)).toThrow();
    }
  });

  test("validates model aliases", () => {
    expect(normalizeModelID("deepseek-flash")).toBe("deepseek-flash");
    expect(normalizeModelID("model_2.1")).toBe("model_2.1");
    expect(normalizeModelID("")).toBe("default");
    for (const bad of ["a/b", "space here", "-leading", "x".repeat(65), "路"]) {
      expect(() => normalizeModelID(bad)).toThrow();
    }
  });
});

describe("OpenAI messages to Dify query", () => {
  test("keeps role-labelled multi-turn content", () => {
    const q = transcript([
      { role: "system", content: "Be brief" },
      { role: "user", content: [{ type: "text", text: "first" }] },
      { role: "assistant", content: "answer one" },
      { role: "user", content: "second" },
    ]);
    expect(q).toBe("[system]\nBe brief\n\n[user]\nfirst\n\n[assistant]\nanswer one\n\n[user]\nsecond\n\n[task]\nContinue the conversation above as the assistant. Output only the next assistant message; do not repeat role labels.");
  });

  test("handles assistant tool-call history without executing tools", () => {
    const q = transcript([
      { role: "user", content: "look up" },
      { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "lookup", arguments: "{}" } }] },
      { role: "tool", content: "result" },
      { role: "user", content: "continue" },
    ]);
    expect(q).toContain("[previous assistant tool call]");
    expect(q).toContain("[tool result]\nresult");
  });

  test("does not silently drop unsupported attachments", () => {
    expect(() => transcript([{ role: "user", content: [{ type: "image_url", image_url: { url: "https://example.com/a.png" } }] }])).toThrow("text content only");
  });

  test("rejects empty history", () => {
    expect(() => transcript([])).toThrow("nonempty");
    expect(() => transcript([{ role: "user", content: "" }])).toThrow("no text content");
  });

  test("splits only marked thinking blocks and preserves normal text", () => {
    const result = splitThink("<think>\nI should check X.\n<!--dify-deepseek-reasoning--></think>\nFinal answer <remark>kept</remark>");
    expect(result.reasoning).toBe("I should check X.");
    expect(result.content).toBe("Final answer <remark>kept</remark>");
    expect(splitThink("plain")).toEqual({ content: "plain", reasoning: "" });
  });
});

describe("Dify response adaptation", () => {
  test("non-streaming maps request, answer, reasoning, model, and usage", async () => {
    let captured;
    const fakeFetch = async (url, init) => {
      captured = { url, init };
      return okDify("<think>hidden reasoning</think>PONG");
    };
    const response = await toDifyResponse(chat(), {
      key: "app-unit-test",
      baseURL: "https://dify.example.test/custom/v1/",
      modelId: "deepseek-flash",
      fetchImpl: fakeFetch,
    });
    expect(response.status).toBe(200);
    expect(captured.url).toBe("https://dify.example.test/custom/v1/chat-messages");
    expect(captured.init.method).toBe("POST");
    expect(captured.init.headers.Authorization).toBe("Bearer app-unit-test");
    expect(JSON.parse(captured.init.body)).toEqual({
      inputs: {},
      query: "[user]\nhello",
      response_mode: "blocking",
      conversation_id: "",
      user: "magpie",
    });
    const body = await response.json();
    expect(body.model).toBe("deepseek-flash");
    expect(body.choices[0].message).toEqual({
      role: "assistant",
      content: "PONG",
      reasoning_content: "hidden reasoning",
    });
    expect(body.usage).toEqual({ prompt_tokens: 11, completion_tokens: 2, total_tokens: 13 });
  });

  test("streaming returns valid Chat Completions SSE with reasoning, usage, and DONE", async () => {
    const response = await toDifyResponse(chat({ stream: true }), {
      key: "app-unit-test",
      modelId: "my-alias",
      fetchImpl: async () => okDify("<think>plan</think>Hello"),
    });
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain("text/event-stream");
    const text = await response.text();
    const lines = text.trim().split("\n\n");
    expect(lines.at(-1)).toBe("data: [DONE]");
    const chunks = lines.slice(0, -1).map((line) => JSON.parse(line.replace(/^data: /, "")));
    expect(chunks.every((c) => c.object === "chat.completion.chunk" && c.model === "my-alias")).toBe(true);
    expect(chunks[0].choices[0].delta).toEqual({ role: "assistant", content: "", reasoning_content: "plan" });
    expect(chunks[1].choices[0].delta.content).toBe("Hello");
    expect(chunks[2].choices[0].finish_reason).toBe("stop");
    expect(chunks[2].usage.total_tokens).toBe(13);
  });

  test("returns OpenAI-shaped upstream errors without exposing the key", async () => {
    const response = await toDifyResponse(chat(), {
      key: "app-secret-must-not-appear",
      fetchImpl: async () => json({ message: "Invalid API key" }, 401),
    });
    expect(response.status).toBe(401);
    const body = await response.json();
    expect(body.error.code).toBe("invalid_api_key");
    expect(body.error.message).toContain("HTTP 401");
    expect(body.error.message).not.toContain("app-secret-must-not-appear");
  });

  test("maps bad upstream bodies and network failures", async () => {
    let response = await toDifyResponse(chat(), { key: "k", fetchImpl: async () => new Response("<html>bad gateway</html>", { status: 502 }) });
    expect(response.status).toBe(502);
    response = await toDifyResponse(chat(), { key: "k", fetchImpl: async () => new Response("not json", { status: 200 }) });
    expect(response.status).toBe(502);
    response = await toDifyResponse(chat(), { key: "k", fetchImpl: async () => json({ answer: "" }) });
    expect(response.status).toBe(502);
    response = await toDifyResponse(chat(), { key: "k", fetchImpl: async () => { throw new TypeError("network down"); } });
    expect(response.status).toBe(502);
    expect((await response.json()).error.code).toBe("upstream_unreachable");
  });

  test("honours cancellation", async () => {
    const error = new Error("aborted");
    error.name = "AbortError";
    const response = await toDifyResponse(chat(), { key: "k", fetchImpl: async () => { throw error; } });
    expect(response.status).toBe(499);
    expect((await response.json()).error.type).toBe("cancelled");
  });
});

describe("Magpie plugin hooks", () => {
  test("declares a text-only fallback model and a generic API-key method", async () => {
    const hooks = await DifyAppPlugin();
    const config = {};
    await hooks.config(config);
    const provider = config.provider["dify-app"];
    expect(provider.npm).toBe("@ai-sdk/openai-compatible");
    expect(provider.models.default.tool_call).toBe(false);
    expect(provider.models.default.modalities.input).toEqual(["text"]);
    expect(hooks.auth.provider).toBe("dify-app");
    expect(hooks.auth.methods[0].type).toBe("api");
    expect(hooks.auth.methods[0].prompts.map((p) => p.key)).toEqual(["baseURL", "modelId"]);
  });

  test("loader uses per-account metadata and forwards a real Chat Completions body", async () => {
    const calls = [];
    const fakeFetch = async (url, init) => {
      calls.push({ url, init });
      return url.endsWith("/info") ? json({ name: "My App", mode: "chat" }) : okDify("OK");
    };
    const hooks = await DifyAppPlugin({}, { fetchImpl: fakeFetch });
    const loader = await hooks.auth.loader(async () => ({
      type: "api", key: "app-test",
      metadata: { baseURL: "https://selfhosted.example/base/v1/", modelId: "custom-model" },
    }));
    expect(loader.baseURL).toBe("https://selfhosted.example/base/v1");
    const response = await loader.fetch("https://synthetic.invalid/chat/completions", {
      method: "POST",
      body: JSON.stringify(chat({ model: "custom-model" })),
    });
    expect(response.status).toBe(200);
    expect(calls[0].url).toBe("https://selfhosted.example/base/v1/chat-messages");
    expect(calls[0].init.headers.Authorization).toBe("Bearer app-test");
    expect((await response.json()).choices[0].message.content).toBe("OK");
  });

  test("provider.models uses the app info from the configured host and model alias", async () => {
    const calls = [];
    const hooks = await DifyAppPlugin({}, {
      fetchImpl: async (url, init) => {
        calls.push({ url, init });
        return json({ name: "My Dify App", mode: "advanced-chat" });
      },
    });
    const cfg = {};
    await hooks.config(cfg);
    const models = await hooks.provider.models(cfg.provider["dify-app"], {
      auth: { type: "api", key: "app-test", metadata: { baseURL: "https://dify.example/v1", modelId: "v41-flash" } },
    });
    expect(Object.keys(models)).toEqual(["v41-flash"]);
    expect(models["v41-flash"].id).toBe("v41-flash");
    expect(models["v41-flash"].name).toBe("My Dify App · advanced-chat");
    expect(calls[0].url).toBe("https://dify.example/v1/info");
    expect(calls[0].init.headers.Authorization).toBe("Bearer app-test");
  });

  test("signed-out loader returns no credentials and failed discovery preserves fallback list", async () => {
    const hooks = await DifyAppPlugin({}, { fetchImpl: async () => new Response("no", { status: 401 }) });
    expect(await hooks.auth.loader(async () => null)).toEqual({});
    const cfg = {};
    await hooks.config(cfg);
    const models = await hooks.provider.models(cfg.provider["dify-app"], { auth: { type: "api", key: "bad", metadata: {} } });
    expect(Object.keys(models)).toEqual(["default"]);
  });
});
