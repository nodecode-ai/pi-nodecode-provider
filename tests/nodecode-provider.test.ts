import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { promisify } from "node:util";
import type { ModelsPublication, RefreshModelsContext } from "@earendil-works/pi-ai";
import {
  type ExtensionAPI,
  type ProviderConfig,
  discoverAndLoadExtensions,
} from "@earendil-works/pi-coding-agent";
import nodecodeProviderExtension, {
  CATALOG_TTL_MS,
  DEFAULT_BASE_URL,
  PROVIDER_API,
  PROVIDER_ID,
  buildModelsUrl,
  createDefaultModels,
  createNodecodeProviderConfig,
  mapNodecodeModel,
  parseModelsPayload,
  resolveBaseUrl,
  withProviderMetadata,
} from "../src/index.ts";

const execFileAsync = promisify(execFile);

const LIVE_SHAPED_PAYLOAD = {
  object: "list",
  data: [
    {
      id: "nodecode-cyber-v1",
      object: "model",
      created: 0,
      owned_by: "nodecode",
      name: "Cyber v1 (security model)",
      kind: "chat",
      context_length: 1048576,
      max_output_tokens: 131072,
      pricing: {
        input_per_million: 0.33,
        cached_input_per_million: 0.009,
        output_per_million: 1.32,
        currency: "usd",
        long_context: {
          over_tokens: 262144,
          cached_input_times: 4,
        },
      },
    },
    {
      id: "nodecode-decide-v1",
      object: "model",
      created: 0,
      owned_by: "nodecode",
      name: "Decide v1 (classifier model)",
      kind: "chat",
      context_length: 32768,
      max_output_tokens: 8192,
      pricing: {
        input_per_million: 0.04,
        cached_input_per_million: 0.04,
        output_per_million: 0.0,
        currency: "usd",
      },
    },
    {
      id: "nodecode-image-v1",
      object: "model",
      created: 0,
      owned_by: "nodecode",
      name: "Image v1 (image model)",
      kind: "image",
      context_length: null,
      max_output_tokens: null,
      pricing: {
        per_image: 0.04,
        currency: "usd",
      },
    },
  ],
};

function makeRefreshContext(overrides: Partial<RefreshModelsContext> = {}): {
  context: RefreshModelsContext;
  publications: ModelsPublication[];
} {
  const publications: ModelsPublication[] = [];
  const context: RefreshModelsContext = {
    allowNetwork: true,
    force: false,
    signal: new AbortController().signal,
    async publish(pub: ModelsPublication) {
      publications.push(pub);
      pub.update?.();
      return true;
    },
    ...overrides,
  };
  return { context, publications };
}

describe("resolveBaseUrl and buildModelsUrl", () => {
  it("defaults to canonical Nodecode API host and strips trailing slashes", () => {
    assert.equal(resolveBaseUrl(undefined), DEFAULT_BASE_URL);
    assert.equal(resolveBaseUrl(""), DEFAULT_BASE_URL);
    assert.equal(resolveBaseUrl("https://api.nodecode.ai/v1///"), "https://api.nodecode.ai/v1");
    assert.equal(resolveBaseUrl("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080/v1");
    assert.equal(buildModelsUrl("https://api.nodecode.ai/v1/"), "https://api.nodecode.ai/v1/models");
  });

  it("falls back to default host on invalid or non-http URLs", () => {
    assert.equal(resolveBaseUrl("not-a-url"), DEFAULT_BASE_URL);
    assert.equal(resolveBaseUrl("file:///etc/passwd"), DEFAULT_BASE_URL);
    assert.equal(resolveBaseUrl("javascript:alert(1)"), DEFAULT_BASE_URL);
  });
});

describe("mapNodecodeModel and parseModelsPayload", () => {
  it("maps Cyber v1 with exact pricing, long-context tier, reasoning, and modalities", () => {
    const models = parseModelsPayload(LIVE_SHAPED_PAYLOAD);
    assert.equal(models.length, 1);

    const cyber = models[0]!;
    assert.equal(cyber.id, "nodecode-cyber-v1");
    assert.equal(cyber.name, "Cyber v1");
    assert.equal(cyber.type, "chat");
    assert.equal(cyber.reasoning, true);
    assert.deepEqual(cyber.input, ["text", "image"]);
    assert.equal(cyber.contextWindow, 1_048_576);
    assert.equal(cyber.maxTokens, 131_072);
    assert.equal(cyber.cost.input, 0.33);
    assert.equal(cyber.cost.output, 1.32);
    assert.equal(cyber.cost.cacheRead, 0.009);
    assert.equal(cyber.cost.cacheWrite, 0);
    assert.deepEqual(cyber.cost.tiers, [
      {
        inputTokensAbove: 262_144,
        input: 0.33,
        output: 1.32,
        cacheRead: 0.036,
        cacheWrite: 0,
      },
    ]);
    assert.equal(cyber.compat?.maxTokensField, "max_tokens");
    assert.equal(cyber.compat?.supportsStore, false);
    assert.equal(cyber.compat?.supportsDeveloperRole, false);
    assert.equal(cyber.compat?.supportsUsageInStreaming, true);
    assert.equal(cyber.compat?.thinkingFormat, "openai");
    assert.deepEqual(cyber.thinkingLevelMap, {
      minimal: "low",
      low: "low",
      medium: "high",
      high: "high",
      xhigh: "max",
      max: "max",
    });
  });

  it("filters out classifier-only and image models while admitting new chat models", () => {
    const payload = {
      object: "list",
      data: [
        ...LIVE_SHAPED_PAYLOAD.data,
        {
          id: "nodecode-cyber-v2",
          name: "Cyber v2",
          kind: "chat",
          context_length: 2_000_000,
          max_output_tokens: 65_536,
          pricing: {
            input_per_million: 0.4,
            cached_input_per_million: 0.01,
            output_per_million: 1.6,
          },
        },
      ],
    };
    const models = parseModelsPayload(payload);
    assert.deepEqual(
      models.map((m) => m.id),
      ["nodecode-cyber-v1", "nodecode-cyber-v2"],
    );
    assert.equal(models[1]!.name, "Cyber v2");
    assert.equal(models[1]!.contextWindow, 2_000_000);
    assert.equal(models[1]!.maxTokens, 65_536);
    assert.deepEqual(models[1]!.input, ["text"]);
  });

  it("rejects malformed model records safely", () => {
    assert.equal(mapNodecodeModel({}), undefined);
    assert.equal(mapNodecodeModel({ id: "   " }), undefined);
    assert.equal(mapNodecodeModel({ id: "nodecode-image-v1", kind: "image" }), undefined);
    assert.deepEqual(parseModelsPayload(null), []);
    assert.deepEqual(parseModelsPayload({ data: "bad" }), []);
  });
});

describe("refreshModels lifecycle", () => {
  it("never calls network during offline init and restores stored models", async () => {
    let fetchCalls = 0;
    const config = createNodecodeProviderConfig({
      fetchImpl: async () => {
        fetchCalls += 1;
        throw new Error("should not call fetch");
      },
    });

    const persisted = withProviderMetadata(
      [
        {
          ...createDefaultModels()[0]!,
          cost: { input: 0.25, output: 1.0, cacheRead: 0.005, cacheWrite: 0 },
        },
      ],
      DEFAULT_BASE_URL,
    );
    const { context } = makeRefreshContext({
      allowNetwork: false,
      stored: { models: persisted, checkedAt: 1_700_000_000_000 },
    });

    const models = await config.refreshModels!(context);
    assert.equal(fetchCalls, 0);
    assert.equal(models.length, 1);
    assert.equal(models[0]!.cost.input, 0.25);
  });

  it("discovers live models, respects context.baseUrl and signal, and persists snapshot", async () => {
    let seenUrl = "";
    let seenAuth = "";
    let seenSignal: AbortSignal | null | undefined;
    let clock = 10_000_000;

    const config = createNodecodeProviderConfig({
      now: () => clock,
      fetchImpl: async (input, init) => {
        seenUrl = String(input);
        const h = new Headers(init?.headers);
        seenAuth = h.get("authorization") ?? "";
        seenSignal = init?.signal;
        return new Response(JSON.stringify(LIVE_SHAPED_PAYLOAD), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      },
    });

    const controller = new AbortController();
    const { context, publications } = makeRefreshContext({
      allowNetwork: true,
      baseUrl: "https://proxy.example.test/v1/",
      credential: { type: "api_key", key: "sk-nc-test-key" },
      signal: controller.signal,
    });

    const models = await config.refreshModels!(context);
    assert.equal(seenUrl, "https://proxy.example.test/v1/models");
    assert.equal(seenAuth, "Bearer sk-nc-test-key");
    assert.equal(seenSignal, controller.signal);
    assert.equal(models.length, 1);
    assert.equal(models[0]!.id, "nodecode-cyber-v1");
    assert.equal(publications.length, 1);
    assert.equal(publications[0]!.persist?.checkedAt, clock);
    assert.equal(publications[0]!.persist?.models[0]!.baseUrl, "https://proxy.example.test/v1");
    assert.equal(publications[0]!.persist?.models[0]!.provider, PROVIDER_ID);
    assert.equal(publications[0]!.persist?.models[0]!.api, PROVIDER_API);
  });

  it("reuses fresh snapshot within TTL and refetches on force or expiry", async () => {
    let calls = 0;
    let clock = 1_000_000;
    const config = createNodecodeProviderConfig({
      now: () => clock,
      fetchImpl: async () => {
        calls += 1;
        return new Response(JSON.stringify(LIVE_SHAPED_PAYLOAD), { status: 200 });
      },
    });

    await config.refreshModels!(makeRefreshContext().context);
    assert.equal(calls, 1);

    clock += CATALOG_TTL_MS - 1000;
    await config.refreshModels!(makeRefreshContext().context);
    assert.equal(calls, 1);

    await config.refreshModels!(makeRefreshContext({ force: true }).context);
    assert.equal(calls, 2);

    clock += CATALOG_TTL_MS + 1000;
    await config.refreshModels!(makeRefreshContext().context);
    assert.equal(calls, 3);
  });

  it("preserves last-known defaults on HTTP error, network failure, or empty catalog", async () => {
    for (const fetchImpl of [
      async () => new Response("error", { status: 503 }),
      async () => {
        throw new Error("ECONNREFUSED");
      },
      async () => new Response(JSON.stringify({ object: "list", data: [] }), { status: 200 }),
      async () => new Response("not-json", { status: 200 }),
    ] as Array<typeof fetch>) {
      const config = createNodecodeProviderConfig({ fetchImpl });
      const models = await config.refreshModels!(makeRefreshContext({ force: true }).context);
      assert.equal(models.length, 1);
      assert.equal(models[0]!.id, "nodecode-cyber-v1");
    }
  });
});

describe("Pi 1.7 runtime and CLI integration", () => {
  it("registers the nodecode provider through ExtensionAPI", () => {
    let registeredId = "";
    let registeredConfig: ProviderConfig | undefined;

    const fakePi = {
      registerProvider(nameOrProvider: string, config?: ProviderConfig) {
        registeredId = nameOrProvider;
        registeredConfig = config;
      },
    } as unknown as ExtensionAPI;

    nodecodeProviderExtension(fakePi);

    assert.equal(registeredId, PROVIDER_ID);
    assert.ok(registeredConfig);
    assert.equal(registeredConfig.apiKey, "$NODECODE_API_KEY");
    assert.equal(registeredConfig.baseUrl, DEFAULT_BASE_URL);
    assert.equal(registeredConfig.api, PROVIDER_API);
    assert.equal(registeredConfig.models?.length, 1);
  });

  it("loads cleanly via Pi discoverAndLoadExtensions without errors", async () => {
    const tmpDir = await mkdtemp(path.join(tmpdir(), "pi-nodecode-load-"));
    try {
      const loaded = await discoverAndLoadExtensions(["./src/index.ts"], process.cwd(), tmpDir);
      assert.deepEqual(loaded.errors, []);
      assert.equal(loaded.extensions.length, 1);
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it("exposes nodecode/nodecode-cyber-v1 end-to-end in real pi --list-models", async () => {
    const tmpDir = await mkdtemp(path.join(tmpdir(), "pi-nodecode-cli-"));
    try {
      const piBin = path.resolve(process.cwd(), "node_modules/.bin/pi");
      const { stdout, stderr } = await execFileAsync(
        piBin,
        ["--no-extensions", "-e", ".", "--list-models", "nodecode"],
        {
          cwd: process.cwd(),
          env: {
            ...process.env,
            PI_CODING_AGENT_DIR: tmpDir,
            NODECODE_API_KEY: "sk-nc-test-key",
          },
          timeout: 15_000,
        },
      );
      assert.equal(stderr.trim(), "");
      assert.match(stdout, /nodecode\s+nodecode-cyber-v1\s+1\.0M\s+131\.1K\s+yes\s+yes/);
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  if (process.env.LIVE_SMOKE === "1") {
    it("parses live https://api.nodecode.ai/v1/models response", async () => {
      const config = createNodecodeProviderConfig();
      const { context, publications } = makeRefreshContext({ force: true });
      const models = await config.refreshModels!(context);
      assert.ok(models.length >= 1, "expected at least one chat model from live API");
      const cyber = models.find((m) => m.id === "nodecode-cyber-v1");
      assert.ok(cyber && (cyber.type === undefined || cyber.type === "chat"), "expected chat nodecode-cyber-v1");
      assert.equal(cyber.contextWindow, 1_048_576);
      assert.equal(publications.length, 1);
    });
  }
});
