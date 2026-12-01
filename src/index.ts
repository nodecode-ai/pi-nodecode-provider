import type { AnyModel, OpenAICompletionsCompat, RefreshModelsContext } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ProviderConfig, ProviderModelConfig } from "@earendil-works/pi-coding-agent";

/**
 * Nodecode provider extension for the Pi coding agent.
 *
 * Registers the `nodecode` provider against Nodecode's OpenAI-compatible
 * endpoint (default `https://api.nodecode.ai/v1`), exposing Cyber v1
 * (`nodecode-cyber-v1`) immediately with verified offline defaults and
 * lazily refreshing live model limits and pricing from `GET /v1/models`.
 */

export const PROVIDER_ID = "nodecode";
export const PROVIDER_NAME = "Nodecode";
export const DEFAULT_BASE_URL = "https://api.nodecode.ai/v1";
export const PROVIDER_API = "openai-completions" as const;
export const CATALOG_TTL_MS = 5 * 60 * 1000;

export const DEFAULT_CONTEXT_WINDOW = 1_048_576;
export const DEFAULT_MAX_TOKENS = 131_072;

/** Chat model configuration produced by this provider. */
export type NodecodeChatModelConfig = Omit<Extract<ProviderModelConfig, { type?: "chat" }>, "compat"> & {
  compat?: OpenAICompletionsCompat;
};

/**
 * Classifier-only models served under `kind: "chat"` on `/v1/models` that
 * output structured probabilities rather than interactive agent turns.
 */
const EXCLUDED_CHAT_MODEL_IDS = new Set(["nodecode-decide-v1"]);

const CYBER_V1_COMPAT: OpenAICompletionsCompat = {
  supportsStore: false,
  supportsDeveloperRole: false,
  supportsUsageInStreaming: true,
  maxTokensField: "max_tokens",
  supportsReasoningEffort: true,
  thinkingFormat: "openai",
};

const CYBER_V1_THINKING_LEVEL_MAP: NonNullable<NodecodeChatModelConfig["thinkingLevelMap"]> = {
  minimal: "low",
  low: "low",
  medium: "high",
  high: "high",
  xhigh: "max",
  max: "max",
};

interface KnownModelDefaults {
  name: string;
  reasoning: boolean;
  input: ("text" | "image")[];
  contextWindow: number;
  maxTokens: number;
  thinkingLevelMap?: NodecodeChatModelConfig["thinkingLevelMap"];
  compat: OpenAICompletionsCompat;
}

const KNOWN_MODELS: Record<string, KnownModelDefaults> = {
  "nodecode-cyber-v1": {
    name: "Cyber v1",
    reasoning: true,
    input: ["text", "image"],
    contextWindow: 1_048_576,
    maxTokens: 131_072,
    thinkingLevelMap: CYBER_V1_THINKING_LEVEL_MAP,
    compat: CYBER_V1_COMPAT,
  },
};

export interface NodecodeRawModel {
  id?: unknown;
  name?: unknown;
  kind?: unknown;
  context_length?: unknown;
  max_output_tokens?: unknown;
  pricing?: {
    input_per_million?: unknown;
    cached_input_per_million?: unknown;
    output_per_million?: unknown;
    long_context?: {
      over_tokens?: unknown;
      cached_input_times?: unknown;
      input_times?: unknown;
      output_times?: unknown;
    } | null;
  } | null;
}

export interface NodecodeProviderOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  now?: () => number;
}

function finiteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function positiveInteger(value: unknown): number | undefined {
  const n = finiteNumber(value);
  return n !== undefined && n > 0 ? Math.floor(n) : undefined;
}

function nonNegativeNumber(value: unknown): number | undefined {
  const n = finiteNumber(value);
  return n !== undefined && n >= 0 ? n : undefined;
}

function roundUsd(value: number): number {
  return Math.round(value * 1_000_000) / 1_000_000;
}

/** Normalize a configured base URL, falling back to the canonical Nodecode API host. */
export function resolveBaseUrl(raw: string | undefined = process.env.NODECODE_BASE_URL): string {
  const trimmed = raw?.trim();
  if (!trimmed) return DEFAULT_BASE_URL;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
      return DEFAULT_BASE_URL;
    }
    return parsed.toString().replace(/\/+$/, "");
  } catch {
    return DEFAULT_BASE_URL;
  }
}

/** Build the `/models` discovery URL for a base URL. */
export function buildModelsUrl(baseUrl: string = resolveBaseUrl()): string {
  return `${resolveBaseUrl(baseUrl)}/models`;
}

/** Static verified default catalog so Cyber v1 works immediately offline. */
export function createDefaultModels(): NodecodeChatModelConfig[] {
  return [
    {
      type: "chat",
      id: "nodecode-cyber-v1",
      name: "Cyber v1",
      reasoning: true,
      thinkingLevelMap: { ...CYBER_V1_THINKING_LEVEL_MAP },
      input: ["text", "image"],
      contextWindow: 1_048_576,
      maxTokens: 131_072,
      cost: {
        input: 0.33,
        output: 1.32,
        cacheRead: 0.009,
        cacheWrite: 0,
        tiers: [
          {
            inputTokensAbove: 262_144,
            input: 0.33,
            output: 1.32,
            cacheRead: 0.036,
            cacheWrite: 0,
          },
        ],
      },
      compat: { ...CYBER_V1_COMPAT },
    },
  ];
}

/** Map a single record from `GET /v1/models` into a Pi chat model config. */
export function mapNodecodeModel(raw: NodecodeRawModel): NodecodeChatModelConfig | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  if (typeof raw.id !== "string" || raw.id.trim().length === 0) return undefined;

  const id = raw.id.trim();
  if (EXCLUDED_CHAT_MODEL_IDS.has(id)) return undefined;

  // Include chat models only; skip image-generation and other non-chat entries.
  if (raw.kind !== undefined && raw.kind !== "chat") return undefined;

  const known = KNOWN_MODELS[id];
  const rawName = typeof raw.name === "string" && raw.name.trim().length > 0 ? raw.name.trim() : id;
  const name = known?.name ?? rawName;

  const contextWindow = positiveInteger(raw.context_length) ?? known?.contextWindow ?? DEFAULT_CONTEXT_WINDOW;
  const maxTokens = positiveInteger(raw.max_output_tokens) ?? known?.maxTokens ?? DEFAULT_MAX_TOKENS;

  const pricing = raw.pricing && typeof raw.pricing === "object" ? raw.pricing : undefined;
  const inputCost = nonNegativeNumber(pricing?.input_per_million) ?? (id === "nodecode-cyber-v1" ? 0.33 : 0);
  const outputCost = nonNegativeNumber(pricing?.output_per_million) ?? (id === "nodecode-cyber-v1" ? 1.32 : 0);
  const cacheReadCost = nonNegativeNumber(pricing?.cached_input_per_million) ?? (id === "nodecode-cyber-v1" ? 0.009 : 0);

  const cost: NodecodeChatModelConfig["cost"] = {
    input: roundUsd(inputCost),
    output: roundUsd(outputCost),
    cacheRead: roundUsd(cacheReadCost),
    cacheWrite: 0,
  };

  const longCtx = pricing?.long_context && typeof pricing.long_context === "object" ? pricing.long_context : undefined;
  const overTokens = positiveInteger(longCtx?.over_tokens);
  if (overTokens !== undefined) {
    const inputMult = nonNegativeNumber(longCtx?.input_times) ?? 1;
    const outputMult = nonNegativeNumber(longCtx?.output_times) ?? 1;
    const cacheMult = nonNegativeNumber(longCtx?.cached_input_times) ?? 1;
    cost.tiers = [
      {
        inputTokensAbove: overTokens,
        input: roundUsd(inputCost * inputMult),
        output: roundUsd(outputCost * outputMult),
        cacheRead: roundUsd(cacheReadCost * cacheMult),
        cacheWrite: 0,
      },
    ];
  }

  const model: NodecodeChatModelConfig = {
    type: "chat",
    id,
    name,
    reasoning: known?.reasoning ?? true,
    input: known ? [...known.input] : ["text"],
    contextWindow,
    maxTokens,
    cost,
    compat: known ? { ...known.compat } : { ...CYBER_V1_COMPAT },
  };

  if (known?.thinkingLevelMap) {
    model.thinkingLevelMap = { ...known.thinkingLevelMap };
  }

  return model;
}

/** Parse a `GET /v1/models` JSON body into Pi chat model configs. */
export function parseModelsPayload(payload: unknown): NodecodeChatModelConfig[] {
  if (!payload || typeof payload !== "object") return [];
  const data = (payload as { data?: unknown }).data;
  if (!Array.isArray(data)) return [];
  const models: NodecodeChatModelConfig[] = [];
  for (const record of data) {
    const mapped = mapNodecodeModel(record as NodecodeRawModel);
    if (mapped) models.push(mapped);
  }
  return models;
}

/** Attach provider, API, and base URL fields required for Pi's persisted model store. */
export function withProviderMetadata(models: readonly NodecodeChatModelConfig[], baseUrl: string): AnyModel[] {
  const normalizedBaseUrl = resolveBaseUrl(baseUrl);
  return models.map((model) => ({
    ...model,
    type: "chat" as const,
    api: PROVIDER_API,
    provider: PROVIDER_ID,
    baseUrl: normalizedBaseUrl,
  }));
}

function restoreStoredModels(stored: RefreshModelsContext["stored"]): NodecodeChatModelConfig[] {
  if (!stored || !Array.isArray(stored.models)) return [];
  const restored: NodecodeChatModelConfig[] = [];
  for (const entry of stored.models) {
    if (!entry || typeof entry !== "object") continue;
    if ("type" in entry && entry.type !== undefined && entry.type !== "chat") continue;
    if (typeof entry.id !== "string" || entry.id.trim().length === 0) continue;
    if (EXCLUDED_CHAT_MODEL_IDS.has(entry.id)) continue;

    const known = KNOWN_MODELS[entry.id];
    const chat = entry as Partial<NodecodeChatModelConfig>;
    if (typeof chat.contextWindow !== "number" || typeof chat.maxTokens !== "number" || !chat.cost) continue;

    const model: NodecodeChatModelConfig = {
      type: "chat",
      id: entry.id,
      name: typeof chat.name === "string" && chat.name.length > 0 ? chat.name : (known?.name ?? entry.id),
      reasoning: typeof chat.reasoning === "boolean" ? chat.reasoning : (known?.reasoning ?? true),
      input: Array.isArray(chat.input) && chat.input.length > 0 ? [...chat.input] : (known ? [...known.input] : ["text"]),
      contextWindow: chat.contextWindow,
      maxTokens: chat.maxTokens,
      cost: chat.cost,
      compat: chat.compat ?? (known ? { ...known.compat } : { ...CYBER_V1_COMPAT }),
    };
    if (chat.thinkingLevelMap ?? known?.thinkingLevelMap) {
      model.thinkingLevelMap = { ...(chat.thinkingLevelMap ?? known?.thinkingLevelMap) };
    }
    restored.push(model);
  }
  return restored;
}

function resolveBearerKey(context: RefreshModelsContext): string | undefined {
  const cred = context.credential as { key?: unknown; access?: unknown } | undefined;
  if (typeof cred?.key === "string" && cred.key.trim().length > 0) return cred.key.trim();
  if (typeof cred?.access === "string" && cred.access.trim().length > 0) return cred.access.trim();
  const envKey = process.env.NODECODE_API_KEY?.trim();
  return envKey && envKey.length > 0 ? envKey : undefined;
}

/** Build the Pi ProviderConfig for Nodecode. */
export function createNodecodeProviderConfig(options: NodecodeProviderOptions = {}): ProviderConfig {
  const configuredBaseUrl = resolveBaseUrl(options.baseUrl);
  const fetchImpl = options.fetchImpl ?? fetch;
  const now = options.now ?? (() => Date.now());

  let lastKnown: NodecodeChatModelConfig[] = createDefaultModels();
  let lastCheckedAt: number | undefined;

  return {
    name: PROVIDER_NAME,
    baseUrl: configuredBaseUrl,
    apiKey: "$NODECODE_API_KEY",
    api: PROVIDER_API,
    models: createDefaultModels(),
    async refreshModels(context: RefreshModelsContext): Promise<ProviderModelConfig[]> {
      if (!context.allowNetwork) {
        const restored = restoreStoredModels(context.stored);
        if (restored.length > 0) {
          lastKnown = restored;
          lastCheckedAt = finiteNumber(context.stored?.checkedAt);
        }
        return lastKnown;
      }

      const storedCheckedAt = finiteNumber(context.stored?.checkedAt) ?? lastCheckedAt;
      if (!context.force && storedCheckedAt !== undefined && now() - storedCheckedAt < CATALOG_TTL_MS && lastKnown.length > 0) {
        return lastKnown;
      }

      const effectiveBaseUrl = resolveBaseUrl(context.baseUrl ?? configuredBaseUrl);
      const apiKey = resolveBearerKey(context);
      const headers: Record<string, string> = { Accept: "application/json" };
      if (apiKey) {
        headers.Authorization = `Bearer ${apiKey}`;
      }

      try {
        const response = await fetchImpl(buildModelsUrl(effectiveBaseUrl), {
          method: "GET",
          headers,
          signal: context.signal,
        });
        if (!response.ok) return lastKnown;

        const payload = (await response.json()) as unknown;
        const discovered = parseModelsPayload(payload);
        if (discovered.length === 0) return lastKnown;

        const checkedAt = now();
        lastKnown = discovered;
        lastCheckedAt = checkedAt;
        await context.publish({
          persist: {
            models: withProviderMetadata(discovered, effectiveBaseUrl),
            checkedAt,
          },
        });
        return discovered;
      } catch {
        return lastKnown;
      }
    },
  };
}

export default function nodecodeProviderExtension(pi: ExtensionAPI): void {
  pi.registerProvider(PROVIDER_ID, createNodecodeProviderConfig());
}
