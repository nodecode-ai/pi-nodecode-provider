# pi-nodecode-provider

Provider extension for the [Pi coding agent](https://pi.dev/) that connects Pi to [Nodecode Cyber v1](https://nodecode.ai/cyber) (`nodecode-cyber-v1`), operated by Foresight Labs (based in the EU, Netherlands) with architectural [Zero Data Retention](https://nodecode.ai/zero-data-retention).

## Why Cyber v1 in Pi

- **1M context, 128K output:** Run long agent loops over full repositories without premature truncation.
- **Architectural Zero Data Retention:** Prompts and responses stay in volatile memory only - zero prompt logging, zero training.
- **Cache-optimized pricing:** `$0.33/M` input, `$0.009/M` cached input (`$0.036/M` above 256K context), `$1.32/M` output. See [Pricing](https://nodecode.ai/docs/pricing) for current weekday and weekend rates.
- **Zero startup blocking:** Registers verified defaults immediately for offline startup and refreshes model metadata lazily from `GET https://api.nodecode.ai/v1/models` with Pi's persisted model store.
- **Reasoning + tool calls:** Maps Cyber v1's reasoning stream (`delta.reasoning`), `max_tokens`, and thinking effort levels (`low`, `high`, `max`) directly onto Pi's `openai-completions` implementation.

## Install

```bash
pi install npm:pi-nodecode-provider
```

Or try it for a single session without modifying settings:

```bash
pi -e npm:pi-nodecode-provider
```

The extension has a page in the Pi gallery: [pi.dev/packages/pi-nodecode-provider](https://pi.dev/packages/pi-nodecode-provider).

## Authenticate

Create a `sk-nc-...` API key at [nodecode.ai/account/keys](https://nodecode.ai/account/keys) (or provision one programmatically via crypto/x402 with the [agent onboarding guide](https://nodecode.ai/skill.md)), then export it:

```bash
export NODECODE_API_KEY="sk-nc-..."
```

You can also store the key under `"nodecode"` in `~/.pi/agent/auth.json`.

## Usage

```bash
pi --model nodecode/nodecode-cyber-v1
```

Or switch interactively inside Pi:

- `/model` and select `nodecode / Cyber v1`
- `/thinking` to toggle reasoning or pick an effort level (`low`, `high`, `max`)

Full endpoint and wire documentation: [nodecode.ai/docs/cyber](https://nodecode.ai/docs/cyber).

## Configuration

| Environment variable | Default | Description |
| --- | --- | --- |
| `NODECODE_API_KEY` | - | Your Nodecode API key (`sk-nc-...`) |
| `NODECODE_BASE_URL` | `https://api.nodecode.ai/v1` | Optional OpenAI-compatible base URL override |

Standard `~/.pi/agent/models.json` `modelOverrides` and `baseUrl` settings compose cleanly over this provider.

## Development

```bash
npm install
npm run typecheck
npm test
```

## License

MIT - Copyright (c) 2026 Foresight Labs.
