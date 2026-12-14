# Settings State

The `state/settings.rs` module manages application settings.

## SettingsState

```rust
pub struct SettingsState {
    pub api_base_url: Option<String>,
    pub model_id: String,
    pub provider: String,      // "local" | "openai"
    pub openai_model: String,
    pub agent: String,         // "builtin" | "claude_code" | "codex" | "cursor"
    // ... hf_token, theme, system_prompts
}
```

`agent` is the headless CLI picker (not the model provider). Pick it from the
composer **+** menu (or click the Agent row in Settings to cycle). Non-builtin
values are sent on `POST /graph/{id}/send` and spawn that CLI
(`app/harness/agents.py`).

See [Agent CLIs](../../guides/agent-clis.md).

## Related Documentation

- [State Management](../../architecture/state.md)
- [Persistence](../persistence/settings.md)
- [Agent CLIs](../../guides/agent-clis.md)

