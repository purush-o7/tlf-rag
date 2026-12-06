# Config & Secrets — DB-backed, encrypted, frontend-updatable

> **Goal (owner):** stop reading API keys/config from env. Store all configuration in the **database,
> encrypted** under a single master key (in env), with **one class** that decrypts and serves them by
> default, and make it **updatable from the frontend** — no redeploy, no env edits.
> **Status:** existing encryption checked ✅. This is the plan; not built yet.

---

## What already exists (good foundation — reuse it)

- **`app/utils/crypto.py`** — the single encrypt/decrypt module. Fernet (AES-128-CBC + HMAC),
  `MultiFernet` with a **comma-separated `ENCRYPTION_KEY`** (first key encrypts, all tried for
  decrypt → **key rotation built in**). `encrypt(str) -> token`, `decrypt(token) -> str`.
- **Master key lives in env, never in the DB** — the module's docstring states this explicitly. This
  is the correct, non-negotiable security posture (see guardrail below).
- **Secrets-at-rest pattern already in use** — `broker_credentials.api_key_enc` / `api_secret_enc`
  are Fernet ciphertext; `kite_service` encrypts on save, decrypts on use.

**So the "one class responsible for encrypt/decrypt" already exists.** What's missing is a **config
store** + a **service that serves decrypted config app-wide** + **admin endpoints** to edit it.

## What's missing (the gap to the goal)

1. **App-level keys still come from env** (`app/core/settings.py`): `openai_api_key`,
   `anthropic_api_key`, `telegram_bot_token`, `telegram_webhook_secret`, `kite_api_key/secret`, etc.
   These are read from env, not the DB, and can't be changed without a redeploy.
2. **No `app_config` table** and **no admin-config endpoint** exist yet.
3. **No single ConfigService** — callers read `settings.openai_api_key` directly instead of asking a
   central provider that decrypts transparently.

---

## Proposed design

```
                       ENCRYPTION_KEY (env, master — never in DB)
                                     │
   frontend  ──PUT /admin/config──▶  ConfigService  ──uses──▶  crypto.encrypt/decrypt
   (admin UI)                        │  • load rows from app_config (central table)
   GET /admin/config (masked)        │  • decrypt secret values transparently
                                     │  • in-memory cache + Redis pub/sub invalidation
                                     │  • fall back to env settings for unset/bootstrap keys
                                     ▼
        callers ask ConfigService.get("openai_api_key")  ← decrypted plaintext, by default
        (RAG embedding-service layer, AI agent, Telegram, etc.)
```

### 1. `app_config` table (central — app-wide)

| Column | Type | Notes |
|---|---|---|
| `key` | `str` unique | e.g. `openai_api_key`, `voyage_api_key`, `embedding_provider` |
| `value_enc` | `str \| None` | Fernet ciphertext (for secrets) via `crypto.encrypt` |
| `value` | `str \| None` | plaintext (for non-secret config, e.g. `embedding_provider`) |
| `is_secret` | `bool` | secret → stored in `value_enc`, masked in API responses |
| `updated_by` | `uuid` | audit |
| timestamps | | `created_at` / `updated_at` |

Central, not per-tenant — provider keys are global. (Per-tenant overrides can be added later as a
second table if needed.)

### 2. `ConfigService` — the single provider (the "one class")

- `get(key) -> str | None` — returns the **decrypted** value (secret) or plaintext (config), with an
  **env fallback** so nothing breaks during migration and bootstrap keys keep working.
- Loads all rows once, caches in memory; **invalidates on update** via Redis pub/sub (instant across
  all API/worker processes) — or a short TTL as a simpler first cut.
- Everything app-wide asks `ConfigService`, not `settings`, for keys. `crypto.py` stays the only
  place that touches Fernet.

### 3. Admin endpoints (frontend-updatable)

- `GET /api/admin/config` — list config; **secret values masked** (`sk-…abcd`).
- `PUT /api/admin/config/{key}` — set a value; **encrypts if `is_secret`** via `crypto.encrypt`,
  then publishes a cache-invalidation event. Superadmin-permission-gated + audited.
- Frontend: an **Admin → Settings / Integrations** page to view + update provider keys and app
  config without touching env or redeploying.

---

## ⚠️ Security guardrail — the master key stays in env (not the DB)

The **`ENCRYPTION_KEY` (master) must remain in env/KMS, never stored in the database.** If the master
key lived in the same DB as the ciphertext, an attacker with DB access would have both the lock and
the key — encryption would be pointless. `crypto.py` already enforces this by design.

So the "store it in the DB / update from the frontend" goal applies to the **config values &
provider keys** — those move to the DB, encrypted, and are frontend-editable. The **master key is the
one thing that stays in env.**

**Master-key rotation is still possible without a painful redeploy**, thanks to `MultiFernet`:
1. add a new key to the front of the env `ENCRYPTION_KEY` list,
2. run a re-encrypt job (decrypts with any old key, re-encrypts with the new primary),
3. drop the old key.
This is an **ops action** (env + a job), not a frontend button — flagged as the single exception, for
the security reason above.

### What moves to the DB vs stays in env

| Move to DB (encrypted, frontend-editable) | Stays in env (root of trust / bootstrap) |
|---|---|
| `openai_api_key`, `voyage_api_key` (new), `anthropic_api_key` | **`ENCRYPTION_KEY`** (master) |
| `telegram_bot_token` / `_username` / `_webhook_secret` | `central_db_*` (DB creds — needed to *reach* the DB) |
| app config: `embedding_provider`, `default_llm_model`, `ai_daily_budget_usd`, `knowledge_min_score`, feature flags | `redis_*`, `secret_key` (JWT signing root) |

Reason for the split: you can't read or decrypt DB-stored config until you've first connected to the
DB and loaded the master key — those two are the bootstrap chicken-and-egg and must stay in env.

---

## Open questions (for the plan)

- **Scope:** central app-wide config only, or per-tenant overrides too? *(Recommend: central now,
  per-tenant later if needed.)*
- **Which keys move first:** the provider keys (OpenAI/Voyage/Anthropic/Telegram) — confirm the list.
- **Master-key rotation UX:** accept it stays an ops action (env + re-encrypt job)? *(Recommended —
  storing the master key in the DB defeats the encryption.)*
- **Cache invalidation:** Redis pub/sub (instant across workers) vs short TTL. *(Recommend pub/sub.)*

---

## Decision — Config/Secrets

- ☑ **Reuse `crypto.py`** (Fernet/MultiFernet) as the single encrypt/decrypt authority — already exists
- ☐ **Build `app_config` table + `ConfigService`** (decrypt-and-serve, env fallback, cache invalidation)
- ☐ **Admin endpoints + frontend Settings page** to edit config/keys without redeploy
- ☑ **Master key stays in env** (not DB); rotation via MultiFernet re-encrypt job *(security-locked)*
- ☐ Confirm the move-to-DB key list + central-vs-per-tenant scope

**Status:** existing encryption verified and is a solid base. Design above is the proposal — owner to
confirm the open questions, then we build. Logged in `DECISIONS.md`.
