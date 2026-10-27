# 🏠 HomeOps — The Autonomous Household Operations COO

> A team of open-source AI agents, reachable through Telegram, that runs the boring parts of a household: pantry, meals, shopping and budget.

Running a home means tracking what's in the fridge, what expires soon, what to cook, where groceries are cheapest, and whether the month's budget still holds. That mental load usually lands on one person. **HomeOps** splits it across specialised agents that work together like a virtual chief operating officer for the home. They talk to each other, ask before spending money, and message you first when something needs attention.

**Goals:** less food waste, lower grocery bills, less daily planning.

**Constraints:** runs **100% on open-weight models** (no proprietary APIs), targets the **Spanish market** (EUR, Mercadona, Carrefour, Dia, Lidl…), and is built as a **portfolio-grade** multi-agent system with evals and tracing.

---

## Table of contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [The agents](#the-agents)
4. [Models (open-source only)](#models-open-source-only)
5. [Tech stack](#tech-stack)
6. [Data model](#data-model)
7. [Project structure](#project-structure)
8. [Roadmap](#roadmap)
9. [Key design decisions & risks](#key-design-decisions--risks)
10. [Success metrics](#success-metrics)
11. [Getting started](#getting-started)

---

## Features

**📦 Inventory & Pantry**
- Snap a photo of a supermarket receipt → items are added to the pantry automatically
- Add / remove / consume items by chatting ("we finished the milk")
- Expiry dates estimated per product, with alerts before things go off
- Learns how fast you use staples and warns when they're running low

**🥗 Meal Planner & Nutrition**
- Weekly meal plans that use up expiring items first
- Respects each member's diet, allergies and dislikes
- Optional calorie / macro targets
- Turns the plan into a shopping list containing only what's missing

**🛒 Procurement & Price Comparison**
- Prices the shopping list across Spanish supermarkets
- Finds discounts, cheaper brands and sensible substitutions
- Builds an optimised cart (one store vs. split across stores)
- Always asks for approval in Telegram before finalising

**💶 Finance & Budget Auditor**
- Logs every receipt and approved cart as an expense, by category
- Tracks the monthly budget vs. actual spending and forecasts month-end
- Flags over-budget carts and suggests cheaper alternatives
- Sends weekly and monthly spending summaries

**⏰ Proactive by default**
- Daily expiry check, a Sunday meal-plan proposal, and a weekly budget digest, all sent to Telegram without you asking

---

## Architecture

```mermaid
flowchart TD
    U[👤 Household members<br/>Telegram] -->|messages, receipt photos,<br/>button taps| BOT[Telegram Bot<br/>python-telegram-bot]
    BOT --> API[FastAPI<br/>webhook + REST]
    SCHED[⏰ APScheduler<br/>daily / weekly jobs] --> API

    API --> SUP{{"HomeOps COO<br/>(LangGraph supervisor)"}}

    SUP --> INV[📦 Inventory &<br/>Pantry Agent]
    SUP --> MEAL[🥗 Meal Planner &<br/>Nutrition Agent]
    SUP --> PROC[🛒 Procurement &<br/>Price Agent]
    SUP --> FIN[💶 Finance &<br/>Budget Agent]

    INV --> T1[Pantry tools<br/>Receipt parser]
    MEAL --> T2[Recipe / nutrition tools]
    PROC --> T3[PriceProvider adapters<br/>Mercadona · Mock · …]
    FIN --> T4[Expense & budget tools]

    T1 & T2 & T3 & T4 --> DB[(PostgreSQL<br/>+ pgvector)]
    SUP -. checkpoints .-> DB

    subgraph LOCAL[Local model server]
        LLM[Ollama / vLLM<br/>Qwen3 · Qwen-VL · bge-m3]
    end
    INV & MEAL & PROC & FIN & SUP -.-> LLM

    SUP -. traces .-> LF[Langfuse<br/>self-hosted]
```

### How it works

- **Supervisor + specialists.** A LangGraph supervisor node (the "COO") reads each request and routes it to one or more specialist agents. Agents can hand work to each other through the supervisor. For example, Meal Planner → Procurement → Finance for "plan my week and order what's missing".
- **Shared typed state.** All agents read and write a `HouseholdState` (Pydantic / `TypedDict`) holding the current request, pantry snapshot, draft plan, draft cart, budget status and pending approvals.
- **Durable conversations.** A Postgres checkpointer persists graph state per household thread, so conversations survive restarts and can pause for days.
- **Human-in-the-loop.** Anything that spends money or changes the budget triggers a LangGraph `interrupt()`. The user gets Telegram inline buttons (✅ Approve / ✏️ Edit / ❌ Reject) and the graph resumes from the answer.
- **Proactivity.** APScheduler jobs start graph runs on a schedule (expiry scan, weekly plan, budget digest) and post the results to the household chat.
- **LLM for language, code for maths.** Models handle understanding, extraction and planning. Cart optimisation, unit-price comparison and budget arithmetic are deterministic Python.

---

## The agents

| Agent | Responsibility | Tools | Outputs |
|---|---|---|---|
| **HomeOps COO** (supervisor) | Understand intent, route to specialists, combine answers, request approvals | `route`, `ask_user_approval` | Final reply to user, task hand-offs |
| **📦 Inventory & Pantry** | Keep an accurate pantry with expiry dates and usage patterns | `parse_receipt_image`, `add_items`, `consume_item`, `remove_item`, `list_pantry`, `get_expiring(days)`, `estimate_expiry`, `low_stock_report` | Updated pantry, expiry alerts, low-stock list |
| **🥗 Meal Planner & Nutrition** | Weekly plans that minimise waste and meet dietary goals | `get_expiring`, `get_member_profiles`, `search_recipes`, `compute_nutrition`, `save_meal_plan` | Meal plan, recipes, shopping-list delta |
| **🛒 Procurement & Price** | Turn a shopping list into the cheapest acceptable cart | `search_products(store, query)`, `match_product` (pgvector), `get_price_history`, `suggest_substitutes`, `optimise_cart` | Priced cart per store, substitutions, savings report |
| **💶 Finance & Budget** | Track spending vs budget and push back when needed | `log_expense`, `categorise`, `get_budget_status`, `forecast_month`, `check_cart_against_budget` | Budget status, warnings, monthly report, suggestions |

### Agent details

- **Receipt parsing:** the photo goes to a local vision model (Qwen-VL), which returns a JSON-schema-constrained list of `{name, quantity, unit, price, store, date}`. Low-confidence results fall back to classic OCR (PaddleOCR / docTR) followed by a text LLM. The user can confirm or correct items in chat.
- **Expiry estimation:** a curated shelf-life table (per category, fridge vs. pantry) comes first. The LLM is the fallback for unknown products, and estimates are flagged as such.
- **Price data (Spain):** each store sits behind a `PriceProvider` interface.
  - `MockPriceProvider`: deterministic fixtures for tests and demos
  - `MercadonaProvider`: Mercadona's public, unofficial web-shop JSON API (`tienda.mercadona.es/api`), cached and rate-limited
  - Later: Carrefour, Dia, Lidl, Alcampo adapters (scraping, respecting ToS / robots.txt)
- **Product matching:** a shopping-list item ("leche semidesnatada 1L") is embedded with bge-m3 and searched in pgvector against store catalogues. The top-k candidates are then picked by a small LLM using unit price and the user's brand preferences.

---

## Models (open-source only)

HomeOps uses **no proprietary/frontier APIs**. All models are open-weight and run locally.

| Role | Default | Bigger GPU | Notes |
|---|---|---|---|
| Supervisor & agents (tool calling) | `qwen3:8b` | `qwen3:14b` / `qwen3:32b` | Alternatives: Llama 3.x, Mistral Small |
| Cheap routing / extraction | `qwen3:4b` | `qwen3:8b` | Intent classification, light parsing |
| Receipt vision | `qwen2.5vl:7b` (or Qwen3-VL) | larger VL variant | OCR fallback: PaddleOCR / docTR |
| Embeddings | `bge-m3` | — | Strong on Spanish product names |
| Eval judge | largest local Qwen available | `qwen3:32b` | Used offline only |

**Serving:** [Ollama](https://ollama.com) for local development; [vLLM](https://github.com/vllm-project/vllm) for faster GPU serving. Both expose an **OpenAI-compatible API**, so the code uses one client (`langchain-openai` `ChatOpenAI(base_url=...)`). Changing servers or models only means editing `.env`.

**Hardware tiers (guideline):**

| Tier | Setup |
|---|---|
| CPU-only / laptop | `qwen3:4b` for everything, OCR fallback for receipts, slow but works |
| ~8 GB VRAM | `qwen3:8b` (Q4) + `qwen2.5vl:7b` loaded on demand |
| ~24 GB VRAM | `qwen3:14b`–`32b` (Q4) + VL model + vLLM |

**Keeping small models dependable:**
- Structured output through JSON-schema / grammar-constrained decoding, validated with Pydantic and retried on failure
- Few, well-described tools per agent (narrow agents beat one mega-agent)
- Deterministic code for all arithmetic and optimisation
- Every prompt is versioned and covered by an eval set (see Phase 6)

---

## Tech stack

| Layer | Choice |
|---|---|
| Language & tooling | Python 3.12, [uv](https://github.com/astral-sh/uv), ruff, mypy |
| Agent orchestration | LangGraph (supervisor graph, checkpointer, `interrupt()`) |
| LLM client | `langchain-openai` → Ollama / vLLM (OpenAI-compatible) |
| Models | Qwen3, Qwen-VL, bge-m3 (see above) |
| API | FastAPI |
| Chat interface | Telegram via `python-telegram-bot` |
| Database | PostgreSQL 16 + SQLAlchemy 2 + Alembic |
| Vector search | pgvector |
| Scheduling | APScheduler |
| Validation | Pydantic v2 |
| Observability | Langfuse (self-hosted), structured logging |
| Testing & evals | pytest, custom eval harness |
| Infra | Docker Compose (app, Postgres, Ollama, Langfuse), GitHub Actions CI |

---

## Data model

```mermaid
erDiagram
    HOUSEHOLD ||--o{ MEMBER : has
    HOUSEHOLD ||--o{ PANTRY_ITEM : stocks
    HOUSEHOLD ||--o{ MEAL_PLAN : plans
    HOUSEHOLD ||--o{ SHOPPING_LIST : needs
    HOUSEHOLD ||--o{ CART : orders
    HOUSEHOLD ||--o{ EXPENSE : spends
    HOUSEHOLD ||--o{ BUDGET : limits
    PRODUCT ||--o{ PRICE_SNAPSHOT : priced
    PRODUCT ||--o{ PANTRY_ITEM : instance_of
    SHOPPING_LIST ||--o{ CART : fulfilled_by
    CART ||--o| EXPENSE : becomes
```

| Table | Key fields |
|---|---|
| `households` | id, name, currency, telegram_chat_id, timezone |
| `members` | id, household_id, name, telegram_user_id, diet, allergies, dislikes, macro_targets |
| `products` | id, store, external_id, name, brand, category, unit, unit_size, embedding (vector) |
| `price_snapshots` | product_id, price, unit_price, promo, captured_at |
| `pantry_items` | id, household_id, product_id?, name, qty, unit, location, purchased_at, expires_at, expiry_estimated |
| `meal_plans` | id, household_id, week_start, meals (JSON), nutrition_summary |
| `shopping_lists` | id, household_id, items (JSON), source (plan / low-stock / manual) |
| `carts` | id, shopping_list_id, store_breakdown (JSON), total, savings, status |
| `expenses` | id, household_id, amount, category, store, date, source (receipt / cart) |
| `budgets` | id, household_id, month, category, limit |

---

## Project structure

```
homeops/
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── src/homeops/
│   ├── config.py              # settings (pydantic-settings)
│   ├── llm/                   # OpenAI-compatible client, structured-output helpers
│   ├── graph/                 # LangGraph: state, supervisor, routing, approvals
│   ├── agents/
│   │   ├── inventory.py
│   │   ├── meal_planner.py
│   │   ├── procurement.py
│   │   └── finance.py
│   ├── tools/                 # tool functions exposed to agents
│   ├── providers/             # PriceProvider interface + mercadona / mock / …
│   ├── vision/                # receipt parsing (VL model + OCR fallback)
│   ├── optimisation/          # deterministic cart optimiser, unit-price logic
│   ├── db/                    # SQLAlchemy models, repositories, Alembic migrations
│   ├── bot/                   # Telegram handlers, inline keyboards
│   ├── api/                   # FastAPI app, webhook
│   └── scheduler/             # proactive jobs
├── data/
│   └── shelf_life.csv         # expiry heuristics per category
├── evals/
│   ├── datasets/              # receipts, routing prompts, planning scenarios
│   └── run_evals.py
├── scripts/
│   ├── pull_models.sh
│   └── seed_demo.py
└── tests/
```

---

## Roadmap

> About 12 weeks part-time. Each phase ends with a demo-able **exit criterion**.

### Phase 0 — Foundations (week 1)
- [ ] Repo setup: uv, ruff, mypy, pre-commit, `.env.example`
- [ ] Docker Compose: Postgres + pgvector, Ollama, Langfuse
- [ ] `scripts/pull_models.sh` to fetch the default models
- [ ] `llm/` client wrapper (OpenAI-compatible) with latency / token logging and Langfuse tracing
- [ ] Structured-output helper: JSON-schema constrained call + Pydantic validation + retry
- [ ] Small tool-calling benchmark (20 prompts) to pick the default model size for your hardware
- [ ] GitHub Actions: lint + tests

**Exit:** `docker compose up` brings up the stack and a smoke test gets a valid structured response from the local model.

### Phase 1 — Inventory agent + Telegram (weeks 2–3)
- [ ] DB schema + Alembic migrations (households, members, products, pantry_items)
- [ ] Pantry tools: add / consume / remove / list / expiring
- [ ] Shelf-life table + `estimate_expiry`
- [ ] Receipt parsing: Qwen-VL → JSON items, OCR fallback, confirm/correct flow in chat
- [ ] Telegram bot: `/start` (create household), text messages, photo upload
- [ ] Inventory agent as a single-agent LangGraph graph

**Exit:** send a photo of a Mercadona receipt in Telegram → pantry updated with items and expiry dates; "what expires this week?" answers correctly.

### Phase 2 — Supervisor graph + Meal Planner (weeks 4–5)
- [ ] `HouseholdState` and the supervisor/router node
- [ ] Postgres checkpointer, one thread per household
- [ ] Member profiles (diet, allergies, dislikes, targets) via chat
- [ ] Meal Planner agent: expiring-first planning, constraint checks, nutrition summary
- [ ] Shopping-list delta (plan ingredients − pantry)

**Exit:** "plan my week" returns a 7-day plan that uses expiring items, follows every allergy, and outputs a shopping list.

### Phase 3 — Procurement & price comparison (weeks 6–7)
- [ ] `PriceProvider` interface + `MockPriceProvider`
- [ ] `MercadonaProvider` (catalogue sync, caching, rate limiting)
- [ ] Product catalogue embeddings (bge-m3) in pgvector + matching pipeline
- [ ] Substitution logic (brand / size / category)
- [ ] Deterministic cart optimiser (cheapest single store vs. split, with a "max stores" setting)
- [ ] Approval flow: `interrupt()` + Telegram inline buttons

**Exit:** a shopping list becomes a priced cart with substitutions and a savings figure, approved or edited in chat.

### Phase 4 — Finance & Budget Auditor (week 8)
- [ ] Expenses + budgets tables; log receipts and approved carts automatically
- [ ] Categorisation (rules first, LLM fallback)
- [ ] Budget status + month-end forecast
- [ ] Guardrail edge in the graph: every cart goes through Finance before approval
- [ ] Monthly report (text + simple chart image)

**Exit:** a cart that would exceed the budget is flagged before approval, with a cheaper alternative cart offered.

### Phase 5 — Proactivity & multi-member households (week 9)
- [ ] Scheduler jobs: daily expiry alert, Sunday meal-plan proposal, weekly budget digest, low-stock reminders
- [ ] Multiple members per household (Telegram group support), per-member preferences
- [ ] Quiet hours and notification settings

**Exit:** with no user prompt, the household chat gets a Sunday plan + cart proposal and a mid-week expiry nudge.

### Phase 6 — Evals, observability & hardening (weeks 10–11)
- [ ] Eval datasets and metrics:
  - Receipt extraction: item-level precision/recall, price accuracy (≥ 30 labelled Spanish receipts)
  - Supervisor routing accuracy (≥ 100 labelled requests)
  - Meal plans: hard-constraint adherence (allergies = 100%), expiring-item usage rate, LLM-as-judge quality score (local judge model)
  - Product matching: precision@1 against a labelled set
- [ ] `evals/run_evals.py` in CI with regression thresholds
- [ ] Langfuse dashboards: latency, tokens, failures per agent
- [ ] Prompt-injection defence for untrusted inputs (receipt text, scraped product data): treat them as data, never instructions
- [ ] Rate limiting, input size limits, error handling and retries

**Exit:** evals run in CI and a single command prints a report card per agent.

### Phase 7 — Demo & stretch goals (week 12+)
- [ ] Seeded demo household (`scripts/seed_demo.py`) + mock prices for a reproducible demo
- [ ] Demo video / GIF of the full flow (receipt → plan → cart → budget)
- [ ] Architecture write-up / blog post, with eval results
- [ ] Stretch: ⚡ Energy & utilities agent (bill parsing, PVPC hourly price tips for Spain)
- [ ] Stretch: 🔧 Maintenance scheduler agent (recurring tasks, reminders)
- [ ] Stretch: more Spanish stores, WhatsApp channel, lightweight web dashboard

---

## Key design decisions & risks

| Topic | Decision / mitigation |
|---|---|
| **No official supermarket APIs** | Adapter pattern; mock provider by default; caching and polite rate limits; respect ToS / robots.txt; the system stays useful with mock or manual prices |
| **Small open models are weaker at tool use** | Narrow agents with few tools, constrained JSON decoding, Pydantic validation + retry, deterministic code for all maths, evals that catch regressions |
| **Hardware limits** | Documented model tiers (CPU / 8 GB / 24 GB); every model configurable via `.env`; small model for routing, bigger only where needed |
| **Latency of local models** | Route cheap tasks to small models; cache product matches and price lookups; long jobs run in the background with Telegram progress messages |
| **Spending money autonomously** | Never. Every cart / budget change needs explicit human approval via `interrupt()` |
| **Untrusted inputs (receipts, web data)** | Treated as data only; structured extraction; no tool calls triggered directly from extracted text |
| **Privacy** | Fully local: models, database and tracing (self-hosted Langfuse). No household data leaves the machine |

---

## Success metrics

| Metric | How it's measured | Target |
|---|---|---|
| Food waste | Pantry items that expired unused / month | −30% vs. first month |
| Grocery spend | Monthly spend vs. baseline month | −10% |
| Budget adherence | Months finished within budget | ≥ 80% |
| Receipt extraction | Item-level F1 on eval set | ≥ 0.90 |
| Routing accuracy | Supervisor eval set | ≥ 95% |
| Allergy safety | Plans violating a hard constraint | 0 |

---

## Getting started

> ⚠️ The project is in the planning phase; the commands below describe the intended setup.

```bash
# 1. Clone and install
git clone <repo-url> homeops && cd homeops
uv sync

# 2. Configure
cp .env.example .env   # then fill in the values below

# 3. Start infrastructure (Postgres + pgvector, Ollama, Langfuse)
docker compose up -d

# 4. Pull the open-source models
ollama pull qwen3:8b
ollama pull qwen2.5vl:7b
ollama pull bge-m3

# 5. Run migrations and the app
uv run alembic upgrade head
uv run homeops serve
```

`.env` variables:

```dotenv
LLM_BASE_URL=http://localhost:11434/v1   # Ollama (or vLLM) OpenAI-compatible endpoint
LLM_MODEL=qwen3:8b
ROUTER_MODEL=qwen3:4b
VISION_MODEL=qwen2.5vl:7b
EMBED_MODEL=bge-m3
TELEGRAM_BOT_TOKEN=...                   # from @BotFather
DATABASE_URL=postgresql+psycopg://homeops:homeops@localhost:5432/homeops
LANGFUSE_HOST=http://localhost:3000
PRICE_PROVIDERS=mock,mercadona
```

---

## License

MIT (planned).
