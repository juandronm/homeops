# HomeOps: how it's built, and what the numbers say

HomeOps is a Telegram bot that runs a family's pantry, meal plans, grocery carts and monthly budget. It runs on one laptop with open-weight models only. This write-up explains the design choices and the eval results behind them. The [README](../README.md) covers features and setup.

## 1. The problem and the limits

A household's food logistics are many small, boring jobs: noting what was bought, noticing what goes off, deciding what to cook, finding where it's cheapest, and checking the month's spending. None of them is hard, but together they add up, and they usually fall on one person.

HomeOps takes those jobs on under four limits that shaped every decision:

| Limit | What it rules out | What it forced |
| --- | --- | --- |
| **Open-weight models only** | GPT, Claude and Gemini, and any frontier-quality tool use | Small models kept on a short leash: schema-constrained output, few tools per agent, code for every number |
| **One laptop, RTX 4060 with 8 GB VRAM** | Large models, and several models loaded at once | One text model (`qwen3:8b`) for every agent; the vision model swapped in only for receipts; embeddings on the CPU; an 8k-token context |
| **The Spanish market** | Ready-made grocery APIs (there are none) | Prices from Mercadona's public web-shop JSON, synced to Postgres; Spanish prompts, dates, euros and shelf labels (€/kg, €/l) |
| **Real money and real allergies** | Letting the model act on its own | Nothing is saved or spent without a ✅ tap; allergies are checked by code, never trusted to the model |

Everything is local (models, database and tracing), so no household data leaves the machine.

## 2. Architecture

```mermaid
flowchart LR
    TG[Telegram<br/>private chat or family group] <--> BOT[Bot process<br/>python-telegram-bot, long polling]
    JOBS[JobQueue<br/>expiry 09:00 · low stock 18:00<br/>Sunday plan + cart · budget digest<br/>price sync 08:00] --> BOT
    BOT --> SUP{{Supervisor<br/>one structured call: Route}}
    SUP --> INV[Inventory agent<br/>pantry · receipts]
    SUP --> MEAL[Meals agent<br/>profiles · plans · shopping list · cart]
    SUP --> FIN[Finance agent<br/>budgets · status · reports]
    INV & MEAL & FIN --> TOOLS[Tools: plain Python<br/>pantry, expiry, allergens,<br/>cart optimiser, budget maths]
    TOOLS --> PG[(Postgres + pgvector<br/>household data, Mercadona catalogue,<br/>conversation checkpoints)]
    SUP & INV & MEAL & FIN -.-> OLL[Ollama<br/>qwen3:8b · qwen2.5vl:7b · bge-m3]
```

**One process.** The bot uses long polling, so it needs no public URL, no webhook and no web server. Scheduled jobs run inside the same process on python-telegram-bot's JobQueue (APScheduler underneath). A job missed while the laptop slept or the bot was off runs once at the next start, up to 3 hours late.

**A supervisor and three specialists** (`src/homeops/graph/supervisor.py`). Each message runs `START → supervisor → inventory | meals | finance → END`. The supervisor is a single structured-output call that returns a `Route`. The router is told which agent answered last, so short follow-ups like «la entera» or «¿y mañana?» go back to it. If the router's answer can't be read, the message falls back to inventory. Each specialist is its own LangGraph subgraph with an `agent ⇄ tools` loop and only a handful of tools.

There are three agents, not the four first planned. Procurement became part of the meals agent: "plan the week" and "price the list" are one conversation, and a separate agent would have added a routing decision the router could get wrong.

**State that waits for people.** A receipt or a cart waiting for approval lives in the chat's saved conversation (`HouseholdState`, saved by LangGraph's `PostgresSaver`), so it survives restarts and can wait for days. LangGraph's `interrupt()` was planned for this, but a plain state field turned out simpler. A pending receipt takes over the chat: every message goes to inventory as a correction. A pending cart does not: the router is told a cart is waiting, so «quita el 3» goes to meals while «me he comido 2 yogures» still updates the pantry. The correction tools (`receipt_*`, `cart_*`) are offered to the model only while there is something to correct. A bare «sí» or «no» is answered by code at once, without calling the model.

**Code does the maths; the model does the language.** The cart optimiser, unit prices, budget status, forecast and every reply about money are plain Python. The model picks the tool and fills in arguments, and code checks those arguments against what the user actually said (`ground`). Section 3 covers this in detail.

**Models on 8 GB.** `qwen3:8b` stays loaded on the GPU for every text task, with thinking turned off (a short answer drops from ~8 s to 0.13 s). A receipt photo swaps in `qwen2.5vl:7b` (about 9 s each way). bge-m3 runs on the CPU and does product matching in pgvector. `OLLAMA_MAX_LOADED_MODELS=2` keeps it from pushing `qwen3:8b` out of memory, which had added ~4 s to every product search.

**Observability.** Every graph node is tagged with the agent's name, and every model call is traced to a self-hosted Langfuse under that name. One dashboard charts latency, tokens and errors per agent.

## 3. Keeping `qwen3:8b` dependable

<!-- outline -->
- Structured output: JSON schema + Pydantic + retry; choices as numbers (product matching, shelf-life category) so the model can't invent a product, price or shelf life
- `ground`: places, dates and amounts the user never said are dropped; "all of it" readings; pack-size arithmetic
- Retry nudges: a reply with no tool call gets one retry (Ollama ignores `tool_choice`); `stock_question` fallback
- Allergens checked by a keyword table of the EU allergens in Spanish, then send-back + retries; an unsafe plan is never shown
- Untrusted input (receipt lines, store names): flattened, `<`/`>` stripped, inside `<data>` blocks; the 3 injection cases
- Code writes every money reply

## 4. Eval results

<!-- outline -->
- One table: benchmark, size, metric, result, threshold (routing 97%, finance 100%, inventory 100%, product matching 93%, receipts 99.3% recall / 100% precision, meal plans 100% allergy-safe, tool calling 20/20)
- `evals/run_evals.py` report card; why model runs stay on the laptop and CI runs the scorers' unit tests
- What each eval caught (e.g. the «¿tengo huevos?» answer read from the receipt, the routing misses)

## 5. What didn't work, and the trade-offs

<!-- outline -->
- Meal plans: 25% shown no plan after the allergy retries; repeated dishes (3.3 per plan; judge mean 3.5)
- Receipts: «PATATA 3KG» bags misread; only 33% of receipts fully right, so the confirm-and-correct step stays
- Product matching misses (plantain for «plátanos»), bge-m3 being weak on one-word items, the word-match-first fix
- Latency: ~50 s per plan, ~19 s per receipt plus the model swap
- Known gaps: no quantities on the shopping list, held quiet-hours messages lost on restart, item names not merged («leche» vs «Leche entera»)

## 6. What's next

<!-- outline -->
- Stretch goals from the roadmap (energy and PVPC prices, maintenance reminders, more stores, WhatsApp, a web dashboard)
- What a 24 GB GPU would change (`qwen3:14b`, both models loaded at once, vLLM)
