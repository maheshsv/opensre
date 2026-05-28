# Why OpenSRE Moved Off LangChain / LangGraph / LangSmith

> **Personal learning notes.** Captures what each tool does, why teams adopted them, the failure modes that emerged at scale, and what OpenSRE adopted in their place.
>
> Not a hit-piece on LangChain — these tools have legitimate value when the use case fits. The point is to understand the trade-offs honestly so the next architectural decision is informed.

---

## 0. TL;DR

| Original | What it does | Why OpenSRE moved off | What replaced it |
|---|---|---|---|
| **LangChain** | LLM framework — wrappers, prompts, chains, agents, memory, retrievers | Leaky abstractions over the LLM provider; heavy dependency surface; control over tool schemas matters too much to delegate to a wrapper | Direct provider SDKs + custom adapters in [`app/services/agent_llm_client.py`](../app/services/agent_llm_client.py) |
| **LangGraph** | State-machine orchestrator on top of LangChain — nodes + edges + cycles for agentic workflows | Control flow encoded in the topology; adding behaviors required new nodes + edges; back-and-forth between states became combinatorial | Pure-functional 4-stage pipeline ([`app/pipeline/pipeline.py`](../app/pipeline/pipeline.py)) + ReAct loop ([`app/agent/investigation.py`](../app/agent/investigation.py)) |
| **LangSmith** | LangChain's hosted tracing/eval platform | Vendor lock-in, per-trace pricing, data residency concern, tightly coupled to LangChain's instrumentation | `@traceable` decorator + Sentry + idempotent capture in [`app/utils/tracing.py`](../app/utils/tracing.py) |

The migration is enforced by a regression test ([`tests/test_removed_architecture_references.py`](../tests/test_removed_architecture_references.py)) that fails the build if any of the three names reappear in the repo.

---

## 1. LangChain — the kitchen-sink framework

### 1.1 What it is

LangChain was released by Harrison Chase in October 2022, weeks after ChatGPT launched. It rapidly became the default Python framework for building LLM applications. By 2024 it had 700+ integrations, 70K+ GitHub stars, and was the de-facto skeleton many startups built on.

### 1.2 What it provides

A layered abstraction stack:

```text
┌──────────────────────────────────────────────────────────────┐
│  Agents       (LLM + tool-calling loop)                       │
├──────────────────────────────────────────────────────────────┤
│  Chains       (sequence of LLM calls + transformations)       │
├──────────────────────────────────────────────────────────────┤
│  Memory       (conversation history abstractions)             │
├──────────────────────────────────────────────────────────────┤
│  Retrievers   (RAG: vector store wrappers + doc loaders)      │
├──────────────────────────────────────────────────────────────┤
│  Prompts      (templates + few-shot examples)                 │
├──────────────────────────────────────────────────────────────┤
│  LLM wrappers (uniform interface across OpenAI / Anthropic /  │
│                Bedrock / Cohere / Ollama / 100+ providers)    │
└──────────────────────────────────────────────────────────────┘
```

The pitch: write once, swap providers freely, get RAG/agents/memory for free.

### 1.3 Why early adopters loved it

- **Demo velocity.** You could go from blank page to working chatbot in 30 lines.
- **Provider abstraction.** Swap `ChatOpenAI` for `ChatAnthropic` with one import change.
- **Off-the-shelf agents.** `AgentExecutor` gave you tool-using LLMs without writing the loop.
- **Massive ecosystem.** 700+ integrations meant *somebody* had wrapped the thing you needed.

### 1.4 The pain points that emerged at production scale

These started showing up in 2023–2024 as teams moved from demos to real workloads:

#### a) Leaky abstractions

The "uniform interface" hides provider-specific features that turn out to matter:

- Anthropic's prompt caching needs explicit `cache_control` blocks. LangChain's wrapper either skipped them or hid them behind opaque kwargs.
- OpenAI's structured output (JSON mode, function calling, tools) has subtly different semantics from Anthropic's tool use. The wrapper papered over differences that broke at runtime.
- Streaming, token counting, and cost reporting differed per provider; the wrapper picked one and the others were second-class.

When the abstraction breaks, you need the provider SDK anyway — so you have *both* dependencies.

#### b) Tool-schema fragility

A subtle but devastating issue for agentic systems: every LLM invoke ships *all* available tools' input schemas. One malformed schema (e.g. JSON Schema draft-07 nullable types that Anthropic rejects) breaks the whole call. LangChain's `@tool` decorator inferred schemas from Python type hints — convenient, but the inferred schema sometimes wasn't valid against a specific provider.

OpenSRE's docs even call this out explicitly:

> *"Investigation tool schemas: any provider-specific JSON Schema quirks (e.g. draft-07 nullable types) must be normalized in the **provider adapter**, not in the tool — all available tools ship together on every invoke."* — [docs/investigation-tool-calling.md](../docs/investigation-tool-calling.md)

You can't enforce that invariant cleanly through LangChain's tool wrapper.

#### c) Dependency surface

A bare `pip install langchain` pulls in 50+ transitive dependencies. For a runtime that needs to deploy to Lambda, Vercel, EC2-micro, or containerized environments, that's:

- Slower cold starts
- Larger container images
- More CVEs to patch
- More breaking changes to absorb (LangChain ships breaking changes regularly)

#### d) Breaking changes

Between late 2023 and 2024, LangChain split into `langchain-core`, `langchain-community`, and provider-specific packages (`langchain-openai`, `langchain-anthropic`, …). Each release migration cost teams real engineering time. The split was the right move — but it taught teams that **the framework was the unstable layer**, not the provider SDKs underneath.

#### e) The "works in demo, painful in production" pattern

This is the most-cited critique on Hacker News and from production engineers. The framework's abstractions optimize for demo brevity, which means:

- Tracing what actually got sent to the LLM requires digging through framework internals
- Customizing one step (e.g. inject a guardrail before tool call) means subclassing internal classes
- Errors surface as framework-wrapped exceptions with stack traces that obscure the real cause

> *Sample sentiment from production teams (2024–2025):*
> *"LangChain is great for getting started. It's the wrong abstraction once you know what you're building."*

---

## 2. LangGraph — built to fix LangChain's agent limits

### 2.1 Why it was built

LangChain's `Chain` abstraction was strictly forward-flowing. Real agentic workflows need cycles: the agent decides what to do, runs a tool, observes the result, and *loops back* to decide again. LangChain shipped `AgentExecutor` to handle this but it was opinionated and hard to customize.

LangGraph (released early 2024) was the team's answer. It models agent flow as an explicit **state graph**:

- **Nodes** = computation steps (LLM call, tool call, decision)
- **Edges** = transitions between nodes
- **Conditional edges** = LLM-driven routing
- **Cycles** = supported, unlike Chain
- **State** = a TypedDict that flows through every node
- **Checkpoints** = persist state between turns (for human-in-the-loop, resumable agents)

### 2.2 What it provides over LangChain

```python
# LangGraph workflow shape (conceptual)
graph = StateGraph(MyState)
graph.add_node("plan", planner_node)
graph.add_node("execute_tool", tool_node)
graph.add_node("reflect", reflect_node)

graph.add_edge("plan", "execute_tool")
graph.add_conditional_edges(
    "execute_tool",
    routing_fn,  # LLM decides
    {"reflect": "reflect", "done": END, "retry": "plan"}
)
graph.add_edge("reflect", "plan")  # cycle back

app = graph.compile(checkpointer=PostgresCheckpointer(...))
```

This is genuinely more expressive than `AgentExecutor`. For *simple* graphs (4–6 nodes, 1–2 cycles), it works fine.

### 2.3 Where it breaks down (the arpitdhuriya critique, generalized)

LangGraph encodes **control flow into topology**. As behaviors grow, the topology grows. As topology grows, every concern below gets worse:

#### a) Adding a check requires graph surgery

To add a new troubleshooting branch — say "if the database is slow, also check the cache" — you need:

- A new node for the cache check
- A new conditional edge from the database-slow state
- An update to the routing function
- A new edge back to the main flow
- Tests for the new transitions

In a 30-node graph, this is invasive. In a 100-node graph, you're maintaining a state machine you wouldn't have hand-engineered if asked.

#### b) "Back and forth between states" becomes combinatorial

Real troubleshooting workflows need:

- Re-running a check with different parameters
- Asking the user for input mid-flow
- Collecting more evidence and re-evaluating a prior decision
- Partial replays of earlier nodes with new context

In a naïve LangGraph setup, each of these is *another back-edge in the topology*. The graph rapidly looks less like a workflow and more like a tangled state machine.

A 10-node graph with full back-edges has 100 possible transitions. A 20-node graph has 400. You can't reason about all of them.

#### c) The LLM ends up fighting the graph

The whole point of an agentic system is that the LLM picks what to do next. LangGraph's conditional edges let the LLM route — but only between *pre-declared* options. If the right answer isn't in the topology, the LLM can't pick it.

Result: every "the LLM should do X" wish becomes an architecture change.

#### d) Debugging is hard because state mutates across nodes

LangGraph nodes return state updates that are merged. To debug a wrong final answer, you have to inspect mid-graph snapshots and figure out which node corrupted which field. Compare this to a pure-functional pipeline where every stage's output is a deterministic diff.

#### e) Tight coupling to LangChain

LangGraph builds on LangChain. You can't escape the LangChain dependency surface, breaking changes, or schema-inference quirks. The "I'll just use LangGraph for orchestration but not LangChain" path doesn't really exist — they're sibling projects from the same team and assume each other.

---

## 3. LangSmith — the observability product

### 3.1 What it is

LangSmith is LangChain's hosted platform for:

- **Tracing** — every LLM call, prompt, response, tool invocation captured
- **Datasets** — collect examples for fine-tuning or eval
- **Evaluations** — score outputs against rubrics (LLM-as-judge or programmatic)
- **Prompt management** — versioned prompts, A/B testing

If you used LangChain, the integration was effectively `os.environ["LANGCHAIN_TRACING_V2"] = "true"` and traces appeared in their dashboard.

### 3.2 Why it was adopted

- **Zero-config tracing** for LangChain users
- **Good UI** for debugging agent loops
- **Eval framework** that didn't exist elsewhere when it launched
- **Free tier** that covered hobby/small projects

### 3.3 Pain points

#### a) Vendor lock-in

LangSmith's instrumentation is tightly coupled to LangChain's internals. Moving off LangChain means rebuilding tracing from scratch — which becomes one more reason teams *stay* on LangChain past the point of usefulness. Classic platform lock-in.

#### b) Data residency

Traces include full prompts and responses, which for OpenSRE means **investigation evidence + tool outputs + customer logs**. Sending all of that to a third-party cloud is a compliance non-starter for many enterprises (finance, healthcare, gov). LangSmith offered self-hosted in 2024 but only for enterprise pricing.

#### c) Pricing model

Per-trace pricing scales linearly with usage. For an agent that runs 10K investigations/month at 8 LLM turns + 12 tool calls each, you're looking at 200K+ traces/month. The economics get awkward.

#### d) Generic tracing tools work fine

Sentry, OpenTelemetry, Datadog APM, and Honeycomb all support custom spans. You don't need a LangChain-specific product to trace LLM calls — you need to instrument them yourself, which is one decorator + a few span attributes.

---

## 4. Industry context — this is a broader pattern

OpenSRE isn't alone. The pattern from 2024 onward:

| Phase | What teams did |
|---|---|
| **2023** | Adopted LangChain to ship demos fast |
| **Late 2023** | Hit the leaky-abstraction wall in production |
| **2024** | Split: some teams migrated to LangGraph (better orchestration); others started building thinner alternatives (DSPy, LlamaIndex agents, custom code) |
| **Late 2024 – 2025** | A wave of public migrations off the LangChain stack entirely — to direct provider SDKs + small custom orchestration |
| **2026 (now)** | "Thin orchestration, fat LLM" is the new default — let the LLM do the routing, keep your code as a stateless reducer |

The underlying realization: **as LLMs get better at planning and tool use, the orchestration framework matters less, and provider-SDK control matters more.**

---

## 5. OpenSRE's specific migration

### 5.1 Timeline

Per the Discord conversation (May 2026) and the regression test in the repo: the migration completed roughly **4 weeks before that conversation** — i.e. late April 2026.

The README still references a missing `AGENT_ARCHITECTURE.md` ("For the current code-level agent architecture after removing the old graph and chain framework layers, see AGENT_ARCHITECTURE.md") — so the migration ships, but the documentation update is partially in flight.

### 5.2 What was deleted

```python
# tests/test_removed_architecture_references.py
def test_removed_framework_names_do_not_reappear():
    removed = ("lang" + "graph", "lang" + "chain", "lang" + "smith")
    # ... asserts no occurrence of any of these strings, anywhere
```

The string-concatenation trick is so the test file itself doesn't trip its own assertion. Build fails if any of the three names reappear.

A second test confirms the old `app.nodes` package (the LangGraph-style node graph) was completely removed:

```python
def test_deleted_app_nodes_package_is_not_referenced_by_python_code():
    deleted_package = "app." + "nodes"
    # ... asserts no Python file imports from app.nodes
```

### 5.3 What replaced each layer

#### LangGraph → 4-stage pure-functional pipeline + ReAct loop

The orchestration is now linear and trivial:

```text
resolve_integrations → extract_alert → investigation_agent → deliver
```

Each stage is a pure function of `AgentState` returning a partial dict that gets merged in. The reducer is one function ([`_merge` in `app/pipeline/pipeline.py`](../app/pipeline/pipeline.py)). The whole orchestration code is a few hundred lines.

The *complexity* moved inside the `investigation_agent` stage, which is a ReAct loop ([`app/agent/investigation.py`](../app/agent/investigation.py)):

```text
loop while not terminated and turn < MAX_INVESTIGATION_LOOPS:
    1. LLM picks tools (capped by tool_budget per turn)
    2. ThreadPoolExecutor(10) runs them concurrently
    3. Append observations to messages
    4. Next turn: LLM has all prior evidence + can re-query anything
```

**Why this addresses every arpitdhuriya concern:**

| LangGraph pain | How the ReAct loop dissolves it |
|---|---|
| Adding a check requires graph surgery | Adding a tool is a 3-file PR with **zero** orchestration changes |
| Back-and-forth between states is combinatorial | Back-and-forth is just the LLM picking the same tool again next turn — no edges to draw |
| LLM fights the graph topology | LLM IS the topology; orchestration is a stateless reducer |
| State mutates across nodes; hard to debug | Pure-functional pipeline; every stage's output is a deterministic diff |
| Tight coupling to LangChain | No framework dependency — just direct provider SDKs |

#### LangChain → direct provider SDKs + provider adapters

Instead of `ChatAnthropic` / `ChatOpenAI` wrappers, OpenSRE uses the provider SDKs directly. One adapter per provider lives in [`app/services/agent_llm_client.py`](../app/services/agent_llm_client.py) and normalizes:

- Tool-call payload format (Anthropic vs. OpenAI vs. Bedrock have subtle differences)
- Schema validation quirks (e.g. Anthropic rejects draft-07 nullable types)
- Streaming event shapes
- Token counting and cost reporting

The control point is explicit and shallow. When a new provider quirk shows up, you fix it in one adapter file — not by upgrading a framework and praying.

#### LangSmith → `@traceable` + Sentry + idempotent capture

Tracing is now:

- `@traceable` decorator from `app.utils.tracing` on externally-visible orchestration helpers
- Sentry for error capture
- A subtle but important touch: `_SENTRY_CAPTURED_ATTR` in [`app/pipeline/runners.py:25-48`](../app/pipeline/runners.py) ensures the same exception isn't reported at every layer as it bubbles up. Each exception gets reported **exactly once**, no matter how many `@traceable` boundaries it crosses.

Cost: zero per trace. Vendor lock-in: none. Data residency: traces stay in the user's Sentry instance (which itself can be self-hosted).

---

## 6. Trade-offs and honest costs

This migration wasn't free. The trade-offs:

| What was lost | What it actually meant in practice |
|---|---|
| **Free tracing UI from LangSmith** | Sentry's UI is less LLM-specific but covers errors; lose some of the LLM-call-tree visualization unless OpenTelemetry is layered in |
| **Hot-swap LLM providers** | Each new provider requires writing an adapter; benefit is that the adapter is shallow and the team controls it |
| **Pre-built tool wrappers** | Tools must be authored directly against vendor SDKs; benefit is no inferred-schema surprises |
| **Cycle support for free** | Cycles are now ReAct iterations; benefit is that the LLM controls iteration, not the graph |

Net: migration cost was a few weeks of engineering, ongoing maintenance dropped meaningfully.

---

## 7. When you'd still pick LangChain / LangGraph

This isn't a "LangChain is bad" essay. Cases where the stack is still a reasonable choice:

| Scenario | Why LangChain/LangGraph fits |
|---|---|
| **Prototyping new ideas** | Demo velocity matters more than long-term control |
| **Internal tools with stable scope** | If you'll never customize the abstraction, the framework's structure is fine |
| **Heavy RAG with off-the-shelf retrievers** | LangChain's document loaders + vector store wrappers cover a lot of ground |
| **Team unfamiliar with LLM internals** | The framework provides scaffolding while the team learns |
| **Small graphs (<10 nodes, well-bounded)** | LangGraph's overhead is justified for genuinely graph-shaped problems |

The migration story applies when:

- The system is moving from demo → production
- You're paying recurring costs (LangSmith, framework upgrade time)
- Control over LLM specifics matters (prompt caching, structured output, custom tool schemas)
- The team has the bandwidth to own a thin custom layer

---

## 8. The deeper lesson

> **As LLMs get better, frameworks add less and abstract more away from you.**

LangChain made sense in 2023 when GPT-3.5 needed lots of scaffolding to do anything useful. By 2026, Claude Opus 4.7 and GPT-5 can plan, reason, and self-correct well enough that **the framework's "help" is mostly getting in the way**.

The pattern is general:

1. New capability arrives (LLMs) → framework appears (LangChain) to make it usable
2. Capability matures → framework's abstractions start hiding the parts that matter
3. Teams discover they need provider control more than they need framework convenience
4. Migration to thin orchestration becomes the modern default

Same arc as ORMs, web frameworks, and front-end libraries. It's not a moral failing of LangChain — it's a maturity curve.

---

## 9. Practical takeaway for your own projects

When evaluating whether to adopt or stay on a framework:

| Question | If yes → use a framework | If no → use direct SDKs + thin orchestration |
|---|---|---|
| Will you customize tool schemas, prompts, or LLM call shape? | | ✓ |
| Are you targeting production scale (10K+ invocations/month)? | | ✓ |
| Do you need data residency / on-prem deployment? | | ✓ |
| Is your team comfortable owning the orchestration layer? | | ✓ |
| Are you in pure prototype/demo mode? | ✓ | |
| Is your scope bounded and unlikely to evolve? | ✓ | |
| Does your team lack LLM-internals experience? | ✓ | |

OpenSRE answered "yes" to most of the bottom column — which is why the migration paid off.

---

## 10. References

- [OpenSRE README](../README.md) — references the missing `AGENT_ARCHITECTURE.md`
- [Pipeline orchestrator](../app/pipeline/pipeline.py) — replaces LangGraph
- [ReAct loop](../app/agent/investigation.py) — replaces LangChain agents
- [Provider adapters](../app/services/) — replace LangChain LLM wrappers
- [Tracing utilities](../app/utils/) — replace LangSmith
- [Regression test enforcing the migration](../tests/test_removed_architecture_references.py)
- [Tool-calling reference](../docs/investigation-tool-calling.md) — why tool schemas must live in adapters

---

*Last updated: 2026-05-28*
