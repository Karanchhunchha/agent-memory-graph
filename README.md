# 🧠 Agent Memory Graph

[![CI](https://github.com/Karanchhunchha/agent-memory-graph/actions/workflows/ci.yml/badge.svg)](https://github.com/Karanchhunchha/agent-memory-graph/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)

**Long-term memory for AI agents** — episodic, semantic and procedural memories that decay, reinforce, consolidate and recall through a graph. Pure Python, zero dependencies, no API key, works offline.

Most agent demos forget everything between sessions, or dump the whole chat history into the prompt. Human memory does neither: important things stick, trivia fades, repeated experiences become knowledge, and one memory cues another. This library implements that loop in ~400 readable lines you can actually use and extend.

## ✨ Features

- **Three memory types** — episodic (what happened), semantic (facts), procedural (how-to), mirroring cognitive architecture
- **Hybrid recall** — `score = 0.6·relevance + 0.25·importance + 0.15·recency-strength`, with an `explain()` for every result
- **Spreading activation** — memories auto-link on shared entities/tokens; recall traverses the graph so related memories surface even without keyword overlap
- **Ebbinghaus decay** — exponential forgetting with importance-scaled half-life; critical memories (importance ≥ 0.9) are never auto-forgotten
- **Reinforcement** — recalled memories strengthen and reset their decay clock (the testing effect)
- **Consolidation** — repeated episodic memories merge into one semantic memory, like sleep consolidating the day
- **LLM-ready context** — `context_block()` formats recall with type/source/importance provenance, char-budgeted
- **CLI + JSON persistence** — inspect and curate an agent's memory from the terminal

## 🚀 Quickstart

```bash
git clone https://github.com/Karanchhunchha/agent-memory-graph
cd agent-memory-graph
python examples/demo.py
python -m unittest discover -s tests -v   # 23 tests
```

```python
from agent_memory import MemoryStore, recall, context_block

store = MemoryStore()
store.add("Karan builds AI agents with RAG, MCP and multi-agent systems",
          type="semantic", importance=0.9, tags=["skills"])
store.add("Studied subnetting and TCP/IP in Block 2 today", importance=0.6)

for r in recall(store, "what does Karan build?"):
    print(f"{r.score:.3f} [{r.memory.type.value}] {r.memory.content}")

print(context_block(recall(store, "exam preparation")))  # paste into your prompt
store.consolidate()   # repeated experiences -> semantic knowledge
store.forget()        # prune decayed trivia
store.save("memories.json")
```

CLI:

```bash
python -m agent_memory --db memories.json add "User prefers Hindi first" --type semantic --importance 0.9
python -m agent_memory --db memories.json recall "user preference" --context
python -m agent_memory --db memories.json stats
```

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Agent observation] --> B[Memory<br/>type · importance · entities]
    B --> C[Auto-link graph<br/>shared entities / tokens]
    C --> D[(MemoryStore<br/>JSON persistence)]
    Q[Query] --> E[Hybrid recall<br/>relevance + importance + recency]
    D --> E
    E --> F[Spreading activation<br/>linked neighbours]
    F --> G[Context block for LLM]
    E -->|reinforce| D
    D --> H[Consolidate / Forget]
```

## 🧮 How recall ranks

| Signal | Weight | Why |
|---|---|---|
| Relevance (token/entity/tag overlap) | 0.60 | Answer the question asked |
| Importance (0–1, caller-set) | 0.25 | Identity & preferences outrank trivia |
| Decayed strength | 0.15 | Recent, reinforced memories surface first |

Weights are a parameter (`recall(..., weights=(...))`) — tune per agent.

## 📦 Use it in your agent

```python
def agent_turn(store, user_msg, llm):
    memories = context_block(recall(store, user_msg, k=5))
    reply = llm(f"{memories}\n\nUser: {user_msg}")
    store.add(f"User said: {user_msg}", importance=0.5)
    return reply
```

## ⚠️ Limitations (honest)

- Relevance is lexical, not embedding-based — pair with your vector store for semantic search, or swap `_relevance` for embeddings.
- Entity extraction is heuristic (capitalised phrases, handles, tags), not NER.
- Single-process JSON store; for multi-agent/shared memory use a database backend behind the same API.

## 🗺️ Roadmap

- [ ] Optional embedding relevance (bring your own embedder)
- [ ] SQLite backend + concurrent writers
- [ ] Memory summarisation hooks (LLM consolidation)
- [ ] Benchmark: recall precision vs flat history stuffing

## 👤 Author

**Karan Chhunchha** — aspiring AI engineer (M.Sc. CA & IT, HNGU) building agents, RAG and harness engineering in public.
[GitHub](https://github.com/Karanchhunchha) · [Website](https://karanchhunchha.in) · [Blog](https://thedevharness.blogspot.com)

MIT License — use it, fork it, build on it.
