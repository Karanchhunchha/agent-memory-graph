"""Hybrid recall: relevance x importance x recency, plus graph spreading."""
from __future__ import annotations
import math, time
from dataclasses import dataclass
from .models import Memory, tokens
from .store import MemoryStore

@dataclass
class RecallResult:
    memory:Memory
    score:float
    relevance:float
    via_link:bool=False
    def explain(self)->str:
        return (f"score={self.score:.3f} relevance={self.relevance:.3f} "
                f"importance={self.memory.importance:.2f} type={self.memory.type.value}"
                +(" via-graph-link" if self.via_link else ""))

def _relevance(query_tokens:set[str], m:Memory)->float:
    mt=tokens(m.content) | {e.lower() for e in m.entities} | {t.lower() for t in m.tags}
    if not query_tokens or not mt: return 0.0
    # cosine-like overlap, forgiving for short queries
    return len(query_tokens & mt)/math.sqrt(len(query_tokens)*len(mt))

def recall(store:MemoryStore, query:str, k:int=5, now:float|None=None,
           reinforce:bool=True, spread:bool=True,
           weights:tuple[float,float,float]=(0.6,0.25,0.15))->list[RecallResult]:
    """Rank memories for a query.

    score = w_rel*relevance + w_imp*importance + w_rec*decayed_strength,
    then spreading activation adds linked neighbours at a discount, the way
    one memory cues another. Recalled memories are reinforced by default.
    """
    now=now or time.time(); qt=tokens(query)
    wr,wi,wc=weights; scored=[]
    for m in store.memories.values():
        rel=_relevance(qt,m)
        if rel==0 and not (qt & {t.lower() for t in m.tags}): continue
        score=wr*rel + wi*m.importance + wc*min(1.0,m.decayed_strength(now,store.half_life_days))
        scored.append(RecallResult(m,round(score,6),round(rel,6)))
    scored.sort(key=lambda r:-r.score)
    results=scored[:k]
    if spread and results:
        seen={r.memory.id for r in results}; extra=[]
        for r in list(results):
            for nb in store.neighbours(r.memory.id):
                if nb.id in seen: continue
                seen.add(nb.id)
                extra.append(RecallResult(nb,round(r.score*0.55,6),
                    round(_relevance(qt,nb),6),via_link=True))
        results=(results+sorted(extra,key=lambda r:-r.score))[:k]
    if reinforce:
        for r in results: r.memory.reinforce(now)
    return results

def context_block(results:list[RecallResult], max_chars:int=2000)->str:
    """Format recall results as an LLM-ready context block with provenance."""
    lines=["Relevant memories:"]
    for r in results:
        m=r.memory
        lines.append(f"- [{m.type.value}|{m.source}|imp={m.importance:.2f}] {m.content}")
    out="\n".join(lines)
    return out[:max_chars]
