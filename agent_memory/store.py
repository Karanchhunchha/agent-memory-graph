"""Persistent memory store: add, link, consolidate, forget, save/load."""
from __future__ import annotations
import json, pathlib, time
from .models import Memory, MemoryType, tokens

class MemoryStore:
    """In-memory graph of memories with JSON persistence.

    Memories auto-link when they share entities or significant tokens,
    forming a graph that recall() can traverse (spreading activation).
    """
    def __init__(self, half_life_days:float=30.0):
        self.memories:dict[str,Memory]={}
        self.half_life_days=half_life_days

    def __len__(self): return len(self.memories)
    def get(self,mid:str)->Memory|None: return self.memories.get(mid)

    def add(self, content:str, type:MemoryType|str=MemoryType.EPISODIC,
            importance:float=0.5, tags:list[str]|None=None,
            entities:list[str]|None=None, source:str="agent",
            created_at:float|None=None)->Memory:
        m=Memory(content=content,type=type,importance=importance,
                 tags=tags or [],entities=entities or [],source=source)
        if created_at is not None:
            m.created_at=created_at; m.last_accessed=created_at
        self._link(m)
        self.memories[m.id]=m
        return m

    def _link(self,new:Memory,threshold:float=0.18)->None:
        nt=tokens(new.content); ne={e.lower() for e in new.entities}
        for other in self.memories.values():
            ot=tokens(other.content)
            jaccard=len(nt&ot)/max(1,len(nt|ot))
            shared_entity=bool(ne & {e.lower() for e in other.entities})
            if shared_entity or jaccard>=threshold:
                if other.id not in new.links: new.links.append(other.id)
                if new.id not in other.links: other.links.append(new.id)

    def neighbours(self,mid:str)->list[Memory]:
        m=self.memories.get(mid)
        return [self.memories[i] for i in (m.links if m else []) if i in self.memories]

    def consolidate(self, similarity:float=0.72)->list[Memory]:
        """Merge near-duplicate episodic memories into one semantic memory.

        Repeated experiences become knowledge: duplicates are replaced by a
        single semantic memory with summed importance (capped) and union of
        tags/entities/links. Returns the consolidated memories created.
        """
        created=[]; removed=set()
        items=[m for m in self.memories.values() if m.type==MemoryType.EPISODIC]
        for i,a in enumerate(items):
            if a.id in removed: continue
            group=[a]
            for b in items[i+1:]:
                if b.id in removed: continue
                ta,tb=tokens(a.content),tokens(b.content)
                if len(ta&tb)/max(1,len(ta|tb))>=similarity: group.append(b)
            if len(group)>1:
                merged=Memory(content=group[0].content,type=MemoryType.SEMANTIC,
                    importance=min(1.0,sum(g.importance for g in group)),
                    tags=sorted({t for g in group for t in g.tags}),
                    entities=sorted({e for g in group for e in g.entities}),
                    source="consolidation")
                merged.links=sorted({l for g in group for l in g.links if l not in {x.id for x in group}})
                for g in group: removed.add(g.id)
                self.memories[merged.id]=merged; created.append(merged)
        for mid in removed: self.memories.pop(mid,None)
        return created

    def forget(self, now:float|None=None, floor:float=0.05)->list[str]:
        """Prune memories whose decayed strength fell below floor. Returns removed ids."""
        now=now or time.time()
        dead=[m.id for m in self.memories.values()
              if m.decayed_strength(now,self.half_life_days)<floor and m.importance<0.9]
        for mid in dead: del self.memories[mid]
        return dead

    def stats(self, now:float|None=None)->dict:
        now=now or time.time()
        by_type={}
        for m in self.memories.values(): by_type[m.type.value]=by_type.get(m.type.value,0)+1
        strengths=[m.decayed_strength(now,self.half_life_days) for m in self.memories.values()]
        return {"total":len(self),"by_type":by_type,
                "edges":sum(len(m.links) for m in self.memories.values())//2,
                "avg_strength":round(sum(strengths)/len(strengths),4) if strengths else 0.0,
                "entities":len({e.lower() for m in self.memories.values() for e in m.entities})}

    def save(self,path:str|pathlib.Path)->None:
        pathlib.Path(path).write_text(json.dumps(
            {"half_life_days":self.half_life_days,
             "memories":[m.to_dict() for m in self.memories.values()]},indent=2),encoding="utf-8")

    @classmethod
    def load(cls,path:str|pathlib.Path)->"MemoryStore":
        data=json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        store=cls(half_life_days=data.get("half_life_days",30.0))
        for d in data["memories"]:
            m=Memory.from_dict(d); store.memories[m.id]=m
        return store
