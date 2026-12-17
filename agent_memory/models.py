"""Core memory model with decay, importance and entity links."""
from __future__ import annotations
import math, re, time, uuid
from dataclasses import dataclass, field, asdict
from enum import Enum

class MemoryType(str, Enum):
    EPISODIC="episodic"      # what happened, when
    SEMANTIC="semantic"      # facts / knowledge
    PROCEDURAL="procedural"  # how to do things

_TOKEN=re.compile(r"[a-z0-9]+")
STOP={"the","a","an","is","are","was","were","to","of","in","on","for","and","or","with","at","by","it","this","that"}
def tokens(text:str)->set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in STOP and len(t)>1}

@dataclass
class Memory:
    content:str
    type:MemoryType=MemoryType.EPISODIC
    importance:float=0.5            # 0..1, set by caller / heuristics
    entities:list[str]=field(default_factory=list)
    tags:list[str]=field(default_factory=list)
    source:str="agent"
    id:str=field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at:float=field(default_factory=time.time)
    last_accessed:float=field(default_factory=time.time)
    access_count:int=0
    strength:float=1.0              # decays, reinforced on recall
    links:list[str]=field(default_factory=list)  # ids of related memories

    def __post_init__(self):
        if isinstance(self.type,str): self.type=MemoryType(self.type)
        self.importance=max(0.0,min(1.0,float(self.importance)))
        if not self.entities: self.entities=extract_entities(self.content)

    def decayed_strength(self, now:float|None=None, half_life_days:float=30.0)->float:
        """Ebbinghaus-style exponential forgetting, slowed by importance."""
        now=now or time.time()
        age_days=max(0.0,(now-self.last_accessed)/86400.0)
        effective_half_life=half_life_days*(0.5+self.importance)  # important memories last ~3x longer
        return self.strength*math.pow(0.5, age_days/effective_half_life)

    def reinforce(self, now:float|None=None, boost:float=0.25)->None:
        """Recall strengthens memory (testing effect) and resets its clock."""
        self.access_count+=1
        self.last_accessed=now or time.time()
        self.strength=min(2.0,self.strength+boost)

    def to_dict(self)->dict:
        d=asdict(self); d["type"]=self.type.value; return d
    @classmethod
    def from_dict(cls,d:dict)->"Memory":
        return cls(**{**d,"type":MemoryType(d["type"])})

def extract_entities(text:str)->list[str]:
    """Lightweight entity extraction: Capitalised phrases + @handles + #tags."""
    found=[]
    for m in re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|[A-Z][a-z]{2,})\b", text):
        if m not in found: found.append(m)
    for m in re.findall(r"[@#][A-Za-z0-9_]+", text):
        if m not in found: found.append(m)
    return found[:12]
