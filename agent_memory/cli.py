"""CLI: agent-memory add|recall|stats|consolidate|forget --db memories.json"""
from __future__ import annotations
import argparse, json, pathlib, sys
from .store import MemoryStore
from .retrieval import recall, context_block

def _load(db:str)->MemoryStore:
    return MemoryStore.load(db) if pathlib.Path(db).exists() else MemoryStore()

def main(argv:list[str]|None=None)->int:
    p=argparse.ArgumentParser(prog="agent-memory",description="Long-term memory for AI agents")
    p.add_argument("--db",default="memories.json")
    sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("add"); a.add_argument("content")
    a.add_argument("--type",default="episodic",choices=["episodic","semantic","procedural"])
    a.add_argument("--importance",type=float,default=0.5)
    a.add_argument("--tags",default="")
    r=sub.add_parser("recall"); r.add_argument("query"); r.add_argument("-k",type=int,default=5)
    r.add_argument("--context",action="store_true",help="print LLM-ready context block")
    sub.add_parser("stats"); sub.add_parser("consolidate"); sub.add_parser("forget")
    args=p.parse_args(argv); store=_load(args.db)
    if args.cmd=="add":
        m=store.add(args.content,type=args.type,importance=args.importance,
                    tags=[t for t in args.tags.split(",") if t])
        store.save(args.db); print(json.dumps({"id":m.id,"entities":m.entities,"links":len(m.links)}))
    elif args.cmd=="recall":
        results=recall(store,args.query,k=args.k); store.save(args.db)
        if args.context: print(context_block(results))
        else:
            for res in results: print(f"{res.score:.3f}  [{res.memory.type.value}] {res.memory.content}  ({res.explain()})")
            if not results: print("No relevant memories.")
    elif args.cmd=="stats": print(json.dumps(store.stats(),indent=2))
    elif args.cmd=="consolidate":
        created=store.consolidate(); store.save(args.db)
        print(json.dumps({"consolidated":len(created),"total":len(store)}))
    elif args.cmd=="forget":
        removed=store.forget(); store.save(args.db)
        print(json.dumps({"forgotten":len(removed),"total":len(store)}))
    return 0

if __name__=="__main__": sys.exit(main())
