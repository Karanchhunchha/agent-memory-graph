"""End-to-end demo: teach an agent, recall, consolidate, forget."""
import pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from agent_memory import MemoryStore, recall, context_block

store=MemoryStore()
store.add("Karan is an M.Sc. (CA & IT) student at HNGU, Semester 7",type="semantic",importance=0.9)
store.add("Karan builds AI agents with RAG, MCP and multi-agent systems",type="semantic",importance=0.9,tags=["skills"])
store.add("Karan prefers Hindi understanding first, then English exam answers",type="semantic",importance=0.85)
store.add("Studied subnetting and TCP/IP in Block 2 today",importance=0.6)
store.add("Studied subnetting and TCP/IP in Block 2 today",importance=0.6)
store.add("To submit a project: review end-to-end, run all checks, then submit",type="procedural",importance=0.8)

print("Stats before:",store.stats())
print("\nRecall: 'what does Karan build?'")
for r in recall(store,"what does Karan build AI agents"):
    print(f"  {r.score:.3f} [{r.memory.type.value}] {r.memory.content}")
print("\nLLM context block:")
print(context_block(recall(store,"exam answers Hindi English")))
created=store.consolidate()
print(f"\nConsolidated {len(created)} repeated experience(s) into semantic memory.")
print("Stats after:",store.stats())
store.save("memories.json"); print("\nSaved memories.json")
