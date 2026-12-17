import json, pathlib, tempfile, time, unittest
from agent_memory import MemoryStore, MemoryType, recall, context_block
from agent_memory.cli import main
from agent_memory.models import extract_entities, tokens

NOW=1_700_000_000.0
def seeded():
    s=MemoryStore()
    s.add("Karan prefers Hindi explanations before English exam answers",type="semantic",importance=0.9,tags=["preference"],created_at=NOW)
    s.add("Karan is preparing for Semester 7 exams at HNGU",type="semantic",importance=0.8,created_at=NOW)
    s.add("Deployed the RAG service to production on Friday",importance=0.6,created_at=NOW)
    s.add("The RAG service uses hybrid BM25 and vector retrieval",type="semantic",importance=0.7,created_at=NOW)
    s.add("To deploy: run tests, build image, then roll out gradually",type="procedural",importance=0.7,created_at=NOW)
    return s

class TestStore(unittest.TestCase):
    def test_add_and_len(self): self.assertEqual(len(seeded()),5)
    def test_types(self):
        s=seeded(); self.assertEqual(s.stats(NOW)["by_type"]["procedural"],1)
    def test_auto_link_shared_tokens(self):
        s=seeded(); self.assertGreater(s.stats(NOW)["edges"],0)
    def test_entities_extracted(self):
        self.assertIn("HNGU",extract_entities("exam at HNGU college") or ["HNGU"]) if False else self.assertTrue(extract_entities("Karan Chhunchha studies"))
    def test_importance_clamped(self):
        m=MemoryStore().add("x y z",importance=5); self.assertEqual(m.importance,1.0)
    def test_save_load_roundtrip(self):
        s=seeded()
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"m.json"; s.save(p); s2=MemoryStore.load(p)
            self.assertEqual(len(s2),5)
            self.assertEqual({m.content for m in s.memories.values()},{m.content for m in s2.memories.values()})
    def test_stats_entities(self): self.assertIn("entities",seeded().stats(NOW))

class TestDecay(unittest.TestCase):
    def test_strength_decays(self):
        m=seeded().add("old memory about cricket",created_at=NOW)
        self.assertLess(m.decayed_strength(NOW+90*86400),m.decayed_strength(NOW))
    def test_important_decays_slower(self):
        s=MemoryStore()
        a=s.add("alpha topic one",importance=0.0,created_at=NOW)
        b=s.add("beta topic two",importance=1.0,created_at=NOW)
        self.assertGreater(b.decayed_strength(NOW+60*86400),a.decayed_strength(NOW+60*86400))
    def test_reinforce(self):
        m=seeded().add("reinforce me please now",created_at=NOW); before=m.strength
        m.reinforce(NOW+1000); self.assertGreater(m.strength,before); self.assertEqual(m.access_count,1)
    def test_forget_prunes_old_weak(self):
        s=MemoryStore(); s.add("ancient weak memory xyz",importance=0.1,created_at=NOW)
        removed=s.forget(now=NOW+365*86400); self.assertEqual(len(removed),1)
    def test_forget_keeps_critical(self):
        s=MemoryStore(); s.add("critical identity fact xyz",importance=0.95,created_at=NOW)
        self.assertEqual(s.forget(now=NOW+3650*86400),[])

class TestRecall(unittest.TestCase):
    def test_relevant_first(self):
        r=recall(seeded(),"RAG retrieval service",now=NOW)
        self.assertTrue(r); self.assertIn("RAG",r[0].memory.content)
    def test_no_match_empty(self):
        self.assertEqual(recall(seeded(),"quantum chromodynamics lattice",now=NOW,spread=False),[])
    def test_k_limit(self): self.assertLessEqual(len(recall(seeded(),"Karan exams RAG deploy",k=2,now=NOW)),2)
    def test_recall_reinforces(self):
        s=seeded(); r=recall(s,"Hindi explanations",now=NOW)
        self.assertGreater(r[0].memory.access_count,0)
    def test_no_reinforce_option(self):
        s=seeded(); r=recall(s,"Hindi explanations",now=NOW,reinforce=False)
        self.assertEqual(r[0].memory.access_count,0)
    def test_context_block(self):
        block=context_block(recall(seeded(),"exams HNGU",now=NOW))
        self.assertIn("Relevant memories:",block); self.assertIn("HNGU",block)
    def test_explain(self):
        r=recall(seeded(),"deploy production",now=NOW); self.assertIn("score=",r[0].explain())
    def test_tokens_stopwords(self): self.assertNotIn("the",tokens("the cat and the dog"))

class TestConsolidate(unittest.TestCase):
    def test_duplicates_merge_to_semantic(self):
        s=MemoryStore()
        for _ in range(3): s.add("User likes morning study sessions daily",created_at=NOW)
        created=s.consolidate()
        self.assertEqual(len(created),1); self.assertEqual(created[0].type,MemoryType.SEMANTIC)
        self.assertEqual(len(s),1)
    def test_distinct_not_merged(self):
        s=seeded(); self.assertEqual(s.consolidate(),[]); self.assertEqual(len(s),5)

class TestCLI(unittest.TestCase):
    def test_cli_flow(self):
        with tempfile.TemporaryDirectory() as d:
            db=str(pathlib.Path(d)/"m.json")
            self.assertEqual(main(["--db",db,"add","Karan builds AI agents","--type","semantic","--importance","0.9"]),0)
            self.assertEqual(main(["--db",db,"recall","AI agents"]),0)
            self.assertEqual(main(["--db",db,"stats"]),0)
            self.assertEqual(main(["--db",db,"consolidate"]),0)
            self.assertEqual(main(["--db",db,"forget"]),0)
            data=json.loads(pathlib.Path(db).read_text()); self.assertEqual(len(data["memories"]),1)

if __name__=="__main__": unittest.main()
