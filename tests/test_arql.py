"""ARQL parsing, ported from the Go SDK's ARQL tests."""

from __future__ import annotations

import unittest
import uuid

import arbordb as a

UUID_STR = "01a1cca4-0556-721b-b660-b54c2db47862"
UUID_BYTES = uuid.UUID(UUID_STR).bytes


class SearchARQLTest(unittest.TestCase):
    def test_basic(self) -> None:
        req = a.parse_arql('\n find\n text "Apple apple pie" # a comment\n top 10\n')
        self.assertEqual(req.limit, 10)
        self.assertEqual(req.episode, a.EPISODE_NONE)
        self.assertEqual(sorted(set(req.terms)), sorted({a.term_id("apple"), a.term_id("pie")}))

    def test_bindings(self) -> None:
        req = a.parse_arql(
            "find dense $my_vec sparse $my_terms iso $my_iso types $my_types episode $ep",
            {
                "my_vec": [0.1, 0.2, 0.3],
                "my_terms": [42, 7],
                "my_iso": a.hash_isolation_key(b"tenant-99"),
                "my_types": ["doc", "msg"],
                "ep": 77,
            },
        )
        self.assertEqual(req.embedding, [0.1, 0.2, 0.3])
        self.assertEqual(req.terms, [42, 7])
        self.assertEqual(req.isolation_key, a.hash_isolation_key(b"tenant-99"))
        self.assertEqual(req.types, ["doc", "msg"])
        self.assertEqual(req.episode, 77)
        self.assertEqual(req.mode, a.SearchMode.AUTO)

    def test_literals_and_modes(self) -> None:
        req = a.parse_arql('search mode sparse sparse "3, 1 2" iso 12345 types doc,msg top 5 episode 9')
        self.assertEqual((req.mode, req.terms, req.isolation_key, req.types, req.limit, req.episode),
                         (a.SearchMode.SPARSE, [3, 1, 2], 12345, ["doc", "msg"], 5, 9))

    def test_episode_new(self) -> None:
        self.assertNotEqual(a.parse_arql("find text hi episode new").episode, 0)

    def test_placeholders(self) -> None:
        req = a.parse_arql("find dense $vec sparse $tokens")
        self.assertEqual(len(req.embedding), 1536)
        self.assertEqual(req.terms, [1, 2])
        self.assertEqual(len(a.parse_arql("find dense $vec(8)").embedding), 8)
        with self.assertRaises(a.ARQLError):
            a.parse_arql("find dense $vec(70000)")

    def test_errors(self) -> None:
        cases = [
            ("top 10", None, "start with 'search' or 'find'"),
            ("find text hi mode learned", None, "recall"),
            ("find ns text hi", None, "unknown ARQL keyword"),
            ("find", None, "terms or a dense"),
            ("find text hi mode dense", None, "requires a 'dense'"),
            ("find text hi mode hybrid", None, "hybrid requires"),
            ("find dense $my_vec", None, "not bound"),
            ("find text hi expand 2", None, "not supported"),
            ("find sparse 1:0.5", None, "carry no weights"),
            ("find sparse $t", {"t": [a.TokenWeight(1, 1.0)]}, "carry no weights"),
            ("find text hi types a,b,c,d,e,f,g,h,i", None, "types names"),
            ("find text hi learn on", None, "use `episode new`"),
            ("find text hi episode x", None, "invalid episode"),
            ('find cue "x"', None, "recall keyword"),
            ('recall cue "x"', None, "not a Search"),
            ("find text hi top -1", None, "invalid top"),
            ("find text $t", {"t": 5}, "expected str"),
            ("", None, "empty query"),
        ]
        for q, b, want in cases:
            with self.subTest(q):
                with self.assertRaises(a.ARQLError) as cm:
                    a.parse_arql(q, b)
                self.assertIn(want, str(cm.exception))
                self.assertIsInstance(cm.exception, a.InvalidRequestError)

    def test_variables(self) -> None:
        self.assertEqual(a.variables('find text $q iso $k types "$t" # $not'), ["q", "k", "t"])
        self.assertEqual(a.variables('recall cue ref $ty $id'), ["ty", "id"])


class RecallARQLTest(unittest.TestCase):
    def recall(self, q: str, b=None) -> a.RecallRequest:
        r = a.parse_query(q, b)
        self.assertEqual(r.verb, a.arql.VERB_RECALL)
        return r.recall

    def test_cue_kinds_mix_and_order(self) -> None:
        q = a.parse_query(
            f'RECALL cue "refund policy" cue sparse 3,1,2 cue dense $v cue ref doc "{UUID_STR}" cue "shipping" cue sparse $s',
            {"v": [1.0, 0.0], "s": [9]},
        )
        self.assertEqual(q.cue_kinds, ["text", "sparse", "dense", "ref", "text", "sparse"])
        c = q.recall.cues
        self.assertEqual(c[0].terms, a.query_terms("refund policy"))
        self.assertEqual(c[1].terms, [3, 1, 2])
        self.assertEqual(c[2].embedding, [1.0, 0.0])
        self.assertEqual(c[3].ref, a.Ref("doc", UUID_BYTES))
        self.assertEqual(c[5].terms, [9])

    def test_canonical_example(self) -> None:
        r = self.recall(f'recall iso 9919311041335180979 types doc,faq cue "refund" cue "failed charge" cue ref doc "{UUID_STR}" limit 16')
        self.assertEqual((r.isolation_key, r.limit, r.types, len(r.cues)), (9919311041335180979, 16, ["doc", "faq"], 3))

    def test_cue_ref_ids(self) -> None:
        r = self.recall(f'recall cue ref doc "{UUID_STR}" cue ref doc "key-7" cue ref doc "{UUID_STR.upper()}"')
        self.assertEqual([c.ref.ref_id for c in r.cues], [UUID_BYTES, b"key-7", UUID_BYTES])
        for s in ("01a1cca40556721bb660b54c2db47862", UUID_STR[:-1] + "g", UUID_STR + "0"):
            self.assertEqual(self.recall(f'recall cue ref t "{s}"').cues[0].ref.ref_id, s.encode())
        r = self.recall("recall cue ref $t $i", {"t": "doc", "i": uuid.UUID(UUID_STR)})
        self.assertEqual(r.cues[0].ref, a.Ref("doc", UUID_BYTES))
        r = self.recall("recall cue ref doc $i", {"i": b"raw"})
        self.assertEqual(r.cues[0].ref.ref_id, b"raw")

    def test_quoted_keywords_are_text(self) -> None:
        r = self.recall('recall cue "limit" cue "sparse" cue "ref" cue "dense" cue bare')
        self.assertEqual([c.terms for c in r.cues], [a.query_terms(w) for w in ("limit", "sparse", "ref", "dense", "bare")])

    def test_cue_count(self) -> None:
        for q in ("recall", "recall top 5"):
            with self.assertRaises(a.ARQLError) as cm:
                a.parse_query(q)
            self.assertIn("at least one cue", str(cm.exception))
        self.assertEqual(len(self.recall("recall" + ' cue "a"' * 8).cues), 8)
        with self.assertRaises(a.ARQLError) as cm:
            a.parse_query("recall" + ' cue "a"' * 9)
        self.assertIn("at most 8 cues", str(cm.exception))

    def test_refusals(self) -> None:
        for q, want in (
            ('recall text "a"', "write each cue"),
            ("recall sparse 1,2", "write each cue"),
            ("recall dense $v", "write each cue"),
            ('recall cue "a" mode dense', "not a Recall parameter"),
            ("recall cue", "cue needs something"),
            ("recall cue limit 5", "cue needs something"),
            ("recall cue ref doc", "type and an id"),
            ("recall cue sparse", "needs term ids"),
            ('recall cue "a" episode 5 learn 1', "episode new"),
            ('recall cue "a" budget 5', "belongs to predict"),
        ):
            with self.subTest(q), self.assertRaises(a.ARQLError) as cm:
                a.parse_query(q, {"v": [1.0]})
            self.assertIn(want, str(cm.exception))

    def test_episode_for_both_verbs(self) -> None:
        r = self.recall('recall cue "a" episode new')
        self.assertTrue(r.new_episode)
        self.assertEqual(r.episode, 0)
        self.assertEqual(self.recall('recall cue "a" episode $e', {"e": "12"}).episode, 12)
        s = a.parse_query('search text "a" episode new').search
        self.assertNotEqual(s.episode, 0)

    def test_iso_forms(self) -> None:
        want = a.hash_isolation_key(UUID_BYTES)
        for verb in ('recall cue "a"', 'search text "a"'):
            def iso(clause: str, b=None) -> int:
                q = a.parse_query(f"{verb} {clause}", b)
                return (q.recall or q.search).isolation_key

            self.assertEqual(iso("iso 9919311041335180979"), 9919311041335180979)
            self.assertEqual(iso("iso 0"), 0)
            self.assertEqual(iso(f'iso uuid "{UUID_STR}"'), want)
            self.assertEqual(iso(f'iso UUID "{UUID_STR.upper()}"'), want)
            self.assertEqual(iso("iso $k", {"k": 77}), 77)
            self.assertEqual(iso("iso uuid $u", {"u": UUID_STR}), want)
            self.assertEqual(iso("iso uuid $u", {"u": uuid.UUID(UUID_STR)}), want)
            for clause, b, msg in (
                ("iso acme", None, 'iso takes a u64; use iso uuid "..." to hash a UUID'),
                ("iso -1", None, "iso takes a u64"),
                ("iso 18446744073709551616", None, "iso takes a u64"),
                ("iso", None, "missing value"),
                ("iso $k", {"k": "acme"}, "iso takes a u64"),
                ("iso $k", {"k": b"acme"}, "iso takes a u64"),
                ("iso $k", {"k": True}, "iso takes a u64"),
                ("iso $k", None, "not bound"),
                ("iso uuid", None, "iso uuid needs a UUID"),
                ("iso uuid acme", None, "canonical UUID"),
                ("iso uuid $u", {"u": "acme"}, "canonical UUID"),
                ("iso uuid $u", {"u": UUID_BYTES}, "expected a UUID string"),
            ):
                with self.subTest(verb=verb, clause=clause), self.assertRaises(a.ARQLError) as cm:
                    iso(clause, b)
                self.assertIn(msg, str(cm.exception))


class PredictARQLTest(unittest.TestCase):
    def test_predict(self) -> None:
        q = a.parse_query('predict iso 9 cue ref event "e-9" cue ref ticket "t-1001" types ticket,product budget 4096 min_generation 2')
        self.assertEqual(q.verb, "predict")
        p = q.predict_share
        self.assertEqual(p.cues, [a.Ref("event", "e-9"), a.Ref("ticket", "t-1001")])
        self.assertEqual((p.isolation_key, p.types, p.work_budget, p.min_generation), (9, ["ticket", "product"], 4096, 2))
        self.assertEqual(q.cue_kinds, ["ref", "ref"])
        q = a.parse_query('predict cue ref $t $i budget $b min_generation $g', {"t": "doc", "i": "x", "b": 5, "g": "7"})
        self.assertEqual((q.predict_share.work_budget, q.predict_share.min_generation), (5, 7))
        q = a.parse_query('predict cue ref "budget" "min_generation"')
        self.assertEqual(q.predict_share.cues, [a.Ref("budget", "min_generation")])

    def test_errors(self) -> None:
        nine = "predict" + ' cue ref a "x"' * 9
        cases = [
            ("at least one cue", "predict"),
            ("at least one cue", "predict budget 5"),
            ("at most 8 cues", nine),
            ("references only", 'predict cue "words"'),
            ("references only", "predict cue sparse 1,2"),
            ("references only", 'predict text "words" cue ref a "x"'),
            ("cue needs something", "predict cue"),
            ("cue needs something", "predict cue limit"),
            ("type and an id", "predict cue ref a"),
            ("type and an id", "predict cue ref a types x"),
            ("not a Predict parameter", 'predict cue ref a "x" episode 5'),
            ("not a Predict parameter", 'predict cue ref a "x" top 5'),
            ("not a Predict parameter", 'predict cue ref a "x" mode dense'),
            ("at most 4096", 'predict cue ref a "x" budget 4097'),
            ("invalid budget", 'predict cue ref a "x" budget lots'),
            ("invalid min_generation", 'predict cue ref a "x" min_generation -1'),
            ("missing value", 'predict cue ref a "x" min_generation'),
            ("iso takes a u64", 'predict cue ref a "x" iso acme'),
            ("not bound", "predict cue ref a $missing"),
            ("expected str", 'predict cue ref $t "x"'),
            ("episode new", 'predict cue ref a "x" learn 1'),
            ("unknown ARQL keyword", 'predict cue ref a "x" bogus 1'),
            ("not supported", 'predict cue ref a "x" hops 5'),
            ("belongs to predict", 'search text "x" min_generation 5'),
        ]
        for want, q in cases:
            with self.subTest(q), self.assertRaises(a.ARQLError) as cm:
                a.parse_query(q, {"t": 5})
            self.assertIn(want, str(cm.exception))
        with self.assertRaises(a.ARQLError) as cm:
            a.parse_arql('predict cue ref a "x"')
        self.assertIn("not a Search", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
