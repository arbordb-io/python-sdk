"""Live-engine tests, ported from the Go SDK's integration tests.

Skipped unless ARBOR_IT_ADDR is set. To run them against a server of your own::

    ARBOR_IT_ADDR=127.0.0.1:17497 ARBOR_IT_TOKEN=arb_... [ARBOR_IT_NAMESPACE=default] \\
        python -m unittest tests.test_integration -v

The connection is plaintext unless ARBOR_IT_TLS is set (use that for any server not on localhost).
ARBOR_IT_DENSE_DIM is the namespace's embedding width (default 1536).
"""

from __future__ import annotations

import os
import time
import unittest
import uuid

import arbordb as a

ADDR = os.environ.get("ARBOR_IT_ADDR", "")


def vec(dim: int, *head: float) -> list[float]:
    v = [0.0] * dim
    v[: len(head)] = head
    return v


@unittest.skipUnless(ADDR, "ARBOR_IT_ADDR not set; skipping the live-engine tests")
class IntegrationTest(unittest.TestCase):
    dim = int(os.environ.get("ARBOR_IT_DENSE_DIM", "1536"))

    def setUp(self) -> None:
        self.c = a.connect(
            addr=ADDR,
            token=os.environ.get("ARBOR_IT_TOKEN", ""),
            namespace=os.environ.get("ARBOR_IT_NAMESPACE", "default"),
            plaintext=not os.environ.get("ARBOR_IT_TLS"),
            max_conns=2,
            request_timeout=30,
        )
        self.addCleanup(self.c.close)

    def run_id(self, prefix: str) -> tuple[str, int]:
        run = f"{prefix}-{time.time_ns()}"
        # Each run reads and writes its own partition, so reruns against a used datadir see nothing old.
        return run, a.hash_isolation_key(run.encode())

    def assert_recall_shape(self, r: a.RecallResult) -> None:
        self.assertNotEqual(r.learning.outcome, a.LearningOutcome.FAILED, r.learning)
        direct = False
        learned = 0
        for h in r.hits:
            if h.fired:
                self.assertNotEqual(r.episode_id, a.EPISODE_NONE, f"{h.ref} fired without an episode")
            if h.learned:
                learned += 1
                self.assertFalse(direct, f"learned hit {h.ref} after a hit found directly by a cue")
            else:
                direct = True
        if r.learning.outcome is not a.LearningOutcome.APPLIED:
            self.assertEqual(learned, 0, "learned hits without APPLIED")

    def test_round_trip(self) -> None:
        c, dim = self.c, self.dim
        c.ping()
        run, iso = self.run_id("it")
        docs = [
            (f"{run}-apple", "apple pie with cinnamon and apple slices", vec(dim, 1)),
            (f"{run}-pear", "pear tart with cinnamon", vec(dim, 0.9, 0.1)),
            (f"{run}-rocket", "rocket engine thrust and orbital mechanics", vec(dim, 0, 0, 1)),
        ]
        for rid, text, dense in docs:
            self.assertFalse(
                c.upsert_atom(a.UpsertRequest("doc", rid, dense=dense, sparse=a.tokenize(text), isolation_key=iso)).fired
            )
        uid = uuid.UUID(bytes=b"0123456789abcdef")
        self.assertFalse(c.upsert(uid, sparse=a.tokenize("uuid keyed note about rockets"), isolation_key=iso).fired)
        c.flush()

        sp = c.search(a.SearchRequest(mode=a.SearchMode.SPARSE, terms=a.query_terms("apple cinnamon"), limit=5, isolation_key=iso))
        self.assertTrue(sp.hits)
        self.assertEqual((sp.hits[0].ref_type, sp.hits[0].ref_id), ("doc", docs[0][0].encode()))
        self.assertEqual(sp.episode_id, a.EPISODE_NONE)
        self.assertFalse(any(h.fired for h in sp.hits))

        dn = c.search(a.SearchRequest(mode=a.SearchMode.DENSE, embedding=vec(dim, 0, 0.1, 1), limit=2, isolation_key=iso))
        self.assertEqual(dn.hits[0].ref_id, docs[2][0].encode())

        ty = c.search(a.SearchRequest(terms=a.query_terms("rockets rocket"), types=["uuid"], isolation_key=iso))
        self.assertEqual([h.uuid for h in ty.hits], [uid])

        aq = c.arql('find text "pear tart" iso $iso top 3', {"iso": iso})
        self.assertEqual(aq.hits[0].ref_id, docs[1][0].encode())

        # A hybrid Search with an episode adds hits to it; one Learn acts, rewards, closes.
        ep = a.new_episode_id()
        hy = c.search(a.SearchRequest(terms=a.query_terms("cinnamon"), embedding=vec(dim, 1, 0.05), limit=2, episode=ep, isolation_key=iso))
        self.assertEqual(hy.episode_id, ep)
        self.assertTrue(hy.hits and all(h.fired for h in hy.hits))
        closing = a.LearnRequest(episode=ep, acted=True, reward=1, close=True)
        rep1 = c.learn(closing)
        self.assertEqual(c.learn(closing), rep1, "a byte-identical retry of the closing learn gets the original ack")
        with self.assertRaises(a.ServerError) as cm:
            c.learn(a.LearnRequest(episode=ep, acted=True, close=True))
        self.assertEqual((cm.exception.op, cm.exception.message), (0x12, "episode closed"))
        with self.assertRaises(a.ServerError) as cm:
            c.learn(a.LearnRequest(episode=a.new_episode_id(), acted=True, close=True))
        self.assertEqual(cm.exception.message, "unknown episode")

        # An Upsert with an episode opens it and fires the atom into it once durable.
        up_ep = a.new_episode_id()
        fig = a.Ref("doc", f"{run}-fig")
        self.assertTrue(c.upsert_atom(a.UpsertRequest(fig.ref_type, fig.ref_id, sparse=a.tokenize("fig jam"), isolation_key=iso, episode=up_ep)).fired)
        c.learn(a.LearnRequest(episode=up_ep, drew_on=[fig], close=True))
        with self.assertRaises(a.NoEpisodeError):
            c.learn(a.LearnRequest(reward=1))

        rc = c.recall(a.RecallRequest(cues=[a.Cue(terms=a.query_terms("cinnamon"), embedding=vec(dim, 1, 0.05))], limit=3, isolation_key=iso))
        self.assert_recall_shape(rc)
        self.assertTrue(rc.hits)
        self.assertEqual(rc.episode_id, a.EPISODE_NONE)
        for h in rc.hits:
            self.assertTrue(h.learned or h.cues & 0x01, f"{h.ref} neither learned nor found by cue 0")

        r2 = c.recall(a.RecallRequest(cues=[a.Cue.text("apple"), a.Cue(embedding=vec(dim, 0, 0, 1))], limit=4, isolation_key=iso))
        self.assert_recall_shape(r2)
        self.assertTrue(any(h.ref_id == docs[0][0].encode() and h.cues & 1 for h in r2.hits))
        self.assertTrue(any(h.ref_id == docs[2][0].encode() and h.cues & 2 for h in r2.hits))

        rr = c.recall(a.RecallRequest(cues=[a.Cue.reference("doc", docs[0][0]), a.Cue.text("cinnamon")], limit=3, isolation_key=iso))
        self.assert_recall_shape(rr)
        self.assertNotIn(docs[0][0].encode(), [h.ref_id for h in rr.hits], "a reference cue is never returned")

        # new_episode: the server mints it; drew_on credits what was used.
        rn = c.recall(a.RecallRequest(cues=[a.Cue.text("pear tart")], limit=2, isolation_key=iso, new_episode=True))
        self.assert_recall_shape(rn)
        self.assertNotEqual(rn.episode_id, a.EPISODE_NONE)
        self.assertTrue(rn.hits and rn.hits[0].fired)
        c.learn(a.LearnRequest(episode=rn.episode_id, drew_on=[rn.hits[0].ref]))
        held = {h.ref_id for h in rn.hits}
        absent = next(a.Ref("doc", d[0]) for d in docs if d[0].encode() not in held)
        c.learn(a.LearnRequest(episode=rn.episode_id, drew_on=[absent]))
        with self.assertRaises(a.ServerError) as cm:
            c.learn(a.LearnRequest(episode=rn.episode_id, drew_on=[a.Ref("doc", f"{run}-unknown")]))
        self.assertEqual(cm.exception.message, "reference not under the episode's key")
        c.learn(a.LearnRequest(episode=rn.episode_id, acted=True, close=True))
        with self.assertRaises(a.ServerError) as cm:
            c.learn(a.LearnRequest(episode=rn.episode_id, reward=1))
        self.assertEqual(cm.exception.message, "episode closed")

        carry = [a.Ref("doc", docs[0][0]), a.Ref("doc", docs[1][0]), a.Ref("uuid", uid.bytes)]
        for n in range(1, a.MAX_CARRIED + 1):
            cues = [a.Cue.text("cinnamon rocket")] + [a.Cue(ref=r, carried=True) for r in carry[:n]]
            res = c.recall(a.RecallRequest(cues=cues, limit=4, isolation_key=iso))
            self.assert_recall_shape(res)
            self.assertEqual(res.learning.carried, n)
            for h in res.hits:
                self.assertNotIn(h.ref, carry[:n], "a carried cue is never returned")

        st = c.observe_status(iso)
        self.assertIsInstance(st.generation, int)

        c.delete_ref("doc", docs[2][0], isolation_key=iso)
        c.delete(uid, isolation_key=iso)
        after = c.search(a.SearchRequest(terms=a.query_terms("rocket orbital rockets"), isolation_key=iso))
        for h in after.hits:
            self.assertNotIn(h.ref_id, (docs[2][0].encode(), uid.bytes), f"deleted {h.ref} still returned")

    def wait_generation(self, iso: int, seconds: float = 30) -> a.KeyStatus:
        end = time.monotonic() + seconds
        while True:
            st = self.c.observe_status(iso)
            if (st.present and st.generation > 0) or time.monotonic() > end:
                return st
            time.sleep(0.1)

    def test_predict_is_pure(self) -> None:
        c, dim = self.c, self.dim
        run, iso = self.run_id("pure")
        texts = ["reset a locked account", "rotate an api key", "export billing invoices",
                 "update the payment method", "configure single sign on", "delete a workspace"]
        for i, text in enumerate(texts):
            c.upsert_atom(a.UpsertRequest("doc", f"{run}-doc-{i}", dense=vec(dim, 1, i * 0.05, i * 0.02), sparse=a.tokenize(text), isolation_key=iso))
        c.flush()

        def cue() -> a.RecallRequest:
            return a.RecallRequest(cues=[a.Cue(terms=a.query_terms("locked account key"), embedding=vec(dim, 1))], limit=6, isolation_key=iso, types=["doc"])

        used: list[a.Ref] = []
        for _ in range(40):
            time.sleep(0.02)
            ep = a.new_episode_id()
            res = c.search(a.SearchRequest(terms=a.query_terms("locked account key"), embedding=vec(dim, 1), limit=3, isolation_key=iso, types=["doc"], episode=ep))
            self.assertEqual(len(res.hits), 3)
            used = [h.ref for h in res.hits]
            c.learn(a.LearnRequest(episode=ep, acted=True, drew_on=used, close=True))
        st = self.wait_generation(iso)
        if st.generation == 0:
            self.skipTest(f"no learned generation for the key within 30s ({st}); nothing for a prediction to read")

        before = c.recall(cue())
        status_before = c.observe_status(iso)
        req = a.PredictShareRequest(cues=used[:2], isolation_key=iso, types=["doc"])
        first = c.predict_share(req)
        for _ in range(2):
            p = c.predict_share(req)
            self.assertEqual((p.hits, p.generation, p.status), (first.hits, first.generation, first.status))
            self.assertEqual(p.generation, status_before.generation)
        self.assertEqual(first.status, a.PredictStatus.ANSWERED, first)
        self.assertEqual([h.ref_id for h in first.hits], [used[2].ref_id], "two references used together predict the third")
        for _ in range(50):
            c.predict_share(req)
        self.assertEqual(c.observe_status(iso), status_before, "a prediction moved the key status")
        after = c.recall(cue())
        self.assertEqual(
            [(h.ref_id, h.learned, h.cues) for h in before.hits], [(h.ref_id, h.learned, h.cues) for h in after.hits]
        )
        self.assertEqual(before.learning, after.learning)

    def test_open_episode(self) -> None:
        c = self.c
        run, iso = self.run_id("open")
        refs = [a.Ref("doc", f"{run}-a"), a.Ref("doc", f"{run}-b")]
        for i, r in enumerate(refs):
            c.upsert_atom(a.UpsertRequest(r.ref_type, r.ref_id, sparse=a.tokenize(f"open episode {i}"), isolation_key=iso))
        c.flush()
        ep = c.open_episode(iso)
        self.assertNotEqual(ep, a.EPISODE_NONE)
        with self.assertRaises(a.ServerError):
            c.open_episode_id(iso, ep)
        rep = c.learn(a.LearnRequest(episode=ep, drew_on=refs, close=True))
        self.assertEqual(rep.trace, len(refs), "the closed trace holds exactly the references named")
        with self.assertRaises(a.ServerError):
            c.open_episode_id(iso, ep)
        mine = a.new_episode_id()
        c.open_episode_id(iso, mine)
        c.learn(a.LearnRequest(episode=mine, drew_on=refs[:1], close=True))
        self.assertEqual(c.record(refs, iso).drew_on, len(refs))
        with self.assertRaises(a.ServerError):
            c.record([*refs, a.Ref("doc", f"{run}-unknown")], iso)

    def test_predict_direction(self) -> None:
        c = self.c
        run, iso = self.run_id("dir")
        cues = [a.Ref("cue", f"{run}-a"), a.Ref("cue", f"{run}-b")]
        everything = cues + [a.Ref("next", f"{run}-t")]
        for i, r in enumerate(everything):
            c.upsert_atom(a.UpsertRequest(r.ref_type, r.ref_id, sparse=a.tokenize(f"direction {i}"), isolation_key=iso))
        c.flush()
        req = a.PredictShareRequest(cues=cues, isolation_key=iso)
        before = c.predict_share(req)
        for _ in range(4):
            ep = c.open_episode(iso)
            c.learn(a.LearnRequest(episode=ep, drew_on=everything, close=True))
        end = time.monotonic() + 30
        while True:
            res = c.predict_share(req)
            if res.generation != before.generation:
                break
            if time.monotonic() > end:
                self.fail(f"learning did not show within 30s (generation {res.generation})")
            time.sleep(0.2)
        self.assertIsInstance(res.direction, a.PredictDirection)
        best = sum(h.best_guess for h in res.hits)
        self.assertEqual(best, 1 if res.direction is a.PredictDirection.AVAILABLE else 0)
        if res.not_sure:
            self.assertEqual(best, 0)
        self.assertTrue(0 < res.work_budget <= a.MAX_PREDICT_SHARE_WORK)
        self.assertLessEqual(res.share_work + res.direction_work, res.work_budget)

    def test_arql_recall_and_predict_queries_run(self) -> None:
        c = self.c
        run, iso = self.run_id("arql")
        c.upsert_atom(a.UpsertRequest("doc", f"{run}-x", sparse=a.tokenize("refund failed charge"), isolation_key=iso))
        c.flush()
        q = a.parse_query('recall iso $iso cue "refund" cue ref doc $id limit 4', {"iso": iso, "id": f"{run}-x"})
        self.assert_recall_shape(c.recall(q.recall))
        q = a.parse_query('predict iso $iso cue ref doc $id budget 1024', {"iso": iso, "id": f"{run}-x"})
        p = c.predict_share(q.predict_share)
        self.assertIn(p.status, set(a.PredictStatus))

    def test_refused_token_is_handshake_error(self) -> None:
        with self.assertRaises(a.HandshakeError):
            a.connect(addr=ADDR, token="arb_" + "A" * 60, namespace="default", plaintext=not os.environ.get("ARBOR_IT_TLS"))


if __name__ == "__main__":
    unittest.main()
