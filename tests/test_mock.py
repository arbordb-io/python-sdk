"""MockClient: handlers, defaults that validate as the client does, and call recording."""

from __future__ import annotations

import unittest

import arbordb as a


def lookup(client: a.ArborClient, text: str) -> list[bytes]:
    """Application code written against the protocol."""
    return [h.ref_id for h in client.search(a.SearchRequest(terms=a.query_terms(text), limit=3)).hits]


class MockTest(unittest.TestCase):
    def test_is_an_arbor_client(self) -> None:
        self.assertIsInstance(a.MockClient(), a.ArborClient)

    def test_handlers_and_calls(self) -> None:
        m = a.MockClient(search=lambda req: a.SearchResult(hits=[a.SearchHit("doc", b"d-1", 1.0)]))
        self.assertEqual(lookup(m, "refund"), [b"d-1"])
        self.assertEqual(m.calls[0][0], "search")
        self.assertEqual(m.calls[0][1][0].limit, 3)

    def test_handler_exceptions_propagate(self) -> None:
        def boom(req):
            raise a.ServerError(0x12, "unknown episode")

        m = a.MockClient(learn=boom)
        with self.assertRaises(a.ServerError):
            m.learn(a.LearnRequest(episode=1, close=True))

    def test_unknown_handler_refused(self) -> None:
        with self.assertRaises(TypeError):
            a.MockClient(serch=lambda r: None)

    def test_defaults(self) -> None:
        m = a.MockClient()
        m.ping()
        m.flush()
        self.assertTrue(m.upsert_atom(a.UpsertRequest(ref_type="doc", ref_id="x", sparse=a.tokenize("x"), episode=3)).fired)
        self.assertFalse(m.upsert_atom(a.UpsertRequest(ref_type="doc", ref_id="x")).fired)
        self.assertFalse(m.upsert(b"0123456789abcdef").fired)
        m.delete(b"0123456789abcdef")
        m.delete_ref("doc", "x", isolation_key=2)
        rec = m.recall(a.RecallRequest(cues=[a.Cue.text("x")], new_episode=True))
        self.assertNotEqual(rec.episode_id, 0)
        self.assertEqual(rec.learning.outcome, a.LearningOutcome.ABSENT)
        self.assertEqual(m.learn(a.LearnRequest(episode=rec.episode_id, close=True)), a.LearnReport())
        self.assertNotEqual(m.open_episode(), 0)
        m.open_episode_id(0, 5)
        self.assertEqual(m.predict_share(a.PredictShareRequest(cues=[a.Ref("t", "x")])).status, a.PredictStatus.NO_INFORMATION)
        self.assertEqual(m.observe_status(1), a.KeyStatus())
        self.assertEqual(m.arql('find text "x" episode 4').episode_id, 4)
        self.assertEqual([c[0] for c in m.calls][-2:], ["arql", "search"])
        with m:
            pass
        self.assertTrue(m.closed)

    def test_record(self) -> None:
        refs = [a.Ref("doc", "a"), a.Ref("doc", "b")]
        sent: list[a.LearnRequest] = []

        def learn(req: a.LearnRequest) -> a.LearnReport:
            sent.append(req)
            return a.LearnReport(drew_on=2)

        m = a.MockClient(open_episode=lambda iso: 70 + iso, learn=learn)
        self.assertEqual(m.record(refs, 7).drew_on, 2)
        self.assertEqual(sent, [a.LearnRequest(episode=77, observed=refs, close=True)])
        with self.assertRaises(a.InvalidRequestError):
            m.record([])
        self.assertEqual(len(sent), 1)
        own = a.MockClient(record=lambda refs, iso: a.LearnReport(trace=iso))
        self.assertEqual(own.record(refs, 9).trace, 9)

    def test_defaults_validate(self) -> None:
        m = a.MockClient()
        bad = [
            lambda: m.search(a.SearchRequest()),
            lambda: m.recall(a.RecallRequest()),
            lambda: m.recall(a.RecallRequest(cues=[a.Cue.text("x")], episode=1, new_episode=True)),
            lambda: m.learn(a.LearnRequest(episode=1, reward=2)),
            lambda: m.upsert_atom(a.UpsertRequest()),
            lambda: m.upsert(b"short"),
            lambda: m.predict_share(a.PredictShareRequest()),
            lambda: m.arql("find mode dense"),
        ]
        for fn in bad:
            with self.assertRaises(a.InvalidRequestError):
                fn()
        with self.assertRaises(a.NoEpisodeError):
            m.learn(a.LearnRequest(close=True))
        with self.assertRaises(a.NoEpisodeError):
            m.open_episode_id(0, 0)

    def test_predict_direction_passes_through(self) -> None:
        hit = a.PredictShareHit(rank=1, ref_type="t", ref_id=b"x", chance=0.0, best_guess=True)
        res = a.PredictShareResult(status=a.PredictStatus.ANSWERED, hits=[hit], direction=a.PredictDirection.AVAILABLE)
        m = a.MockClient(predict_share=lambda req: res)
        self.assertIs(m.predict_share(a.PredictShareRequest(cues=[a.Ref("t", "y")])), res)


if __name__ == "__main__":
    unittest.main()
