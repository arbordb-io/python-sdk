"""Encoders and decoders, checked byte-for-byte against the Go SDK (golden_go.json)."""

from __future__ import annotations

import json
import math
import struct
import unittest
import uuid
from array import array
from pathlib import Path

import arbordb as a
from arbordb import wire
from arbordb.learn import decode_episode_ack, decode_learn_ack
from arbordb.predict import decode_key_status, decode_predict_end, decode_predict_hit
from arbordb.recall import decode_recall_end, decode_recall_hit
from arbordb.search import decode_search_end, decode_search_hit
from arbordb.write import decode_upsert_ack

from .fakeserver import key_status, predict_end, predict_hit, recall_end, recall_hit, search_hit

GOLDEN = json.loads((Path(__file__).parent / "golden_go.json").read_text())
UUID_STR = "01a1cca4-0556-721b-b660-b54c2db47862"


def python_frames() -> dict[str, a.Frame]:
    """The same requests the Go SDK encodes."""
    out: dict[str, a.Frame] = {}
    out["search_sparse"] = a.SearchRequest(terms=[9, 3, 3, 1 << 63], limit=5).frame()
    out["search_hybrid_iso_types_episode"] = a.SearchRequest(
        terms=a.query_terms("apple pie"),
        embedding=[0.5, -1, 0.25],
        limit=7,
        isolation_key=0xDEADBEEFCAFEF00D,
        types=["doc", "msg"],
        episode=42,
    ).frame()
    out["search_dense"] = a.SearchRequest(mode=a.SearchMode.DENSE, embedding=array("f", [1, 2])).frame()
    out["recall_mixed"] = a.RecallRequest(
        cues=[
            a.Cue(terms=[5, 2, 5]),
            a.Cue(embedding=[0.1, 0.2], terms=[7]),
            a.Cue.reference("ticket", "t-1001"),
            a.Cue.carry("uuid", b"0123456789abcdef"),
        ],
        limit=16,
        isolation_key=99,
        types=["ticket"],
        new_episode=True,
    ).frame()
    out["recall_episode"] = a.RecallRequest(cues=[a.Cue.text("refund")], episode=1234).frame()
    out["upsert_full"] = a.UpsertRequest(
        ref_type="doc",
        ref_id="d-1",
        dense=[0.5, 0.25],
        sparse=[(9, 1), (3, 2), (9, 0.5)],
        isolation_key=77,
        generated=True,
        episode=5,
    ).frame()
    out["upsert_uuid"] = a.UpsertRequest(ref_id=b"0123456789abcdef", sparse=a.tokenize("uuid keyed note")).frame()
    out["learn_all"] = a.LearnRequest(
        episode=8, acted=True, reward=-0.5, close=True, drew_on=[a.Ref("doc", "a"), a.Ref("doc", "bb")]
    ).frame()
    out["learn_scoped"] = a.LearnRequest(episode=9, reward=1, scoped_reward=True, drew_on=[a.Ref("doc", "a")]).frame()
    out["learn_close"] = a.LearnRequest(episode=10, close=True).frame()
    out["predict_full"] = a.Frame(
        op=wire.OP_PREDICT,
        payload=a.PredictShareRequest(
            cues=[a.Ref("event", "e-9"), a.Ref("ticket", "t-1001")],
            isolation_key=12345,
            types=["ticket", "product"],
            min_generation=6,
            work_budget=4096,
        ).encode(),
    )
    out["predict_min"] = a.Frame(op=wire.OP_PREDICT, payload=a.PredictShareRequest(cues=[a.Ref("t", "x")]).encode())
    out["arql_search"] = a.parse_arql('search mode sparse sparse "3, 1 2" iso 12345 types doc,msg top 5 episode 9').frame()
    out["arql_iso_uuid"] = a.parse_arql(f'find text "Refund policy" iso uuid "{UUID_STR}" top 3').frame()
    q = a.parse_query(
        f'recall iso 7 types ticket,doc cue "refund" cue sparse 1,2 cue ref customer "c-77" '
        f'cue ref uuid "{UUID_STR}" limit 16 episode 3'
    )
    out["arql_recall"] = q.recall.frame()
    p = a.parse_query('predict iso 9 cue ref event "e-9" cue ref ticket "t-1001" types ticket,product budget 4096 min_generation 2')
    out["arql_predict"] = a.Frame(op=wire.OP_PREDICT, payload=p.predict_share.encode())
    return out


class GoldenTest(unittest.TestCase):
    def test_frames_match_go(self) -> None:
        mine = python_frames()
        self.assertEqual(set(mine), {v["name"] for v in GOLDEN["frames"]})
        for v in GOLDEN["frames"]:
            with self.subTest(v["name"]):
                f = mine[v["name"]]
                self.assertEqual(f.op, v["op"])
                self.assertEqual(f.episode_id, v["episode"])
                self.assertEqual(f.payload.hex(), v["hex"])

    def test_query_terms_match_go(self) -> None:
        for text, ids in GOLDEN["query_terms"].items():
            self.assertEqual(a.query_terms(text), ids, text)

    def test_isolation_keys_match_go(self) -> None:
        for text, key in GOLDEN["iso"].items():
            self.assertEqual(a.hash_isolation_key(text.encode()), key)


class TermsTest(unittest.TestCase):
    def test_term_id_is_fnv1a64(self) -> None:
        self.assertEqual(a.term_id(""), 0xCBF29CE484222325)
        self.assertEqual(a.term_id("a"), 0xAF63DC4C8601EC8C)

    def test_tokenize_matches_engine_reference(self) -> None:
        pairs = a.tokenize("Apple apple, APPLE pie")
        self.assertEqual(len(pairs), 2)
        weights = {p.id: p.weight for p in pairs}
        self.assertEqual(weights[a.term_id("apple")], 3)
        self.assertEqual(weights[a.term_id("pie")], 1)
        self.assertLess(pairs[0].id, pairs[1].id)
        long = a.tokenize("x" * 64 + "aaaaaa " + "x" * 64 + "bbbbbb")
        self.assertEqual(long, [a.TokenWeight(a.term_id("x" * 64), 2.0)])
        self.assertEqual(a.tokenize("  ,.;  "), [])
        self.assertEqual(a.term_ids(a.tokenize("a café")), sorted([a.term_id("a"), a.term_id("caf")]))

    def test_isolation_key_forms(self) -> None:
        u = uuid.UUID(UUID_STR)
        self.assertEqual(a.hash_isolation_key(u), a.hash_isolation_key(u.bytes))
        self.assertNotEqual(a.hash_isolation_key(UUID_STR), a.hash_isolation_key(u))
        self.assertEqual(a.parse_arql(f'find text "x" iso uuid "{UUID_STR}"').isolation_key, a.hash_isolation_key(u))

    def test_new_episode_id_nonzero(self) -> None:
        ids = {a.new_episode_id() for _ in range(64)}
        self.assertNotIn(0, ids)
        self.assertGreater(len(ids), 60)


class FrameTest(unittest.TestCase):
    def test_header_layout(self) -> None:
        b = a.Frame(op=0x20, flags=0x02, stream_id=7, episode_id=9, payload=b"xyz").encode()
        self.assertEqual(len(b), 31)
        self.assertEqual(b[:4], struct.pack("<I", 0x41524252))
        self.assertEqual(b[4:6], b"\x01\x00")
        self.assertEqual(b[6], 0x20)
        self.assertEqual(b[7], 0x02)
        self.assertEqual(struct.unpack("<QQI", b[8:28]), (7, 9, 3))
        f, n = wire.parse_header(b[:28])
        self.assertEqual((f.op, f.flags, f.stream_id, f.episode_id, n), (0x20, 2, 7, 9, 3))

    def test_parse_header_refusals(self) -> None:
        good = a.Frame(op=1).encode()
        with self.assertRaises(a.ProtocolError):
            wire.parse_header(b"XXXX" + good[4:28])
        with self.assertRaises(a.ProtocolError):
            wire.parse_header(good[:4] + b"\x02\x00" + good[6:28])
        big = good[:24] + struct.pack("<I", wire.MAX_FRAME_PAYLOAD + 1)
        with self.assertRaises(a.FrameTooLargeError):
            wire.parse_header(big)


class RequestValidationTest(unittest.TestCase):
    def assertInvalid(self, fn, msg: str = "") -> None:
        with self.assertRaises(a.InvalidRequestError) as cm:
            fn()
        if msg:
            self.assertIn(msg, str(cm.exception))

    def test_search(self) -> None:
        self.assertInvalid(lambda: a.SearchRequest().encode(), "terms or a dense embedding")
        self.assertInvalid(lambda: a.SearchRequest(terms=list(range(257))).encode(), "at most 256")
        self.assertInvalid(lambda: a.SearchRequest(terms=[1], types=[str(i) for i in range(9)]).encode())
        self.assertInvalid(lambda: a.SearchRequest(terms=[1], types="doc").encode(), "not one str")
        self.assertInvalid(lambda: a.SearchRequest(terms=[1], mode=4).encode(), "unknown search mode")
        self.assertInvalid(lambda: a.SearchRequest(terms=[-1]).encode(), "u64")
        self.assertInvalid(lambda: a.SearchRequest(terms=[1], isolation_key=1 << 64).encode(), "u64")
        self.assertInvalid(lambda: a.SearchRequest(terms=[1], limit=True).encode(), "int")
        self.assertInvalid(lambda: a.SearchRequest(embedding=[1e40]).encode(), "f32")
        self.assertInvalid(lambda: a.SearchRequest(embedding=[0.0] * 65536).encode(), "65535")

    def test_recall(self) -> None:
        self.assertInvalid(lambda: a.RecallRequest().encode(), "1..8 cues")
        self.assertInvalid(lambda: a.RecallRequest(cues=[a.Cue.text("x")] * 9).encode(), "1..8 cues")
        self.assertInvalid(lambda: a.RecallRequest(cues=[a.Cue.text("x")], episode=3, new_episode=True).encode())
        self.assertInvalid(lambda: a.RecallRequest(cues=[a.Cue(carried=True)]).encode(), "carried")
        self.assertInvalid(
            lambda: a.RecallRequest(cues=[a.Cue(terms=[1], ref=a.Ref("t", "i"))]).encode(), "one or the other"
        )
        self.assertInvalid(lambda: a.RecallRequest(cues=[a.Cue.carry("t", str(i)) for i in range(4)]).encode(), "carried")
        self.assertInvalid(lambda: a.RecallRequest(cues=[a.Cue.reference("", "i")]).encode(), "non-empty")
        self.assertInvalid(lambda: a.RecallRequest(cues=[a.Cue()]).encode(), "cue 0")

    def test_learn(self) -> None:
        with self.assertRaises(a.NoEpisodeError):
            a.LearnRequest(close=True).encode()
        self.assertInvalid(lambda: a.LearnRequest(episode=1).encode(), "sets acted")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, reward=1.5).encode(), "[-1, 1]")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, reward=math.nan).encode(), "[-1, 1]")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, drew_on=[]).encode(), "1..16")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, drew_on=[a.Ref("t", "x")] * 17).encode(), "1..16")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, reward=1, scoped_reward=True).encode(), "drew_on")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, drew_on=[a.Ref("t", "x")], scoped_reward=True).encode())
        self.assertInvalid(lambda: a.LearnRequest(episode=1, drew_on=[("t", b"x")]).encode(), "not a Ref")
        two = [a.Ref("doc", "a"), a.Ref("doc", "bb")]
        listed = b"\x02" + b"\x03\x00doc\x01\x00a" + b"\x03\x00doc\x02\x00bb"
        self.assertEqual(a.LearnRequest(episode=1, observed=two, close=True).encode(), b"\x14" + listed)
        self.assertEqual(
            a.LearnRequest(episode=1, observed=two, reward=0.5).encode(), b"\x12" + struct.pack("<f", 0.5) + listed
        )
        self.assertInvalid(lambda: a.LearnRequest(episode=1, observed=two, drew_on=two).encode(), "cannot be combined")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, observed=two, acted=True).encode(), "cannot be combined")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, observed=[]).encode(), "observed names 1..16")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, observed=two * 9).encode(), "observed names 1..16")
        self.assertInvalid(lambda: a.LearnRequest(episode=1, observed=[a.Ref("", "x")]).encode(), "observed reference 0")
        self.assertInvalid(
            lambda: a.LearnRequest(episode=1, observed=two, reward=1, scoped_reward=True).encode(), "non-empty drew_on"
        )
        # A reward that rounds into range as f32, as Go's float32 field would, is accepted.
        self.assertEqual(a.LearnRequest(episode=1, reward=1.00000001).encode()[1:], struct.pack("<f", 1.0))

    def test_upsert_and_delete(self) -> None:
        self.assertInvalid(lambda: a.UpsertRequest().encode(), "non-empty")
        self.assertInvalid(lambda: a.UpsertRequest(ref_id=b"x" * 65536).encode(), "u16")
        self.assertInvalid(lambda: a.UpsertRequest(ref_id=12).encode(), "bytes, str or uuid")
        self.assertEqual(
            a.DeleteRequest("doc", "d-1", 5).encode(), bytes.fromhex("0300646f630300642d3101") + struct.pack("<Q", 5)
        )
        self.assertEqual(a.DeleteRequest(ref_id=b"0123456789abcdef").encode()[:6], b"\x04\x00uuid")

    def test_predict(self) -> None:
        self.assertInvalid(lambda: a.PredictShareRequest().encode(), "1..8 cues")
        self.assertInvalid(lambda: a.PredictShareRequest(cues=[a.Ref("t", "x")], work_budget=4097).encode(), "4096")
        self.assertInvalid(lambda: a.PredictShareRequest(cues=[("t", "x")]).encode(), "not a Ref")


class DecodeTest(unittest.TestCase):
    def test_search_hit(self) -> None:
        h = decode_search_hit(search_hit(1.5, 0x08, "uuid", b"0123456789abcdef"))
        self.assertEqual((h.score, h.fired, h.ref_type, h.ref_id), (1.5, True, "uuid", b"0123456789abcdef"))
        self.assertEqual(h.uuid, uuid.UUID(bytes=b"0123456789abcdef"))
        self.assertEqual(h.ref, a.Ref("uuid", b"0123456789abcdef"))
        with self.assertRaises(a.ProtocolError):
            decode_search_hit(search_hit(1, 0, "doc", "d")[:-1])
        res = a.SearchResult()
        decode_search_end(bytes.fromhex("2a00000000000000") + b"\x03\x01", res)
        self.assertEqual((res.episode_id, res.generated), (42, 1))
        with self.assertRaises(a.ProtocolError):
            decode_search_end(b"\x00" * 9, res)

    def test_recall_hit_and_end(self) -> None:
        h = decode_recall_hit(recall_hit(0x01 | 0x04 | 0x08, 0b101, "doc", "d-1"))
        self.assertEqual((h.learned, h.generated, h.fired, h.cues), (True, True, True, 5))
        for bit in (0x01, 0x02, 0x10):
            self.assertTrue(decode_recall_hit(recall_hit(bit, 0, "d", "x")).learned)
        self.assertFalse(decode_recall_hit(recall_hit(0x08, 1, "d", "x")).learned)
        with self.assertRaises(a.ProtocolError):
            decode_recall_hit(recall_hit(0, 0, "d", "x") + b"\x00")
        with self.assertRaises(a.ProtocolError):
            decode_recall_hit(recall_hit(0, 0, "d", "x")[:-1])
        res = a.RecallResult()
        decode_recall_end(recall_end(77, 1, carried=2, generated=3, gen_cues=1, capped=1), res)
        self.assertEqual(res.episode_id, 77)
        self.assertEqual(res.learning, a.RecallLearning(a.LearningOutcome.APPLIED, 2, 3, 1, True))
        self.assertEqual(str(res.learning.outcome), "applied")
        self.assertEqual(str(a.LearningOutcome.NOTHING_YET), "nothing-yet")
        with self.assertRaises(a.ProtocolError):
            decode_recall_end(recall_end(1, 9), res)
        with self.assertRaises(a.ProtocolError):
            decode_recall_end(recall_end(1, 1)[:-1], res)

    def test_acks(self) -> None:
        self.assertTrue(decode_upsert_ack(bytes(8) + b"\x08").fired)
        self.assertFalse(decode_upsert_ack(bytes(9)).fired)
        with self.assertRaises(a.ProtocolError):
            decode_upsert_ack(bytes(8))
        self.assertEqual(decode_learn_ack(b"\x01\x02\x03\x04"), a.LearnReport(1, 2, 3, 4))
        with self.assertRaises(a.ProtocolError):
            decode_learn_ack(b"\x01\x02\x03")
        self.assertEqual(decode_episode_ack(struct.pack("<Q", 5), 0), 5)
        self.assertEqual(decode_episode_ack(struct.pack("<Q", 5), 5), 5)
        for p, asked in ((struct.pack("<Q", 0), 0), (struct.pack("<Q", 6), 5), (b"\x05", 0)):
            with self.assertRaises(a.ProtocolError):
                decode_episode_ack(p, asked)

    def test_predict(self) -> None:
        r = a.PredictShareResult()
        r.hits.append(decode_predict_hit(predict_hit(1, 0.75, "ticket", "t-1", best=1, other=250)))
        r.hits.append(decode_predict_hit(predict_hit(2, 0.25, "ticket", "t-2")))
        decode_predict_end(
            predict_end(2, 0x01, 11, 1, 2, direction=1, dir_work=10, share_work=100, budget=4096), r
        )
        self.assertEqual(r.status, a.PredictStatus.ANSWERED)
        self.assertEqual(str(r.status), "answered")
        self.assertEqual((r.generation, r.unresolved, r.capped, r.truncated), (11, 1, True, False))
        self.assertEqual(r.direction, a.PredictDirection.AVAILABLE)
        self.assertEqual((r.share_work, r.direction_work, r.work_budget), (100, 10, 4096))
        self.assertTrue(r.hits[0].best_guess and not r.hits[1].best_guess)
        self.assertEqual((r.hits[0].chance, r.hits[0].share, r.hits[0].other), (0.75, 0.75, 0.25))
        self.assertFalse(r.not_sure or r.hits[0].alongside)
        r = a.PredictShareResult(hits=[decode_predict_hit(predict_hit(1, 0.5, "t", "a", along=1))])
        decode_predict_end(predict_end(2, 0x08, 1, 0, 1), r)
        self.assertTrue(r.not_sure and r.hits[0].alongside)

    def test_predict_refusals(self) -> None:
        def end(hits, payload):
            r = a.PredictShareResult(hits=list(hits))
            decode_predict_end(payload, r)

        best = decode_predict_hit(predict_hit(1, 0.5, "t", "a", best=1))
        plain = decode_predict_hit(predict_hit(1, 0.5, "t", "a"))
        cases = {
            "length": ([], predict_end(4, 0, 0, 0, 0)[:-1]),
            "status": ([], predict_end(9, 0, 0, 0, 0)),
            "flags": ([], predict_end(4, 0x20, 0, 0, 0)),
            "count": ([plain], predict_end(2, 0, 0, 0, 0)),
            "direction": ([], predict_end(4, 0, 0, 0, 0, direction=5)),
            "two best guesses": ([best, best], predict_end(2, 0, 0, 0, 2, direction=1)),
            "best guess without direction": ([best], predict_end(2, 0, 0, 0, 1)),
            "direction without best guess": ([plain], predict_end(2, 0, 0, 0, 1, direction=1)),
            "unknown flag": ([], predict_end(4, 0x10, 0, 0, 0)),
            "budget": ([], predict_end(4, 0, 0, 0, 0, budget=4097)),
            "work": ([], predict_end(4, 0, 0, 0, 0, share_work=4000, dir_work=200, budget=4096)),
            "stale hits": ([plain], predict_end(5, 0, 0, 0, 1)),
            "incomplete hits": ([plain], predict_end(6, 0x01, 0, 0, 1)),
        }
        for name, (hits, payload) in cases.items():
            with self.subTest(name), self.assertRaises(a.ProtocolError):
                end(hits, payload)
        with self.assertRaises(a.PredictShareUnsupportedError):
            end([], predict_end(4, 0, 0, 0, 0, version=4))
        for bad in (
            predict_hit(1, 0.5, "t", "a", kind=3),
            predict_hit(1, 0.5, "t", "a", best=2),
            predict_hit(1, 0.5, "t", "a", along=2),
            predict_hit(1, 0.5, "t", "a", other=1001),
            predict_hit(1, 0.5, "t", "a", reserved=b"\x00\x00\x01\x00"),
            predict_hit(1, 0.5, "t", "a") + b"\x00",
        ):
            with self.assertRaises(a.ProtocolError):
                decode_predict_hit(bad)

    def test_key_status(self) -> None:
        self.assertEqual(decode_key_status(key_status(True, 9)), a.KeyStatus(True, 9))
        with self.assertRaises(a.ProtocolError):
            decode_key_status(key_status(True, 9)[:-1])


class ConfigTest(unittest.TestCase):
    def test_contradictions(self) -> None:
        import ssl

        for kw in (
            {"plaintext": True, "insecure_skip_verify": True},
            {"plaintext": True, "ssl_context": ssl.create_default_context()},
            {"insecure_skip_verify": True, "ssl_context": ssl.create_default_context()},
        ):
            with self.subTest(kw), self.assertRaises(a.ConfigError):
                a.Config("h:1", **kw).validate()

    def test_addresses(self) -> None:
        self.assertEqual(a.Config("example.com:7474").host_port(), ("example.com", 7474))
        self.assertEqual(a.Config("[::1]:17493").host_port(), ("::1", 17493))
        for bad in ("example.com", "::1:7474", ":7474", "h:0", "h:99999", "h:x", "[::1]"):
            with self.subTest(bad), self.assertRaises(a.ConfigError):
                a.Config(bad).host_port()

    def test_tls_defaults(self) -> None:
        import ssl

        ctx = a.Config("h:1").tls_context()
        self.assertTrue(ctx.check_hostname)
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertGreaterEqual(ctx.minimum_version, ssl.TLSVersion.TLSv1_2)
        insecure = a.Config("h:1", insecure_skip_verify=True).tls_context()
        self.assertEqual(insecure.verify_mode, ssl.CERT_NONE)
        import warnings

        mine = ssl.create_default_context()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            mine.minimum_version = ssl.TLSVersion.TLSv1
        self.assertIs(a.Config("h:1", ssl_context=mine).tls_context(), mine)
        self.assertEqual(mine.minimum_version, ssl.TLSVersion.TLSv1_2)

    def test_token_never_printed(self) -> None:
        secret = "arb_" + "S" * 60
        cfg = a.Config("h:1", token=secret, namespace="n")
        for s in (repr(cfg), str(cfg), f"{cfg}", f"{cfg!r}", repr([cfg])):
            self.assertNotIn(secret, s)
            self.assertIn(a.REDACTED_TOKEN, s)
        self.assertNotIn(a.REDACTED_TOKEN, repr(a.Config("h:1")))

    def test_server_message_sanitized(self) -> None:
        from arbordb.errors import sanitize_server_message

        self.assertEqual(sanitize_server_message(b"bad\x00\x1b[31m\xffend"), "bad??[31m?end")
        self.assertEqual(len(sanitize_server_message(b"x" * 2000)), 512)


if __name__ == "__main__":
    unittest.main()
