"""The client against a scripted in-process server: round trips, errors, bounds, timeouts, TLS."""

from __future__ import annotations

import socket
import ssl
import struct
import threading
import time
import unittest
from unittest import mock

import arbordb as a
from arbordb import wire
from arbordb.wire import Frame

from .fakeserver import (
    FIXTURES,
    FakeServer,
    SilentListener,
    key_status,
    le64,
    predict_end,
    predict_hit,
    recall_end,
    recall_hit,
    search_end,
    search_hit,
)


def ack(payload: bytes = b"") -> list[Frame]:
    return [Frame(op=wire.OP_ACK, payload=payload)]


def result_end(payload: bytes) -> Frame:
    return Frame(op=wire.OP_RESULT_END, payload=payload)


def result(payload: bytes) -> Frame:
    return Frame(op=wire.OP_RESULT, payload=payload)


def error(msg: bytes) -> list[Frame]:
    return [Frame(op=wire.OP_ERROR, payload=msg)]


class ServerCase(unittest.TestCase):
    def serve(self, handle=None, **kw) -> FakeServer:
        s = FakeServer(handle, **kw)
        self.addCleanup(s.close)
        return s

    def client(self, s: FakeServer, **kw) -> a.Client:
        c = s.client(**kw)
        self.addCleanup(c.close)
        return c


class RoundTripTest(ServerCase):
    def test_handshake_and_ping(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)] if f.op == wire.OP_PING else [])
        c = self.client(s)
        c.ping()
        auth = s.auths.get(timeout=1)
        self.assertEqual(auth, b"\x03\x00tok\x07\x00default")
        self.assertEqual(s.requests.get(timeout=1).op, wire.OP_PING)

    def test_search(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            return [
                result(search_hit(2.5, 0x08, "doc", "d-1")),
                result(search_hit(1.0, 0, "uuid", b"0123456789abcdef")),
                result_end(search_end(f.episode_id, 2, 1)),
            ]

        s = self.serve(handle)
        c = self.client(s)
        req = a.SearchRequest(terms=a.query_terms("apple"), limit=5, episode=42)
        res = c.search(req)
        sent = s.requests.get(timeout=1)
        self.assertEqual((sent.op, sent.episode_id, sent.payload), (wire.OP_SEARCH, 42, req.encode()))
        self.assertEqual([h.ref_id for h in res.hits], [b"d-1", b"0123456789abcdef"])
        self.assertTrue(res.hits[0].fired)
        self.assertEqual((res.episode_id, res.generated), (42, 1))
        self.assertIsNotNone(res.hits[1].uuid)

    def test_server_error_keeps_connection(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            if f.op == wire.OP_FLUSH:
                return error(b"no namespace")
            return [Frame(op=wire.OP_PONG)]

        s = self.serve(handle)
        c = self.client(s)
        with self.assertRaises(a.ServerError) as cm:
            c.flush()
        self.assertEqual((cm.exception.op, cm.exception.message), (wire.OP_FLUSH, "no namespace"))
        c.ping()
        self.assertEqual(s.accepted, 1, "a ServerError must leave the connection pooled")

    def test_streamed_error_keeps_connection(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            if f.op == wire.OP_SEARCH:
                return [result(search_hit(1, 0, "doc", "x")), Frame(op=wire.OP_ERROR, payload=b"boom")]
            return [Frame(op=wire.OP_PONG)]

        s = self.serve(handle)
        c = self.client(s)
        with self.assertRaises(a.ServerError):
            c.search(a.SearchRequest(terms=[1]))
        c.ping()
        self.assertEqual(s.accepted, 1)

    def test_recall(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            return [
                result(recall_hit(0x01 | 0x08, 0, "doc", "learned")),
                result(recall_hit(0x08, 0b11, "doc", "direct")),
                result_end(recall_end(f.episode_id or 777, 1, carried=1)),
            ]

        s = self.serve(handle)
        c = self.client(s)
        req = a.RecallRequest(cues=[a.Cue.text("refund"), a.Cue.carry("ticket", "t-1")], new_episode=True)
        res = c.recall(req)
        sent = s.requests.get(timeout=1)
        self.assertEqual((sent.op, sent.episode_id, sent.payload), (wire.OP_RECALL, 0, req.encode()))
        self.assertEqual(res.episode_id, 777)
        self.assertEqual(res.learning.outcome, a.LearningOutcome.APPLIED)
        self.assertEqual(res.learning.carried, 1)
        self.assertEqual([(h.ref_id, h.learned, h.cues) for h in res.hits], [(b"learned", True, 0), (b"direct", False, 3)])

    def test_malformed_recall_hit_drops_connection(self) -> None:
        s = self.serve(
            lambda f: [result(recall_hit(0, 0, "d", "x") + b"\x00"), result_end(recall_end(0, 3))]
            if f.op == wire.OP_RECALL
            else [Frame(op=wire.OP_PONG)]
        )
        c = self.client(s)
        with self.assertRaises(a.ProtocolError):
            c.recall(a.RecallRequest(cues=[a.Cue.text("x")]))
        c.ping()
        self.assertEqual(s.accepted, 2, "a protocol error must discard the connection")

    def test_unexpected_op_is_refused(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)])
        c = self.client(s)
        with self.assertRaises(a.ProtocolError):
            c.recall(a.RecallRequest(cues=[a.Cue.text("x")]))
        with self.assertRaises(a.ProtocolError):
            c.flush()

    def test_upsert_delete_learn(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            if f.op == wire.OP_UPSERT:
                return ack(bytes(8) + (b"\x08" if f.episode_id else b"\x00"))
            if f.op == wire.OP_LEARN:
                return ack(b"\x01\x00\x03\x00")
            return ack()

        s = self.serve(handle)
        c = self.client(s)
        self.assertTrue(c.upsert_atom(a.UpsertRequest(ref_type="doc", ref_id="d", sparse=a.tokenize("x"), episode=5)).fired)
        self.assertFalse(c.upsert(b"0123456789abcdef", sparse=a.tokenize("x"), isolation_key=3).fired)
        c.delete(b"0123456789abcdef", isolation_key=3)
        c.delete_ref("doc", "d")
        rep = c.learn(a.LearnRequest(episode=5, drew_on=[a.Ref("doc", "d")], reward=1, close=True))
        self.assertEqual(rep, a.LearnReport(drew_on=1, trace=3))
        frames = [s.requests.get(timeout=1) for _ in range(5)]
        self.assertEqual([f.op for f in frames], [0x10, 0x10, 0x11, 0x11, 0x12])
        self.assertEqual(frames[1].payload[:25], b"\x04\x00uuid\x10\x000123456789abcdef\x06")
        self.assertEqual(frames[2].payload, a.DeleteRequest("uuid", b"0123456789abcdef", 3).encode())
        self.assertEqual(frames[3].payload, b"\x03\x00doc\x01\x00d")
        self.assertEqual(frames[4].episode_id, 5)
        with self.assertRaises(a.InvalidRequestError):
            c.upsert(b"short")

    def test_learn_unknown_episode(self) -> None:
        s = self.serve(lambda f: error(b"unknown episode"))
        c = self.client(s)
        with self.assertRaises(a.ServerError) as cm:
            c.learn(a.LearnRequest(episode=9, close=True))
        self.assertEqual(cm.exception.message, "unknown episode")
        with self.assertRaises(a.NoEpisodeError):
            c.learn(a.LearnRequest(close=True))

    def test_open_episode(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            return ack(le64(f.episode_id or 4242))

        s = self.serve(handle)
        c = self.client(s)
        self.assertEqual(c.open_episode(7), 4242)
        sent = s.requests.get(timeout=1)
        self.assertEqual((sent.op, sent.episode_id, sent.payload), (wire.OP_EPISODE, 0, le64(7)))
        c.open_episode_id(7, 99)
        self.assertEqual(s.requests.get(timeout=1).episode_id, 99)
        with self.assertRaises(a.NoEpisodeError):
            c.open_episode_id(7, 0)

    def test_record(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            return ack(le64(4242)) if f.op == wire.OP_EPISODE else ack(b"\x02\x00\x00\x00")

        s = self.serve(handle)
        c = self.client(s)
        for bad in ([], [a.Ref("doc", "a")] * 17, [a.Ref("", "a")]):
            with self.assertRaises(a.InvalidRequestError):
                c.record(bad, 7)
        self.assertTrue(s.requests.empty(), "an invalid record never reaches the wire")
        refs = [a.Ref("doc", "a"), a.Ref("doc", "b")]
        self.assertEqual(c.record(refs, 7), a.LearnReport(drew_on=2))
        opened, learned = s.requests.get(timeout=1), s.requests.get(timeout=1)
        self.assertEqual((opened.op, opened.episode_id, opened.payload), (wire.OP_EPISODE, 0, le64(7)))
        self.assertEqual((learned.op, learned.episode_id), (wire.OP_LEARN, 4242))
        self.assertEqual(learned.payload, a.LearnRequest(episode=1, observed=refs, close=True).encode())

    def test_record_timeout_bounds_both_requests(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            time.sleep(0.3)
            return ack(le64(4242)) if f.op == wire.OP_EPISODE else ack(b"\x01\x00\x01\x00")

        c = self.client(self.serve(handle))
        with self.assertRaises(a.ArborTimeoutError):
            c.record([a.Ref("doc", "a")], timeout=0.45)

    def test_open_episode_rejects_bad_ack(self) -> None:
        s = self.serve(lambda f: ack(le64(f.episode_id + 1)))
        c = self.client(s)
        with self.assertRaises(a.ProtocolError):
            c.open_episode_id(0, 5)

    def test_predict_and_observe(self) -> None:
        def handle(f: Frame) -> list[Frame]:
            if f.op == wire.OP_OBSERVE:
                return [result(key_status(True, 12))]
            return [
                result(predict_hit(1, 0.6, "ticket", "t-2", best=1)),
                result(predict_hit(2, 0.4, "ticket", "t-3")),
                result_end(predict_end(2, 0, 12, 0, 2, direction=1, share_work=50, dir_work=5)),
            ]

        s = self.serve(handle)
        c = self.client(s)
        st = c.observe_status(3)
        self.assertEqual(st, a.KeyStatus(True, 12))
        self.assertEqual(s.requests.get(timeout=1).payload, b"\x16" + le64(3))
        req = a.PredictShareRequest(cues=[a.Ref("ticket", "t-1")], min_generation=st.generation)
        p = c.predict_share(req)
        sent = s.requests.get(timeout=1)
        self.assertEqual((sent.op, sent.episode_id, sent.payload), (wire.OP_PREDICT, 0, req.encode()))
        self.assertEqual(p.status, a.PredictStatus.ANSWERED)
        self.assertEqual(p.direction, a.PredictDirection.AVAILABLE)
        self.assertEqual([h.ref_id for h in p.hits if h.best_guess], [b"t-2"])
        self.assertEqual((p.share_work, p.direction_work), (50, 5))

    def test_predict_on_older_server_is_unsupported(self) -> None:
        for msg in (b"unknown op", b"predict version unsupported"):
            with self.subTest(msg):
                s = self.serve(lambda f, m=msg: error(m))
                c = self.client(s)
                with self.assertRaises(a.PredictShareUnsupportedError):
                    c.predict_share(a.PredictShareRequest(cues=[a.Ref("t", "x")]))

    def test_arql_uses_wire_search(self) -> None:
        s = self.serve(lambda f: [result_end(search_end(0, 0, 0))])
        c = self.client(s)
        c.arql('find text "pear tart" iso $k top 3', {"k": 11})
        sent = s.requests.get(timeout=1)
        self.assertEqual(sent.op, wire.OP_SEARCH)
        self.assertEqual(sent.payload, a.SearchRequest(terms=a.query_terms("pear tart"), limit=3, isolation_key=11).encode())

    def test_requests_carry_no_namespace(self) -> None:
        s = self.serve(lambda f: [result_end(search_end(0, 0, 0))])
        c = self.client(s)
        c.search(a.SearchRequest(terms=a.query_terms("x")))
        self.assertNotIn(b"default", s.requests.get(timeout=1).payload)

    def test_capab_is_ignored(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)], capab=b"\x01\x01\x01")
        self.client(s).ping()

    def test_stream_ids_increase(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)])
        c = self.client(s)
        c.ping()
        c.ping()
        a1, a2 = s.requests.get(timeout=1), s.requests.get(timeout=1)
        self.assertLess(a1.stream_id, a2.stream_id)

    def test_concurrent_use(self) -> None:
        s = self.serve(lambda f: [result(search_hit(1, 0, "doc", str(f.stream_id))), result_end(search_end(0, 1, 0))])
        c = self.client(s, max_conns=4)
        errors: list[BaseException] = []

        def work() -> None:
            try:
                for _ in range(25):
                    r = c.search(a.SearchRequest(terms=[1]))
                    assert len(r.hits) == 1
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        ts = [threading.Thread(target=work) for _ in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(c._idle), 4)

    def test_closed_client(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)])
        with s.client() as c:
            c.ping()
        with self.assertRaises(a.ClientClosedError):
            c.ping()
        c.close()


class BoundsTest(ServerCase):
    def hits(self, n: int) -> list[Frame]:
        return [result(search_hit(1, 0, "doc", str(i))) for i in range(n)] + [result_end(search_end(0, min(n, 255), 0))]

    def test_search_stops_at_requested_limit(self) -> None:
        s = self.serve(lambda f: self.hits(4))
        with self.assertRaises(a.ProtocolError):
            self.client(s).search(a.SearchRequest(terms=[1], limit=3))

    def test_recall_stops_at_limit(self) -> None:
        frames = [result(recall_hit(0, 1, "d", str(i))) for i in range(3)] + [result_end(recall_end(0, 3))]
        s = self.serve(lambda f: frames)
        with self.assertRaises(a.ProtocolError):
            self.client(s).recall(a.RecallRequest(cues=[a.Cue.text("x")], limit=2))

    def test_stream_hard_maximum(self) -> None:
        s = self.serve(lambda f: self.hits(wire.MAX_RESULT_HITS + 1))
        with self.assertRaises(a.ProtocolError):
            self.client(s).search(a.SearchRequest(terms=[1]))

    def test_stream_bounds_total_bytes(self) -> None:
        s = self.serve(lambda f: self.hits(10))
        c = self.client(s)
        with mock.patch.object(wire, "MAX_RESPONSE_BYTES", 100), self.assertRaises(a.ProtocolError):
            c.search(a.SearchRequest(terms=[1]))

    def test_oversized_frame_discards_connection(self) -> None:
        def raw(sock: socket.socket, f: Frame) -> bool:
            if f.op == wire.OP_PING:
                sock.sendall(Frame(op=wire.OP_PONG, stream_id=f.stream_id).encode())
                return True
            hdr = struct.pack("<IHBBQQI", wire.FRAME_MAGIC, 1, wire.OP_RESULT, 0, f.stream_id, 0, wire.MAX_FRAME_PAYLOAD + 1)
            sock.sendall(hdr)
            return True

        s = self.serve(raw=raw)
        c = self.client(s)
        with self.assertRaises(a.FrameTooLargeError):
            c.search(a.SearchRequest(terms=[1]))
        c.ping()
        self.assertEqual(s.accepted, 2)

    def test_server_closing_midway_is_connection_lost(self) -> None:
        s = self.serve(raw=lambda sock, f: False)
        c = self.client(s)
        with self.assertRaises(a.ConnectionLostError):
            c.ping()


class TimeoutTest(ServerCase):
    def test_handshake_bounded_by_connect_timeout(self) -> None:
        ln = SilentListener()
        self.addCleanup(ln.close)
        t0 = time.monotonic()
        with self.assertRaises(a.ArborTimeoutError) as cm:
            a.connect(addr=ln.addr, namespace="default", plaintext=True, connect_timeout=0.3)
        self.assertIsInstance(cm.exception, TimeoutError)
        self.assertLess(time.monotonic() - t0, 3)

    def test_tls_dial_bounded_by_connect_timeout(self) -> None:
        ln = SilentListener()
        self.addCleanup(ln.close)
        t0 = time.monotonic()
        with self.assertRaises(a.ArborTimeoutError):
            a.connect(addr=ln.addr, namespace="default", connect_timeout=0.3)
        self.assertLess(time.monotonic() - t0, 3)

    def test_stalled_request_times_out_and_is_discarded(self) -> None:
        def handle(f: Frame) -> list[Frame] | None:
            return None if f.op == wire.OP_FLUSH else [Frame(op=wire.OP_PONG)]

        s = self.serve(handle)
        c = self.client(s)
        t0 = time.monotonic()
        with self.assertRaises(a.ArborTimeoutError):
            c.flush(timeout=0.3)
        self.assertLess(time.monotonic() - t0, 3)
        c.ping()
        self.assertEqual(s.accepted, 2, "a timed-out connection must not be pooled")

    def test_request_timeout_default_and_override(self) -> None:
        s = self.serve(lambda f: None if f.op == wire.OP_FLUSH else [Frame(op=wire.OP_PONG)])
        c = self.client(s, request_timeout=0.2)
        with self.assertRaises(a.ArborTimeoutError):
            c.flush()
        c.ping(timeout=None)

    def test_refused_dial_is_connect_error(self) -> None:
        sock = socket.create_server(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        with self.assertRaises(a.ConnectError) as cm:
            a.connect(addr=f"127.0.0.1:{port}", namespace="default", plaintext=True)
        self.assertIsInstance(cm.exception, ConnectionError)

    def test_refused_auth_is_handshake_error(self) -> None:
        s = self.serve(handshake=False, raw=None)
        s.handle = lambda f: error(b"auth failed") if f.op == wire.OP_AUTH else []
        with self.assertRaises(a.HandshakeError) as cm:
            s.client()
        self.assertIn("auth failed", str(cm.exception))


class TLSTest(ServerCase):
    def test_tls_is_default_against_plaintext_server(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)])
        with self.assertRaises(a.ConnectError) as cm:
            a.connect(addr=s.addr, token="tok", namespace="default", connect_timeout=2)
        self.assertIn("TLS is the default", str(cm.exception))

    def test_untrusted_certificate_is_refused(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)], tls=True)
        with self.assertRaises(a.ConnectError):
            s.client(connect_timeout=2)

    def test_tls_with_own_ca(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)], tls=True)
        ctx = ssl.create_default_context(cafile=str(FIXTURES / "test-cert.pem"))
        c = self.client(s, ssl_context=ctx)
        c.ping()
        self.assertEqual(s.auths.get(timeout=1), b"\x03\x00tok\x07\x00default")

    def test_tls_insecure_skip_verify(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)], tls=True)
        self.client(s, insecure_skip_verify=True).ping()

    def test_client_repr_hides_token(self) -> None:
        s = self.serve(lambda f: [Frame(op=wire.OP_PONG)])
        c = a.connect(addr=s.addr, token="arb_supersecret", namespace="default", plaintext=True)
        self.addCleanup(c.close)
        self.assertNotIn("supersecret", repr(c))


if __name__ == "__main__":
    unittest.main()
