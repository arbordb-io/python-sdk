# ArborDB Python SDK

[ArborDB](https://arbordb.io) is a managed database that learns which results helped. You store
references to your own records, search them, and report what was used and how it went.

Use the Python client to store references, retrieve records by keyword or vector, and send feedback
for an episode. A `Client` pools connections to one namespace and is safe to share across threads.
The client uses only the standard library.

## Install

Using Python 3.12 or later:

```sh
pip install arbordb
```

```python
import arbordb
```

## See a result change

Set `ARBOR_ADDR` to your instance hostname and port, and `ARBOR_API_KEY` to a key that can use the
`docs` namespace. The example models a ticket about a duplicate charge from a customer on the Pro
plan, which the agent resolves with the refund policy.

```python
import os
import time

import arbordb as arbor

billing_faq = arbor.Ref("doc", "billing-faq")
refund_policy = arbor.Ref("doc", "refund-policy")
topic = arbor.Ref("topic", "duplicate-charge")
plan = arbor.Ref("plan", "pro")


def recall(client, label, new_episode):
    result = client.recall(
        arbor.RecallRequest(
            cues=[
                arbor.Cue(terms=arbor.query_terms("refund for duplicate charges")),
                arbor.Cue(ref=topic),
                arbor.Cue(ref=plan),
            ],
            types=["doc"],
            new_episode=new_episode,
        ),
        timeout=10,
    )
    for hit in result.hits:
        print(f"{label} {hit.ref_type}/{hit.ref_id.decode()} learned={hit.learned}")
    return result


with arbor.connect(
    addr=os.environ["ARBOR_ADDR"],  # <slug>.instances.arbordb.io:7474
    token=os.environ["ARBOR_API_KEY"],
    namespace="docs",
) as client:
    # Store two articles, and the topic and plan that describe the ticket.
    for ref, text in [
        (billing_faq, "Billing help for duplicate charges and invoices."),
        (refund_policy, "Refund policy for recent purchases."),
        (topic, "duplicate charge"),
        (plan, "pro"),
    ]:
        client.upsert_atom(arbor.UpsertRequest(ref.ref_type, ref.ref_id, sparse=arbor.tokenize(text)))

    before = recall(client, "before:", True)

    # The agent used the refund policy. Report it with the topic and plan.
    client.learn(
        arbor.LearnRequest(
            episode=before.episode_id,
            drew_on=[topic, plan, refund_policy],
            reward=1.0,
            close=True,
        )
    )

    print("Feedback sent. Waiting 20 seconds.")
    time.sleep(20)
    recall(client, "after: ", False)
```

```text
before: doc/billing-faq learned=False
before: doc/refund-policy learned=False
Feedback sent. Waiting 20 seconds.
after:  doc/refund-policy learned=True
```

Feedback takes effect after a short delay, so the example waits. Your application doesn't need to.

Use the returned type and ID to fetch the original record. On a fresh namespace, Recall
returns direct cue matches. Once Arbor has relevant feedback, learned hits appear first.
A hit with `related` set was returned by association rather than as an exact match for the cues
together, so show it as a related result, not as the answer.

Check the prediction status before reading a hit. Each hit carries a **chance** between 0 and
1, in steps of 0.001. The hit marked **best guess** is the one Arbor would pick; `best_guess` is
set on at most one hit. When the top chances are tied or nothing is decided, Arbor is
**not sure**: `not_sure` is true and no hit is a best guess, so do not treat the first hit as the
answer. Chances are given per type of answer: the chances of one type's alternatives add up to at
most 1, and **other** (`other`, a fraction from 0 to 1) is the part of that type given to no hit.
A hit marked **alongside** (`alongside`) comes with others of its type; its chance is its own and
belongs in no sum, so never add up or rescale such chances. Compare chances only within one
prediction. Prediction costs more than Recall. If you need to read feedback you just submitted,
pass the key’s generation from `observe_status` as `min_generation`. Treat the value as opaque.

## Conventions

- A reference is `Ref(ref_type, ref_id)` plus an optional isolation key. `ref_id` is `bytes`; a
  `str` is sent as UTF-8 and a `uuid.UUID` as its 16 raw bytes. `upsert(id, ...)` and `delete(id)`
  address the reference type `"uuid"`.
- Isolation keys, episode ids, term ids and generations are `int`s in the u64 range. Use
  `hash_isolation_key` and `new_episode_id`; `0` means none.
- Learning is opt-in per request through an episode id (`episode`, `new_episode` on a recall, or
  `open_episode`). Without one nothing is learned.
- `record(refs, isolation_key)` teaches that stored references happened together, with no search or
  recall. Use `drew_on` on `learn` for results you actually used.
- `term_id`, `tokenize` and `query_terms` produce the same ids as the other SDKs. Every writer to a
  namespace must use the same tokenizer version.
- `arql` runs an ARQL search; `parse_query` also compiles `recall` and `predict` queries.

## Connecting

TLS is on by default and verifies the server against the system roots. Pass `ssl_context` to trust
a private CA. `plaintext` and `insecure_skip_verify` are explicit opt-ins for local development;
neither is for production, and they cannot be combined. The API key is never shown by `repr` or
`str`.

`connect_timeout` (10 seconds by default) bounds each dial and handshake. Every operation takes a
`timeout` in seconds, and `request_timeout` sets the default; without either a request waits as
long as the server takes. A request that times out drops its connection and raises
`ArborTimeoutError`, which is a `TimeoutError`.

## Testing your code

Write against the `ArborClient` protocol and use `MockClient` in tests. Pass a handler for each
operation you care about; the rest validate their request and return empty results. `calls`
records every call.

```python
mock = arbor.MockClient(search=lambda req: arbor.SearchResult(hits=[arbor.SearchHit("doc", b"d-1", 1.0)]))
```

## Tests

`python -m unittest discover -s tests -t .` runs the unit tests against an in-process fake server.
The wire encodings are checked byte for byte against the Go SDK.

To run the live tests, set `ARBOR_IT_ADDR`, `ARBOR_IT_TOKEN`, optionally `ARBOR_IT_NAMESPACE`, and
`ARBOR_IT_TLS=1` for a TLS server, then run `python -m unittest tests.test_integration`.

## Documentation

Guides and concepts: [docs.arbordb.io](https://docs.arbordb.io).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
