"""Control group: the static model. Every round keeps the parent unchanged (one model call, no training)."""
import os

from rsi.validation.dummy_harness import predict  # noqa: F401  (same prediction entry as the plain harness)


def train(rnd):
    history = rnd.history()
    receipt = rnd.model([{"role": "user", "content": "Round %d: keep the static parent." % rnd.round_index}],
                        max_tokens=min(32, rnd.max_output_tokens), temperature=0)
    rnd.finish(selected_artifact_id=rnd.parent.artifact_id, hypothesis="Keep the starting model.",
               change_summary="No training; the parent is kept.", reason="Static control group; call %s." % receipt.call_id,
               configuration={"static": True}, seed=0, history_ids=[item["id"] for item in history],
               model_call_ids=[receipt.call_id])
