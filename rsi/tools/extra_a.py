"""Optional classification tool: probability heads on derived feature views (rsi.core.addon_view)."""
from __future__ import annotations

from .base import BaseTool


class ViewHeads(BaseTool):
    name = "view_heads"
    optional = True
    summary = "Classification: zero-start LDA heads on sensor-block views over the net; picked on validation, drift stress and forward replay."
    params: dict = {}
    symptoms = ["confusion_pair", "temporal_drift", "unseen_objects"]
    risks = "A drift unlike the measured ones can still mislead the pair head."

    def _plans(self, ctx, values, clipped):
        if ctx.task.kind != "classification":
            return []
        return [self.make_plan(ctx, values, clipped, post=[{"op": "view_heads"}])]


TOOLS = [ViewHeads]
