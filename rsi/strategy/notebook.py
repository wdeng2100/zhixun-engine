"""Strategy notebook (spec 5.4): numbered "symptom -> action -> effect" entries kept in /state.

Every decision that read the notebook records which entries it cited, so the record shows
which lesson changed which choice and with what outcome. The notebook has an entry and a
byte limit; when full, entries with the same symptom and action are merged, then the
entries with the smallest measured effect are dropped.

Cautions are a separate short list: one line per round naming the attempts the decision table blocked or
gated and why (at most MAX_CAUTIONS lines of 160 characters). The prompt shows the newest ones after the entries.
"""
from __future__ import annotations

import json
from pathlib import Path

FILE = "notebook.json"
FOLDER = "rsi"
MAX_CAUTIONS = 6  # caution lines kept (one per round, newest last)


def _clip(text, limit):
    text = " ".join(str(text or "").split())
    return text[:limit]


class Notebook:
    def __init__(self, max_entries: int = 20, max_bytes: int = 8000):
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.entries: list[dict] = []
        self.citations: list[dict] = []
        self.cautions: list[dict] = []
        self.next_id = 1

    # ------------------------------------------------------------ entries
    def add(self, symptom, action, effect, *, gain=None, round_index=None, stage=None, source="model",
            flags=()) -> str:
        entry = {"id": self.next_id, "flags": sorted(set(flags or ())), "symptom": _clip(symptom, 80), "action": _clip(action, 80),
                 "effect": _clip(effect, 120), "gain": None if gain is None else round(float(gain), 4),
                 "round": round_index, "stage": stage, "source": source, "merged": 1, "cited_by": []}
        self.next_id += 1
        self.entries.append(entry)
        self._fit()
        return self.label(entry["id"])

    def caution(self, round_index, items) -> str | None:
        """Record this round's blocked or gated attempts, items = [(tool, reason)], as one bounded line."""
        items = [(str(t or "?"), str(r or "")) for t, r in items or []]
        if not items:
            return None
        parts = [f"{_clip(t, 24)}: {_clip(r, 56)}" for t, r in items[:3]]
        more = f" (+{len(items) - 3} more)" if len(items) > 3 else ""
        line = _clip(f"R{round_index} " + "; ".join(parts), 160 - len(more)) + more
        self.cautions = [c for c in self.cautions if c.get("round") != round_index]
        self.cautions = (self.cautions + [{"round": round_index, "line": line}])[-MAX_CAUTIONS:]
        return line

    @staticmethod
    def label(number: int) -> str:
        return f"N{number}"

    def ids(self) -> list[str]:
        return [self.label(e["id"]) for e in self.entries]

    def get(self, label: str) -> dict | None:
        return next((e for e in self.entries if self.label(e["id"]) == label), None)

    def valid(self, labels) -> list[str]:
        """Cited labels that exist, in order, without repeats."""
        known, out = set(self.ids()), []
        for item in labels or []:
            item = str(item).strip()
            if item.isdigit():
                item = "N" + item
            if item in known and item not in out:
                out.append(item)
        return out

    def cite(self, labels, *, round_index, step, choice, outcome=None) -> list[str]:
        """Record that a decision used these entries; returns the valid labels."""
        labels = self.valid(labels)
        for label in labels:
            entry = self.get(label)
            if round_index not in entry["cited_by"]:
                entry["cited_by"].append(round_index)
        self.citations.append({"round": round_index, "step": step, "notes": labels, "choice": choice,
                               "outcome": outcome})
        self.citations = self.citations[-40:]
        return labels

    def settle(self, round_index, outcome) -> None:
        """Attach the measured outcome to this round's citations."""
        for item in self.citations:
            if item["round"] == round_index and item.get("outcome") is None:
                item["outcome"] = outcome

    # ------------------------------------------------------------ limits
    def _size(self) -> int:
        return len(json.dumps(self.to_dict(), ensure_ascii=False).encode("utf-8"))

    def _fit(self) -> None:
        if len(self.entries) <= self.max_entries and self._size() <= self.max_bytes:
            return
        self._merge()
        while self.entries and (len(self.entries) > self.max_entries or self._size() > self.max_bytes):
            # Drop the entry whose measured effect is smallest; unknown effects first, then the oldest.
            victim = min(self.entries, key=lambda e: (e["gain"] is not None, abs(e["gain"] or 0.0), e["id"]))
            self.entries.remove(victim)

    def _merge(self) -> None:
        merged: dict = {}
        for entry in self.entries:
            key = (entry["symptom"].lower(), entry["action"].lower())
            if key not in merged:
                merged[key] = dict(entry)
                continue
            keep = merged[key]
            gains = [g for g in (keep["gain"], entry["gain"]) if g is not None]
            weight = keep["merged"] + entry["merged"]
            if len(gains) == 2:
                keep["gain"] = round((keep["gain"] * keep["merged"] + entry["gain"] * entry["merged"]) / weight, 4)
            elif gains:
                keep["gain"] = gains[0]
            keep["merged"] = weight
            keep["effect"] = entry["effect"]  # the newest measurement
            keep["round"] = entry["round"]
            keep["cited_by"] = sorted(set(keep["cited_by"]) | set(entry["cited_by"]))
            keep["flags"] = sorted(set(keep.get("flags") or ()) | set(entry.get("flags") or ()))
        self.entries = list(merged.values())

    # ------------------------------------------------------------ prompt and storage
    def relevance(self, entry: dict, flags=(), tools=()) -> tuple:
        """Sort key (higher first): shared report flags, then an action naming a listed tool, then recency."""
        flags = set(flags or ())
        shared = len(flags & set(entry.get("flags") or ()))
        text = (entry["symptom"] + " " + entry["action"]).lower()
        shared += sum(1 for f in flags if f.lower() in text)
        named = int(any(t.lower() in entry["action"].lower() for t in tools or ()))
        return shared, named, entry["id"]

    def ranked(self, flags=(), tools=()) -> list[dict]:
        return sorted(self.entries, key=lambda e: self.relevance(e, flags, tools), reverse=True)

    def render(self, max_chars: int = 300, flags=(), tools=(), cautions: int = 2) -> list[str]:
        """Entries as short lines for the prompt, most relevant to the current flags first, then up to ``cautions``
        newest caution lines ("caution R<round> tool: reason"), which take at most a third of ``max_chars``."""
        warn, room = [], max_chars // 3
        for item in reversed(self.cautions[-cautions:] if cautions else []):
            line = "caution " + item["line"]
            if len(line) > room:
                break
            warn.insert(0, line)
            room -= len(line)
        lines = []
        total = sum(len(line) for line in warn)
        for entry in self.ranked(flags, tools):
            gain = "" if entry["gain"] is None else f" ({entry['gain']:+.0%})"
            line = f"{self.label(entry['id'])} {entry['symptom']} -> {entry['action']}: {entry['effect']}{gain}"
            if total + len(line) > max_chars:
                if lines:
                    break
                line = line[:max(0, max_chars - total)]
                if not line:
                    break
            lines.append(line)
            total += len(line)
        return lines + warn

    def to_dict(self) -> dict:
        return {"version": 1, "next_id": self.next_id, "max_entries": self.max_entries, "max_bytes": self.max_bytes,
                "entries": self.entries, "citations": self.citations, "cautions": self.cautions}

    @classmethod
    def from_dict(cls, data: dict) -> "Notebook":
        book = cls(int(data.get("max_entries", 20)), int(data.get("max_bytes", 8000)))
        book.entries = list(data.get("entries", []))
        book.citations = list(data.get("citations", []))
        book.cautions = list(data.get("cautions", []))[-MAX_CAUTIONS:]
        book.next_id = int(data.get("next_id", len(book.entries) + 1))
        return book

    def save(self, state_dir: Path) -> None:
        folder = Path(state_dir) / FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        (folder / FILE).write_text(json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, state_dir: Path | None) -> "Notebook":
        if state_dir:
            try:
                return cls.from_dict(json.loads((Path(state_dir) / FOLDER / FILE).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        return cls()
