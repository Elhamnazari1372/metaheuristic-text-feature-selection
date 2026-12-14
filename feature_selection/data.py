"""Read Reuters-21578 Distribution 1.0 without extracting the archive."""
from __future__ import annotations

import html
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOPICS = ("acq", "corn", "crude", "earn", "grain", "interest",
          "money-fx", "ship", "trade", "wheat")
PAPER_TOPICS = tuple(t for t in TOPICS if t != "grain")


@dataclass(frozen=True)
class Document:
    identifier: str
    text: str
    topic: str


def _text(value: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def read_reuters(archive, topics=TOPICS):
    """Return the ModLewis train/test sets with one row per selected topic.

    Documents with multiple selected topics yield multiple rows, retaining
    their original document ID so cross-validation can group them.
    """
    path = Path(archive)
    if not path.is_file():
        raise FileNotFoundError(f"Reuters archive not found: {path}. See data/README.md.")
    topics = set(topics)
    splits = {"TRAIN": [], "TEST": []}
    with tarfile.open(path, "r:gz") as tar:
        for member in sorted(tar.getmembers(), key=lambda m: m.name):
            if not member.isfile() or not re.fullmatch(r"reut2-\d{3}\.sgm", Path(member.name).name):
                continue
            with tar.extractfile(member) as stream:
                content = stream.read().decode("latin-1")
            for match in re.finditer(r"<REUTERS\b([^>]*)>(.*?)</REUTERS>", content, re.S):
                attrs = dict(re.findall(r'(\w+)="([^"]*)"', match[1]))
                split = attrs.get("LEWISSPLIT")
                if split not in splits or attrs.get("TOPICS") not in {"YES", "NO"}:
                    continue
                record = match[2]
                section = re.search(r"<TOPICS>(.*?)</TOPICS>", record, re.S)
                if not section:
                    continue
                labels = set(re.findall(r"<D>(.*?)</D>", section[1], re.S)) & topics
                if not labels:
                    continue
                body = re.search(r"<BODY>(.*?)</BODY>", record, re.S)
                text = _text(body[1]) if body else ""
                if not text:
                    title = re.search(r"<TITLE>(.*?)</TITLE>", record, re.S)
                    text = _text(title[1]) if title else ""
                if not text:
                    continue
                for label in sorted(labels):
                    splits[split].append(Document(attrs["NEWID"], text, label))
    if not splits["TRAIN"] or not splits["TEST"]:
        raise ValueError("No matching Reuters documents found in one or both splits.")
    return splits["TRAIN"], splits["TEST"]


def limit_per_topic(rows, limit, seed):
    """Optional deterministic downsampling for quick demonstrations."""
    if limit is None:
        return list(rows)
    if limit < 2:
        raise ValueError("Per-topic limit must be at least two.")
    rng = np.random.default_rng(seed)
    result = []
    for topic in sorted({row.topic for row in rows}):
        candidates = [row for row in rows if row.topic == topic]
        indices = rng.choice(len(candidates), min(limit, len(candidates)), replace=False)
        result.extend(candidates[int(i)] for i in indices)
    return result


def synthetic_documents():
    """Small original text fixture for tests, not a Reuters result."""
    categories = {
        "grain": "wheat corn harvest grain crop farm",
        "earn": "earnings profit revenue income stock company",
        "crude": "oil crude refinery petroleum barrel energy",
    }
    train, test = [], []
    for topic, words in categories.items():
        for i in range(12):
            row = Document(f"{topic}-{i}", f"{words} report market report item{i % 3}", topic)
            (train if i < 8 else test).append(row)
    return train, test
