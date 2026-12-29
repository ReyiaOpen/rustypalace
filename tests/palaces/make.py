#!/usr/bin/env python3
"""Makes the old palaces that tests/import.rs imports, with MemPalace's own code.

Needs mempalace, pymilvus and milvus-lite: python make.py OUTPUT_FOLDER
Vectors are those of RustyPalace's `hash` embedder, so that the tests need no model.
"""

import hashlib
import json
import os
import re
import sqlite3
import struct
import sys
import tarfile
import tempfile

import numpy as np

work = tempfile.mkdtemp()
os.environ["HOME"] = work
os.environ["MEMPALACE_PALACE_PATH"] = f"{work}/chroma/palace"

import chromadb  # noqa: E402
from mempalace.backends.base import PalaceRef  # noqa: E402
from mempalace.backends.registry import get_backend  # noqa: E402
from mempalace.knowledge_graph import KnowledgeGraph  # noqa: E402
from mempalace.logstream import Logstream  # noqa: E402
from mempalace.revisions import append_drawer_revisions  # noqa: E402

DRAWERS = "mempalace_drawers"


def vector(text):
    v = np.zeros(384, dtype=np.float32)
    for word in re.findall(r"\w{2,}", text.lower()):
        h = int(hashlib.sha256(word.encode()).hexdigest()[:15], 16)
        v[h % 384] += 1.0 if h & (1 << 40) == 0 else -1.0
    return (v / np.linalg.norm(v)).tolist()


def put(collection, numbers, word):
    texts = [f"row number{i} says {word}{i % 7} about thing{i * 31 % 1000}" for i in numbers]
    metas = [{"wing": f"w{i % 2}", "room": "r", "n": i, "third": i / 3, "even": i % 2 == 0,
              "source_file": f"/files/é{i}"} for i in numbers]
    collection.upsert(ids=[f"drawer_{i}" for i in numbers], documents=texts, metadatas=metas,
                      embeddings=[vector(t) for t in texts])


def chroma(folder):
    """The index holds the first 40 rows, the queue the next ones. The last writes are only
    queued, as when a program stops before Chroma has carried them out."""
    client = chromadb.PersistentClient(folder)
    c = client.create_collection(DRAWERS, embedding_function=None, metadata={
        "hnsw:space": "cosine", "hnsw:batch_size": 10, "hnsw:sync_threshold": 20})
    for start in range(0, 50, 10):
        put(c, range(start, start + 10), "first")
    put(c, [5, 6], "second")
    c.delete(ids=["drawer_1"])
    client.clear_system_cache()
    db = sqlite3.connect(f"{folder}/chroma.sqlite3")
    topic, last = db.execute("SELECT topic, max(seq_id) FROM embeddings_queue").fetchone()

    def queue(kind, name, text=None, meta=None):
        nonlocal last
        last += 1
        meta = {**(meta or {}), **({"chroma:document": text} if text else {})}
        packed = struct.pack("<384f", *vector(text)) if text else None
        db.execute("INSERT INTO embeddings_queue (seq_id, operation, topic, id, vector, encoding, "
                   "metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (last, kind, topic, name, packed, "FLOAT32" if text else None, json.dumps(meta)))

    queue(2, "drawer_10", "queued text about ten", {"wing": "w0", "n": 1000})
    queue(3, "drawer_11")
    queue(1, "drawer_12", None, {"room": "moved", "n": None})
    queue(2, "drawer_99", "queued text about ninety nine", {"wing": "w1", "room": "r"})
    db.commit()
    db.execute("VACUUM")
    db.close()


def files(folder):
    with KnowledgeGraph(db_path=f"{folder}/knowledge_graph.sqlite3") as kg:
        kg.add_entity("Ada O'Neil", "person", {"born": 1990})
        kg.add_triple("Ada O'Neil", "works on", "under_score 100%", valid_from="2026-01-05")
        kg.add_triple("Ada O'Neil", "lives in", "Aarhus", valid_from="2025-01-01")
        kg.invalidate("Ada O'Neil", "lives in", "Aarhus", ended="2026-02-01")
    with Logstream(db_path=f"{folder}/logstream.sqlite3") as log:
        a = log.put_artifact(kind="patch", content="--- a\n+++ b\n", created_by="ada")
        for i in range(2):
            log.append_event(type="task.request", stream="proj", room="build", from_agent="ada",
                             to_agent="bob", body=f"build {i} ü", artifact_ids=[a["id"]][:i])
    append_drawer_revisions(folder, [("drawer_5", "row number5 says first5", {"wing": "w1"})])
    ends = {"source": {"wing": "w0", "room": "r"}, "target": {"wing": "w1", "room": "r"}}
    other = {"source": {"wing": "w0", "room": "r"}, "target": {"wing": "elsewhere", "room": "r"}}
    with open(f"{folder}/../tunnels.json", "w") as f:
        at = "2026-01-02T03:04:05+00:00"
        json.dump([{"id": "aaaa", **ends, "label": "same", "kind": "explicit", "created_at": at},
                   {"id": "bbbb", **other, "label": "", "kind": "topic", "created_at": at}], f)


def through_mempalace(folder, backend):
    c = get_backend(backend).get_collection(
        palace=PalaceRef(id=folder, local_path=folder), collection_name=DRAWERS, create=True)
    put(c, range(0, 30), "first")
    if backend == "milvus":
        c._client.flush(c._remote_collection)
    put(c, [5, 6, 30], "second")
    c.delete(ids=["drawer_1"])


for name in ["chroma", "sqlite_exact", "milvus"]:
    palace = f"{work}/{name}/palace"
    os.makedirs(palace, exist_ok=True)
    if name == "chroma":
        chroma(palace)
        files(palace)
    else:
        through_mempalace(palace, name)
    with tarfile.open(f"{sys.argv[1]}/{name}.tar.gz", "w:gz") as tar:
        keep = lambda t: None if t.name.endswith(("LOCK", ".idx", ".prev", ".lock")) else t
        tar.add(f"{work}/{name}", arcname=name, filter=keep)
