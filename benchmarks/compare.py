#!/usr/bin/env python3
"""Times RustyPalace against Python MemPalace on the same folder. docs/speed.md says how to run it.

Each program gets its own new palace. Mining is timed from start to exit, with the model already on
disk. Search is timed over MCP on standard input and output, once the server is warm.
"""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
import uuid

QUESTIONS = [
    "how do tunnels link wings", "install on windows", "repair a damaged database",
    "switch the embedding model", "save when a session stops", "facts in the knowledge graph",
    "lock timeout", "how are results ranked", "diary entries", "share a palace between machines",
]


def run(command, env):
    """Seconds, peak megabytes and output of one command."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        _, status, usage = os.wait4(child.pid, 0)
        seconds = time.perf_counter() - start
        child.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0), err.seek(0)
        if child.returncode:
            raise SystemExit(f"{command} failed:\n{err.read().decode()[-2000:]}")
        return seconds, usage.ru_maxrss // 1024, out.read().decode()


def memory(pid):
    """Megabytes that a process and its children hold."""
    with open(f"/proc/{pid}/status") as f:
        own = next((int(l.split()[1]) for l in f if l.startswith("VmRSS")), 0) // 1024
    with open(f"/proc/{pid}/task/{pid}/children") as f:
        return own + sum(memory(child) for child in f.read().split())


def search(command, env):
    """Median milliseconds of a search over MCP, and the server's megabytes."""
    server = subprocess.Popen(command, env=env, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def send(message):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        server.stdin.flush()

    def ask(number, method, params):
        send({"id": number, "method": method, "params": params})
        while True:
            line = server.stdout.readline()
            if not line:
                raise SystemExit(f"{command} stopped")
            answer = json.loads(line)
            if answer.get("id") == number:
                assert "error" not in answer, answer
                return answer["result"]

    ask(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "benchmark", "version": "1"}})
    send({"method": "notifications/initialized"})
    times = []
    for i in range(4 * len(QUESTIONS)):
        # The number keeps answers from coming out of a cache.
        query = f"{QUESTIONS[i % len(QUESTIONS)]} {i}"
        start = time.perf_counter()
        found = ask(i + 2, "tools/call", {"name": "mempalace_search",
                                          "arguments": {"query": query, "limit": 5}})
        times.append((time.perf_counter() - start) * 1000)
        assert "drawer" in json.dumps(found), found
    held = memory(server.pid)
    server.kill()
    server.wait()
    return statistics.median(times[len(QUESTIONS):]), held


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", help="what to mine")
    p.add_argument("--dsn", required=True, help="a throwaway PostgreSQL database with pgvector")
    p.add_argument("--rustypalace", default="rustypalace")
    p.add_argument("--python", help="the Python that has mempalace; leave out to skip it")
    p.add_argument("--model", choices=["minilm", "gemma"], default="minilm")
    p.add_argument("--runs", type=int, default=1)
    a = p.parse_args()
    work = tempfile.mkdtemp(prefix="compare-")
    rust = [a.rustypalace, "--embedder", a.model]
    # Python is started by its modules, so that it works from a checkout too.
    cli = [a.python, "-c", "from mempalace.cli import main; main()"]
    mcp = [a.python, "-c", "import sys; sys.argv = ['mempalace-mcp']\n"
                           "from mempalace.mcp_server import main; main()"]
    programs = [("RustyPalace", rust, rust + ["mcp"], "pgvector", ["--plain-code"])]
    if a.python:
        programs += [("MemPalace, PostgreSQL", cli, mcp, "pgvector", []),
                     ("MemPalace, Chroma", cli, mcp, "chroma", [])]
    print(f"{'':22} {'mine':>8} {'memory':>8} {'again':>8} {'search':>8} {'server':>8}")
    for name, program, server, backend, extra in programs:
        rows = []
        for _ in range(a.runs):
            env = {**os.environ, "MEMPALACE_PGVECTOR_DSN": a.dsn, "MEMPALACE_BACKEND": backend,
                   "MEMPALACE_PALACE_PATH": f"{work}/{uuid.uuid4().hex}",
                   "MEMPALACE_EMBEDDING_MODEL": {"gemma": "embeddinggemma"}.get(a.model, a.model)}
            mine = program + ["mine", os.path.abspath(a.folder), "--wing", "speed", *extra]
            seconds, held, said = run(mine, env)
            again, _, _ = run(mine, env)
            rows.append((seconds, held, again, *search(server, env)))
        s, m, r, q, h = (statistics.median(column) for column in zip(*rows))
        print(f"{name:22} {s:6.1f} s {m:5.0f} MB {r:6.2f} s {q:5.0f} ms {h:5.0f} MB", flush=True)


if __name__ == "__main__":
    main()
