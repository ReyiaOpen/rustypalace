# Speed, compared with Python MemPalace

As both programs come, RustyPalace mines about four times as fast as MemPalace with MiniLM, and about
three times as fast with EmbeddingGemma. Part of that is a setting: MemPalace uses half of the cores
unless told otherwise, and RustyPalace uses all of them. With all cores for both, RustyPalace is about
2.5 times as fast with MiniLM, and 1.8 times with EmbeddingGemma. Search over MCP answers two to five
times as fast.

"All cores" below is MemPalace with `MEMPALACE_EMBEDDING_THREADS=0`. The programs made the same number of
drawers from the same files.

## MiniLM

70 files, 1 MB of text, 1,715 drawers:

| | Mine everything | Mine again, nothing changed | One search over MCP | Most memory while mining | Memory of the MCP server |
| --- | --- | --- | --- | --- | --- |
| **RustyPalace** | 23 s | 0.04 s | 16 ms | 268 MB | 194 MB |
| MemPalace on PostgreSQL | 101 s | 0.9 s | 88 ms | 655 MB | 237 MB |
| MemPalace on Chroma | 107 s | 1.0 s | 73 ms | 717 MB | 272 MB |
| MemPalace on PostgreSQL, all cores | 55 s | 0.7 s | 60 ms | 644 MB | 238 MB |
| MemPalace on Chroma, all cores | 68 s | 1.1 s | 64 ms | 747 MB | 273 MB |

## EmbeddingGemma

17 files, 30 kB of text, 50 drawers:

| | Mine everything | Mine again, nothing changed | One search over MCP | Most memory while mining | Memory of the MCP server |
| --- | --- | --- | --- | --- | --- |
| **RustyPalace** | 14 s | 0.03 s | 77 ms | 1,195 MB | 659 MB |
| MemPalace on PostgreSQL | 38 s | 0.6 s | 193 ms | 658 MB | 569 MB |
| MemPalace on Chroma | 43 s | 0.9 s | 162 ms | 707 MB | 581 MB |
| MemPalace on PostgreSQL, all cores | 26 s | 0.4 s | 145 ms | 644 MB | 570 MB |
| MemPalace on Chroma, all cores | 25 s | 1.1 s | 161 ms | 695 MB | 582 MB |

RustyPalace needs more memory here. It turns the model's 8-bit weights into larger numbers when it
loads them, which makes it faster and gives the same vectors. Of the 14 seconds, about 2.5 go into loading
the model, so a larger folder gains a little more.

## Where the time goes

Nearly all of the time goes into the embedding model. Both programs ran the same model files in ONNX
Runtime 1.32.0. MemPalace's MiniLM pads every text to 256 tokens; RustyPalace computes only the tokens
a text has, and works on eight files at once. Without the model (`--embedder hash`, which finds shared
words only), mining 1,988 drawers took RustyPalace less than a second.

## How it was measured

On 29 December 2026, on a cloud machine with 4 cores of an Intel Xeon at 2.10 GHz and no GPU, with
nothing else running. PostgreSQL 16 with pgvector and no vector index ran on the same machine.

- RustyPalace had ONNX Runtime from `rustypalace engine install`. Its built-in engine needs about
  twice as long to mine. It cut source code as MemPalace does (`--plain-code`), so that the drawers
  are the same.
- MemPalace was the development version of 25 December 2026
  ([8815db8](https://github.com/MemPalace/mempalace/commit/8815db8)), on Python 3.13 with Chroma 1.5.9.
- The files were the README, changelog, roadmap, `docs`, `examples` and part of `website` of that same
  version. EmbeddingGemma got only `examples`.
- Every run started with a new palace, with the models already on disk. RustyPalace's figures are the
  mean of two runs, which were less than 10% apart in mining. MemPalace's are from one run each. The
  search time is the median of 30 searches after 10 to warm up.

The time depends on the machine and the files. A GPU would change it most, and has not been measured.

## Measure it yourself

`--dsn` names a PostgreSQL database you can throw away. `--python` is a Python that has MemPalace;
leave it out to time RustyPalace alone.

```sh
git clone https://github.com/MemPalace/mempalace && cd mempalace && git checkout 8815db8
mkdir /tmp/files && git archive HEAD README.md CHANGELOG.md ROADMAP.md docs examples \
  website/guide website/reference website/concepts | tar -x -C /tmp/files
python -m venv /tmp/py && /tmp/py/bin/pip install . psycopg[binary]

cd ../rustypalace && cargo install --path . && rustypalace engine install
python benchmarks/compare.py /tmp/files --python /tmp/py/bin/python \
  --dsn postgresql://palace:palace@localhost/speed
python benchmarks/compare.py /tmp/files/examples --model gemma --python /tmp/py/bin/python \
  --dsn postgresql://palace:palace@localhost/speed
```

`--runs 3` repeats each part and prints the medians. Put `MEMPALACE_EMBEDDING_THREADS=0` in front to give
MemPalace all cores.
