#!/usr/bin/env python3
"""
trackio.py — shared IO helpers for the tracking pipeline.

Two problems every stage of the pipeline hits:

  1. **Output format.** JSONL is fine for interactive debugging of a single
     clip but is 3–5× larger on disk than Parquet and ~10× slower to filter /
     join downstream. Every stage from Phase 1 onward operates on tens of
     minutes to 93 min of per-sampled-frame records — Parquet is the right
     choice there. We keep JSONL readable as a fallback, and auto-detect by
     extension.

  2. **Resumability.** A per-frame detection job over the 93-min match at
     fps_sample=5 processes ~33 k samples. Anything that crashes at minute
     60 and has to start over wastes an hour of compute. We use a
     lightweight "append to a running Parquet file in row-group batches,
     record last-completed frame to a .progress sidecar" pattern.

Design:
  * `append_rows(path, rows, batch_size=...)` — streams rows into a Parquet
    file, writing one row group per `batch_size`. Works for JSONL too.
  * `load_progress(path)` / `save_progress(path, frame_idx)` — per-stage
    tiny JSON sidecar of the last completed source-video frame index. The
    caller reads this at startup to skip frames already processed.
  * `read_rows(path)` — stream rows back as dicts (handles both .parquet and
    .jsonl by extension).

All batched writers are "opened once, kept open for the lifetime of the
stage" so we don't pay the Parquet header cost per batch.

No heavy optional dependencies at import time; pyarrow is imported lazily.
If pyarrow isn't available, Parquet writes fall back to JSONL with a warning.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterator

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _HAVE_PARQUET = True
except ImportError:
    _HAVE_PARQUET = False


# ---------------------------------------------------------------------------
# Format selection
# ---------------------------------------------------------------------------

def _is_parquet(path: Path) -> bool:
    return path.suffix.lower() in {".parquet", ".pq"}


def ensure_parquet_or_fallback(path: Path) -> Path:
    """If caller requested .parquet but pyarrow is unavailable, rewrite the
    path to .jsonl and emit a one-time warning. Keeps pipelines running on
    a minimal env without silently dropping data."""
    if _is_parquet(path) and not _HAVE_PARQUET:
        warnings.warn(
            f"pyarrow not available — falling back from {path.name} to JSONL. "
            f"`pip install pyarrow` for ~3× smaller + faster outputs.",
            stacklevel=2,
        )
        return path.with_suffix(".jsonl")
    return path


def resolve_existing(path: str | Path) -> Path:
    """Return the path we should actually read from.

    If the caller names a .parquet file but only the .jsonl sibling exists
    (e.g. the producer ran without pyarrow and fell back), return the .jsonl
    path. Inverse is also covered. This lets the pipeline keep working even
    when some stages used Parquet and others fell back to JSONL — no manual
    `--ball data/detections/ball_pitch.jsonl` flag juggling.
    """
    p = Path(path)
    if p.exists():
        return p
    # Try the sibling format
    if p.suffix.lower() in {".parquet", ".pq"}:
        alt = p.with_suffix(".jsonl")
        if alt.exists():
            return alt
    elif p.suffix.lower() == ".jsonl":
        alt = p.with_suffix(".parquet")
        if alt.exists():
            return alt
    return p  # caller will see "does not exist" and handle it


# ---------------------------------------------------------------------------
# Streaming writer — batched Parquet / JSONL
# ---------------------------------------------------------------------------

class StreamingRowWriter:
    """Append-only row writer. Usage:

        w = StreamingRowWriter("out.parquet", batch_size=4096)
        for row in ...:
            w.write(row)
        w.close()

    or:

        with StreamingRowWriter("out.parquet") as w:
            for row in ...:
                w.write(row)

    Batching: rows are buffered until `batch_size` is reached, then flushed
    as one Parquet row group (or as N lines for JSONL — in which case there's
    no buffering benefit, we flush immediately).

    Schema: inferred from the first batch. Subsequent batches must be
    schema-compatible; pyarrow will raise if a new batch has a different
    schema. For our domain (per-stage output schemas are fixed), that's fine.
    """

    def __init__(self, path: str | Path, batch_size: int = 4096,
                 resume: bool = False) -> None:
        self.path = Path(path)
        self.path = ensure_parquet_or_fallback(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self._buffer: list[dict[str, Any]] = []
        self._pq_writer: Any = None
        self._schema: Any = None
        self._parquet = _is_parquet(self.path)
        if self._parquet:
            # For now: always overwrite. Parquet append-mode requires reading
            # the file first; simpler to just let stages redo their whole run
            # if they restart. The .progress sidecar is the resumability
            # mechanism, not the file itself.
            if not resume and self.path.exists():
                self.path.unlink()
            self._out = None
        else:
            # JSONL: open in append if resume, else overwrite.
            self._out = open(self.path, "a" if resume else "w")
        self._n_written = 0

    # --- context manager plumbing ---
    def __enter__(self) -> "StreamingRowWriter":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # --- public write ---
    def write(self, row: dict[str, Any]) -> None:
        if self._parquet:
            self._buffer.append(row)
            if len(self._buffer) >= self.batch_size:
                self._flush_buffer()
        else:
            self._out.write(json.dumps(row) + "\n")
        self._n_written += 1

    def write_many(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        if self._parquet:
            self._buffer.extend(rows)
            if len(self._buffer) >= self.batch_size:
                self._flush_buffer()
        else:
            for r in rows:
                self._out.write(json.dumps(r) + "\n")
        self._n_written += len(rows)

    # --- public close / flush ---
    def flush(self) -> None:
        if self._parquet:
            if self._buffer:
                self._flush_buffer()
        else:
            self._out.flush()

    def close(self) -> None:
        self.flush()
        if self._parquet and self._pq_writer is not None:
            self._pq_writer.close()
            self._pq_writer = None
        if self._out is not None:
            self._out.close()
            self._out = None

    # --- internals ---
    def _flush_buffer(self) -> None:
        if not self._buffer:
            return
        table = pa.Table.from_pylist(self._buffer)
        if self._pq_writer is None:
            self._schema = table.schema
            self._pq_writer = pq.ParquetWriter(
                str(self.path), self._schema, compression="zstd",
            )
        else:
            # Cast incoming batch to the established schema. Missing columns
            # become nulls; unexpected ones raise. Defensive — in practice
            # the caller keeps a fixed schema per stage.
            try:
                table = table.cast(self._schema, safe=False)
            except pa.ArrowInvalid as e:
                # Surface a clearer error than pyarrow's default.
                raise ValueError(
                    f"trackio: batch schema doesn't match established schema "
                    f"for {self.path.name}: {e}"
                )
        self._pq_writer.write_table(table)
        self._buffer.clear()

    @property
    def n_written(self) -> int:
        return self._n_written


# ---------------------------------------------------------------------------
# Reader — format-agnostic row iterator
# ---------------------------------------------------------------------------

def read_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one dict per row, regardless of Parquet vs JSONL.

    For Parquet we stream row groups so memory stays O(row_group_size).
    For very large outputs (93-min match at fps_sample=5 = ~33k rows),
    row-group streaming is almost mandatory — the whole thing can fit in
    RAM but loading it as a single pandas DataFrame costs more than you'd
    expect on first access.

    Auto-fallback: if the requested .parquet doesn't exist but the .jsonl
    sibling does, read that instead (and vice-versa). This keeps pipelines
    running when some stages produce Parquet and others fall back to JSONL
    because pyarrow wasn't installed on the machine where they ran.
    """
    path = resolve_existing(path)
    if _is_parquet(path):
        if not _HAVE_PARQUET:
            raise RuntimeError(
                f"Cannot read {path}: pyarrow not installed. "
                f"`pip install pyarrow`."
            )
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches():
            for row in batch.to_pylist():
                yield row
    else:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


def read_all(path: str | Path) -> list[dict[str, Any]]:
    """Load everything into memory. Convenient for small outputs."""
    return list(read_rows(path))


# ---------------------------------------------------------------------------
# Progress sidecar — resumable checkpoints
# ---------------------------------------------------------------------------
#
# Pattern: each stage writes `{path}.progress` next to its output every N frames.
# On restart the stage reads .progress and skips source-video frames up to the
# recorded last_completed_frame. The output file itself does NOT need to be
# resumed in the strict sense — a half-written Parquet row group gets discarded
# when we reopen, and we accept the cost of redoing that batch. This keeps the
# "resume logic" to a few lines without requiring cursor-style writers.

def progress_path(output_path: str | Path) -> Path:
    """Convention: <output>.progress — lives next to the output file."""
    return Path(str(output_path) + ".progress")


def load_progress(output_path: str | Path) -> dict[str, Any]:
    """Return {} if no prior run, else the progress dict.

    Canonical fields written by callers:
      { "last_completed_frame": int, "last_completed_time_s": float,
        "n_rows_written": int, "updated_at": iso8601 }
    """
    pp = progress_path(output_path)
    if not pp.exists():
        return {}
    try:
        with open(pp) as f:
            return json.load(f)
    except Exception:
        return {}


def save_progress(output_path: str | Path, **fields: Any) -> None:
    """Atomically write the progress sidecar. Atomicity matters because a
    crash mid-write would leave a corrupt JSON that future runs can't read.
    tmpfile + rename is the standard Unix-safe pattern."""
    pp = progress_path(output_path)
    pp.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(fields)
    payload.setdefault("updated_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
    tmp = pp.with_suffix(pp.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(pp)


def clear_progress(output_path: str | Path) -> None:
    """Remove the progress sidecar. Call at end-of-stage when the run is
    complete, so the next run doesn't think it's a partial restart."""
    pp = progress_path(output_path)
    if pp.exists():
        pp.unlink()


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test() -> None:
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    rows = [
        {"frame": i, "time_s": i/30.0, "x": 1.0 + i, "y": 2.0 - i,
         "observed": bool(i % 2)}
        for i in range(100)
    ]
    for fmt in (".parquet", ".jsonl"):
        path = tmp / f"test{fmt}"
        with StreamingRowWriter(path, batch_size=25) as w:
            w.write_many(rows)
        got = read_all(path)
        assert len(got) == 100, f"{fmt}: got {len(got)}"
        assert got[0]["frame"] == 0 and got[-1]["frame"] == 99
    # Progress sidecar
    out = tmp / "out.parquet"
    save_progress(out, last_completed_frame=5000)
    assert load_progress(out)["last_completed_frame"] == 5000
    clear_progress(out)
    assert load_progress(out) == {}
    print("trackio: self-test passed")


if __name__ == "__main__":
    _self_test()
