"""Paths and immutable identities shared by SR-RULE-FEEDBACK stages."""

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("SRRF_RUN", ROOT / "run")).resolve()
OLD = Path(os.environ.get("SRRF_OLD", ROOT.parent / "sr_rule_mechanism_20261207/run")).resolve()
BUNDLE = Path(
    os.environ.get("SRRF_BUNDLE", OLD.parent / "SR_RULE_MECHANISM_CODEX_20261207")
).resolve()
PLAN = Path(os.environ.get("SRRF_PLAN", ROOT / "SR_RULE_Codex_20261215")).resolve()
CAMPAIGN = "SR-RULE-FEEDBACK-20261215"
SEED = 2026120711
TASKS = {"A": "A_TIES", "B": "B_VALUES"}


def records(table):
    with (PLAN / "config" / f"{table}.csv").open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    tmp = Path(stream.name)
    if immutable:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_text() != body:
                raise ValueError(f"Frozen file differs: {path}") from None
        finally:
            tmp.unlink()
    else:
        os.replace(tmp, path)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)
