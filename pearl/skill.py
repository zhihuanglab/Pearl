"""PearlSkillMemory: what Pearl learns across hypotheses, stored under a skill key.

A skill memory holds, per data shape (task | resolution | node), each test's track record (times run, times skipped, mean
-log10 p) and up to three short lessons written after every hypothesis. Lessons never name the gene and never say whether the
hypothesis held. The last 8 lessons and the track record are shown to the planner on later hypotheses.

Skill memories are files <workspace>/skills/<key>.json (+ <key>.history.jsonl). Use one key per study or benchmark run; a
benchmark should start from a fresh key so that nothing carries over between runs.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

try:
    import fcntl
except ImportError:          # Windows: in-process lock only
    fcntl = None

_KEY = re.compile(r"^[A-Za-z0-9_.\-]{1,80}$")
_LOCKS = {}


def _check_key(key):
    if not _KEY.match(key or ""): raise ValueError("skill key must be 1-80 characters of letters, digits, '.', '_' or '-'")
    return key


class PearlSkillMemory:
    def __init__(self, key="default", workspace=None, meta=None):
        self.key = _check_key(key)
        self.dir = Path(workspace or default_workspace()) / "skills"; self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{self.key}.json"; self.hist = self.dir / f"{self.key}.history.jsonl"
        self._lock = _LOCKS.setdefault(str(self.path), threading.Lock())
        if not self.path.exists():
            self.path.write_text(json.dumps({"meta": dict(key=self.key, created=time.strftime("%Y-%m-%dT%H:%M:%S"), **(meta or {})), "stats": {}, "lessons": {}}, indent=1))
            self._log({"event": "created", "key": self.key})

    # -- storage --------------------------------------------------------------------------------------
    def _log(self, rec):
        with open(self.hist, "a") as h: h.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}) + "\n")

    def _rw(self, fn):
        with self._lock, open(self.path, "r+") as f:
            if fcntl: fcntl.flock(f, fcntl.LOCK_EX)
            try: data = json.load(f)
            except Exception: data = {"meta": {}, "stats": {}, "lessons": {}}
            out = fn(data)
            f.seek(0); f.truncate(); json.dump(data, f, indent=1); f.flush()
            if fcntl: fcntl.flock(f, fcntl.LOCK_UN)
        return out

    def load(self):
        return json.loads(self.path.read_text())

    # -- planner view ---------------------------------------------------------------------------------
    def text(self, task, res, node):
        key = f"{task}|{res}|{node}"
        def fn(data):
            st = {k: v for k, v in data["stats"].items() if k.startswith(key + "|")}
            rows = [f"  {k.split('|')[-1]}: run {v['n_run']}x, skipped {v['n_skip']}x, mean -log10 p {v['sum_neglogp'] / max(1, v['n_run']):.2f}"
                    for k, v in sorted(st.items(), key=lambda kv: -kv[1]["n_run"])]
            les = data["lessons"].get(key, [])[-8:]
            return ("Tool track record for this data shape (earlier hypotheses):\n" + ("\n".join(rows) or "  (none yet)")
                    + "\nLessons so far:\n" + ("\n".join("  - " + l for l in les) or "  (none yet)"))
        return self._rw(fn)

    def update(self, task, res, node, results, lessons=None, case=None):
        import numpy as np
        key = f"{task}|{res}|{node}"
        self._log({"case": case, "key": key, "tests": [(r["tool"], None if r.get("skipped") else round(float(-np.log10(max(r["p"], 1e-10))), 3)) for r in results],
                   "lessons": lessons or []})
        def fn(data):
            for r in results:
                k = f"{key}|{r['tool']}"; v = data["stats"].setdefault(k, {"n_run": 0, "n_skip": 0, "sum_neglogp": 0.0})
                if r.get("skipped"): v["n_skip"] += 1
                else: v["n_run"] += 1; v["sum_neglogp"] += float(-np.log10(max(r["p"], 1e-10)))
            if lessons: data["lessons"].setdefault(key, []).extend(lessons)
        self._rw(fn)

    # -- investigator lessons (how to read Pearl's evidence on a dataset) -------------------------------
    def investigator_text(self, dataset):
        les = self.load().get("investigator", {}).get(dataset, [])[-12:]
        return ("\nWHAT YOU HAVE LEARNT READING THIS DATASET'S PEARL EVIDENCE BEFORE:\n" + "\n".join("  - " + l for l in les) + "\n") if les else ""

    def investigator_add(self, dataset, lessons):
        les = [l for l in (lessons or []) if isinstance(l, str) and 10 < len(l) < 400]
        if not les: return
        def fn(data):
            cur = data.setdefault("investigator", {}).setdefault(dataset, [])
            cur.extend(l for l in les if l not in cur)
        self._rw(fn); self._log({"event": "investigator_lessons", "dataset": dataset, "lessons": les})

    # -- management -----------------------------------------------------------------------------------
    def summary(self):
        d = self.load()
        return dict(key=self.key, path=str(self.path), created=d.get("meta", {}).get("created"),
                    n_lessons=sum(len(v) for v in d["lessons"].values()), n_tools=len(d["stats"]),
                    n_runs=sum(v["n_run"] for v in d["stats"].values()), shapes=sorted(d["lessons"]))

    def lessons(self):
        return self.load()["lessons"]

    def reset(self):
        """Clear the memory (stats, lessons, investigator lessons). The history log is kept."""
        self._rw(lambda data: (data.__setitem__("stats", {}), data.__setitem__("lessons", {}), data.__setitem__("investigator", {})))
        self._log({"event": "reset"})


def default_workspace():
    return os.environ.get("PEARL_HOME") or str(Path.home() / ".pearl")


def list_skills(workspace=None):
    d = Path(workspace or default_workspace()) / "skills"
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


def delete_skill(key, workspace=None):
    """Delete a skill memory and its history (explicit user action only)."""
    d = Path(workspace or default_workspace()) / "skills"; _check_key(key)
    for p in (d / f"{key}.json", d / f"{key}.history.jsonl"):
        if p.exists(): p.unlink()
