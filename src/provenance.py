"""Which code produced a run: git commit, uncommitted-change flag and a hash of src/.

Every trainer records ``code_provenance()`` in its history config (training/utils.py
run_config_record), so a result can always be traced to the code that made it.

Where the commit comes from:
  * a git checkout (laptop, Colab clone): ``git rev-parse HEAD`` and ``git status`` on src/;
  * code shipped without .git (``scripts/ship_src.sh`` -> ``git archive``): src/BUILD_INFO.json,
    written at ship time with the commit and the tree hash. If the files on the machine no longer
    hash to what was shipped, the run is marked dirty.

The tree hash covers every .py file under src/ with CRLF folded to LF, so a Windows checkout and
the LF archive on a Linux machine hash the same.

    python src/provenance.py show          # provenance of this checkout / machine
    python src/provenance.py hash          # tree hash only
    python src/provenance.py build-info    # BUILD_INFO.json for the current commit (used by ship_src.sh)

Standard library only, so the ship script can run it without torch.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, Optional

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_INFO = "BUILD_INFO.json"


def code_tree_hash(src_dir: str = SRC_DIR) -> str:
    """First 12 hex of sha256 over (relative path, content) of every .py under src/, CRLF -> LF."""
    files = []
    for root, dirs, names in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__" and not d.startswith(".")]
        for name in names:
            if name.endswith(".py"):
                path = os.path.join(root, name)
                files.append((os.path.relpath(path, src_dir).replace(os.sep, "/"), path))
    h = hashlib.sha256()
    for rel, path in sorted(files):
        with open(path, "rb") as f:
            data = f.read().replace(b"\r\n", b"\n")
        h.update(rel.encode("utf-8") + b"\0" + data + b"\0")
    return h.hexdigest()[:12]


def _git(*args: str, cwd: str = SRC_DIR) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _read_build_info(src_dir: str = SRC_DIR) -> Optional[Dict[str, Any]]:
    try:
        with open(os.path.join(src_dir, BUILD_INFO), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def code_provenance(src_dir: str = SRC_DIR, warn: bool = True) -> Dict[str, Any]:
    """{code_commit, code_dirty, code_hash, code_source, code_on_remote}, for a run's config.

    code_dirty: True when src/ differs from code_commit (uncommitted edits, or files changed after
    shipping); None when it cannot be told. code_on_remote: the commit is on a remote branch.
    """
    tree = code_tree_hash(src_dir)
    info: Dict[str, Any] = {"code_hash": tree}
    shipped = _read_build_info(src_dir)
    if shipped is not None and shipped.get("code_hash") == tree:
        info.update(code_commit=shipped.get("commit"), code_dirty=False, code_source="build_info",
                    code_on_remote=shipped.get("pushed"))
    else:
        commit = _git("rev-parse", "HEAD", cwd=src_dir)
        if commit:
            status = _git("status", "--porcelain", "--", ".", cwd=src_dir)
            remote = _git("branch", "-r", "--contains", commit, cwd=src_dir)
            info.update(code_commit=commit, code_dirty=bool(status) if status is not None else None,
                        code_source="git", code_on_remote=bool(remote) if remote is not None else None)
        elif shipped is not None:
            info.update(code_commit=shipped.get("commit"), code_dirty=True, code_source="build_info",
                        code_on_remote=shipped.get("pushed"))
        else:
            info.update(code_commit=None, code_dirty=None, code_source="unknown", code_on_remote=None)
    if warn and (info["code_dirty"] or not info["code_commit"] or info["code_on_remote"] is False):
        print(f"WARNING code provenance: commit={info['code_commit']} dirty={info['code_dirty']} "
              f"on_remote={info['code_on_remote']} -- commit and push src/ before a run so its results "
              "can be traced (RESEARCH_NOTES section 6, bookkeeping)", file=sys.stderr, flush=True)
    return info


def build_info(src_dir: str = SRC_DIR) -> Dict[str, Any]:
    """BUILD_INFO.json contents for the committed tree (ship_src.sh checks src/ is clean first)."""
    commit = _git("rev-parse", "HEAD", cwd=src_dir)
    remote = _git("branch", "-r", "--contains", commit, cwd=src_dir) if commit else None
    return {
        "commit": commit,
        "subject": _git("log", "-1", "--format=%s", cwd=src_dir),
        "commit_date": _git("log", "-1", "--format=%cI", cwd=src_dir),
        "pushed": bool(remote),
        "code_hash": code_tree_hash(src_dir),
        "shipped_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    if cmd == "hash":
        print(code_tree_hash())
    elif cmd == "build-info":
        print(json.dumps(build_info(), indent=1))
    elif cmd == "show":
        print(json.dumps(code_provenance(warn=False), indent=1))
    else:
        sys.exit(f"unknown command {cmd!r}: use show, hash or build-info")
