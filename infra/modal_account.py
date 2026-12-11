"""Launch verified second-account Modal children; never use the default account."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xcortex.cloud.account import (
    child_environment, require_account_environment, verified_modal_command, verify_workspace,
)

QWEN_PYTHON = Path(r"D:\software\cond\envs\qwen\python.exe")


def child(mode: str, arguments: list[str]) -> int:
    try:
        require_account_environment()
        if mode == "_verify":
            print(json.dumps({**verify_workspace(), "compute_allocated": False}))
        else:
            verified_modal_command(arguments)
    except Exception as exc:
        # SDK exceptions may contain request details; do not expose raw output.
        print(f"Research Modal command stopped ({type(exc).__name__}); no credential details printed.", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "modal", "_verify", "_modal"])
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    if args.action.startswith("_"):
        return child(args.action, arguments)
    if not QWEN_PYTHON.is_file():
        parser.error("The configured Qwen Python is unavailable")
    env = child_environment(root=ROOT, research_environment=args.action == "modal")
    command = [str(QWEN_PYTHON), str(Path(__file__).resolve()), "_verify" if args.action == "verify" else "_modal", *arguments]
    if args.action == "verify":
        result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=90)
        if result.returncode:
            print("Modal account verification failed; raw SDK output withheld.", file=sys.stderr)
            return result.returncode
        identity = json.loads(result.stdout.strip())
        report = ROOT / "temp" / "modal-auth" / "verification.json"
        report.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(identity))
        return 0
    # Finite client lifetime; research functions retain their own server timeouts.
    try:
        return subprocess.run(command, cwd=ROOT, env=env, timeout=7200).returncode
    except subprocess.TimeoutExpired:
        print("Modal client time limit reached; inspect the bounded remote job before resuming.", file=sys.stderr)
        return 124


if __name__ == "__main__":
    raise SystemExit(main())
