"""Run the offline release checks from any working directory."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import unittest


TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-node", action="store_true", help="Fail if Node.js is missing")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    print("[Python] Offline regression checks", flush=True)
    suite = unittest.defaultTestLoader.discover(str(TESTS), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1, failfast=True).run(suite)
    if not result.wasSuccessful() or not result.testsRun:
        return 1

    node = shutil.which("node")
    if not node:
        level = "ERROR" if args.require_node else "WARNING"
        print(f"*** {level}: Node.js missing. Frontend checks SKIPPED. ***", file=sys.stderr)
        return int(args.require_node)
    print("[Node.js] Frontend invariants", flush=True)
    status = subprocess.run([node, str(TESTS / "test_frontend_invariants.mjs")], cwd=ROOT).returncode
    if status:
        return status
    print(f"PASS: {result.testsRun} Python tests ({len(result.skipped)} skipped) and frontend checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
