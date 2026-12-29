"""`python -m awbench` -- a way in that does not depend on the console shim.

A blocked or missing `awbench` script on PATH must not leave the tool
unreachable; this entry point exists before that outage, not after it.
"""

from awbench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
