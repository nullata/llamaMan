# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The scripts llamaman runs inside Strata containers (#203).

They used to live as string variables in core/engines/strata.py and
core/strata_cleanup.py. As files they get linted and syntax-checked like the
rest of core/, and each can be run on its own (the test suite does exactly
that: `python -I -c "$(cat cleanup.py)"` with the request in its environment).

They are read once when llamaman starts and handed to the container the same
way as before - through environment variables and `sh -c` / `-c` - so nothing
about how they arrive changes. They stay standard-library only: they run on
the Strata image's own Python, not llamaman's venv. entry.sh is a shell
script, not part of this package's namespace, and never imported.
"""

import os

_DIR = os.path.dirname(__file__)


def script(name: str) -> str:
    """The contents of one script file, byte-for-byte what the string
    variables used to hold. The originals all began with a newline after the
    opening quote and that newline is not in the file, so it goes back
    here: what reaches the container is identical."""
    with open(os.path.join(_DIR, name), encoding="utf-8") as f:
        return "\n" + f.read()
