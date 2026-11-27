
"""
Experiment-local bootstrap.

No model initialization.
No CUDA initialization.
No plugin registration.

Only preload and verify the expected Python package.
"""

import os

if os.getenv("HYBRID_BOOT_REQUIRED") == "1":

    import hashlib
    import importlib
    import sys

    from pathlib import Path

    try:

        root = Path(
            os.environ["HYBRID_ROOT"]
        ).resolve()

        expected = (
            root / "mlp_w8_pilot" / "__init__.py"
        ).resolve()

        # Prioritize the experiment's overlay before
        # importing the package.

        sys.path[:] = [
            entry for entry in sys.path
            if entry != str(root)
        ]

        sys.path.insert(0, str(root))

        plugin = importlib.import_module(
            "mlp_w8_pilot"
        )

        actual = Path(
            plugin.__file__
        ).resolve()

        assert actual == expected, (
            actual, expected
        )

        digest = hashlib.sha256(
            actual.read_bytes()
        ).hexdigest()

        assert digest == os.environ[
            "HYBRID_PLUGIN_SHA256"
        ]

        print(
            f"[HYBRID-BOOT] "
            f"pid={os.getpid()} "
            f"sha256={digest} "
            f"path={actual}",
            flush=True,
        )

    except BaseException as exc:

        print(
            f"[HYBRID-BOOT-FAIL] "
            f"pid={os.getpid()} "
            f"error={exc!r}",
            file=sys.stderr,
            flush=True,
        )

        # Fail closed instead of silently importing
        # another version of the plugin.
        os._exit(78)

