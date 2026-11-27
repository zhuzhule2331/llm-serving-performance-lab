
import os

if os.getenv("E5L_ENFORCE") == "1":

    import hashlib
    import importlib
    import sys

    from pathlib import Path

    try:

        expected = Path(
            os.environ["E5L_PLUGIN_FILE"]
        ).resolve()

        root = expected.parents[1]

        assert root == Path(
            __file__
        ).resolve().parent

        assert os.environ[
            "E5L_EXPECTED_VARIANT"
        ] == "DYNAMIC"

        sys.path[:] = [
            entry for entry in sys.path
            if entry != str(root)
        ]

        sys.path.insert(
            0, str(root)
        )

        module = importlib.import_module(
            "mlp_w8_pilot"
        )

        actual = Path(
            module.__file__
        ).resolve()

        assert actual == expected

        sha = hashlib.sha256(
            actual.read_bytes()
        ).hexdigest()

        assert sha == os.environ[
            "E5L_EXPECTED_SHA256"
        ]

        print(
            f"[E5L-QUIET-BOOT] "
            f"VERSION=DYNAMIC "
            f"PID={os.getpid()} "
            f"PATH={actual} "
            f"SHA256={sha}",
            flush=True,
        )

    except BaseException as exc:

        print(
            f"[E5L-QUIET-BOOT-FAIL] {exc!r}",
            file=sys.stderr,
            flush=True,
        )

        os._exit(78)

