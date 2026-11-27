
import hashlib
import json
import multiprocessing as mp
import os
import sys

from pathlib import Path

import mlp_w8_pilot


ROOT = Path(os.environ["HYBRID_ROOT"]).resolve()

EXPECTED = (
    ROOT / "mlp_w8_pilot" / "__init__.py"
).resolve()

EXPECTED_HASH = os.environ[
    "HYBRID_PLUGIN_SHA256"
]


def inspect_identity():

    path = Path(
        mlp_w8_pilot.__file__
    ).resolve()

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert path == EXPECTED
    assert digest == EXPECTED_HASH

    return {
        "pid": os.getpid(),
        "path": str(path),
        "sha256": digest,
        "sys_path_head": sys.path[:5],
    }


def child(conn):

    try:

        record = inspect_identity()

        print(
            "SPAWN_CHILD_IDENTITY",
            json.dumps(record),
            flush=True,
        )

        conn.send(record)

    finally:

        conn.close()


if __name__ == "__main__":

    parent = inspect_identity()

    print(
        "PARENT_IDENTITY",
        json.dumps(parent),
        flush=True,
    )

    # Deliberately put the conflicting old module
    # directory first, simulating inherited path changes.

    sys.path.insert(
        0, os.environ["PERF_ROOT"]
    )

    print(
        "INJECTED_CONFLICT_PATH",
        sys.path[0],
        flush=True,
    )

    ctx = mp.get_context("spawn")

    recv, send = ctx.Pipe(duplex=False)

    proc = ctx.Process(
        target=child,
        args=(send,),
    )

    proc.start()

    send.close()

    try:

        assert recv.poll(30), (
            "Child identity probe timed out"
        )

        result = recv.recv()

        proc.join(15)

        assert proc.exitcode == 0

        assert result["pid"] != parent["pid"]

        assert result["path"] == parent["path"]

        assert (
            result["sha256"]
            == parent["sha256"]
        )

    finally:

        recv.close()

        if proc.is_alive():

            proc.terminate()
            proc.join()

    (ROOT / "spawn_identity.json").write_text(
        json.dumps({
            "parent": parent,
            "child": result,
        }, indent=2)
    )

    print("SPAWN_IDENTITY_PASS")

