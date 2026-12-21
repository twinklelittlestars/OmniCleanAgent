"""Prepare fresh native author workers; never reuse their predictions."""
from pathlib import Path
from . import child_env
import os, json, shutil, subprocess
from contextlib import contextmanager
import tempfile, socket


@contextmanager
def postgres(env):
    # A new private, disposable cluster for each run. No system DB changes.
    pg = Path(
        subprocess.check_output(["pg_config", "--bindir"], text=True, env=env).strip()
    )
    prefix = ["runuser", "-u", "postgres", "--"] if os.geteuid() == 0 else []
    with tempfile.TemporaryDirectory(prefix="dq_pg_") as tmp:
        if prefix:
            shutil.chown(tmp, "postgres", "postgres")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        import secrets

        password = secrets.token_urlsafe(20)
        key = Path(tmp) / "pwd"
        key.write_text(password)
        if prefix:
            shutil.chown(key, "postgres", "postgres")
        env.update(
            PGPORT=port,
            PGHOST="127.0.0.1",
            PGDATABASE="postgres",
            PGUSER="postgres",
            PGPASSWORD=password,
        )

        def invoke(cmd, *opts):
            subprocess.run(
                [*prefix, pg / cmd, "-D", Path(tmp) / "db", *opts],
                cwd=tmp,
                check=True,
                env=env,
                stdout=subprocess.DEVNULL,
            )

        invoke(
            "initdb",
            "-U",
            "postgres",
            "-A",
            "scram-sha-256",
            "--pwfile",
            key,
            "--locale=C",
            "-E",
            "UTF8",
        )
        invoke(
            "pg_ctl",
            "-l",
            Path(tmp) / "db.log",
            "-o",
            f"-k {tmp} -h 127.0.0.1 -p {port}",
            "-w",
            "start",
        )
        try:
            yield
        finally:
            invoke("pg_ctl", "-m", "fast", "-w", "stop")


def java(d, repo):
    folder = d / "env/horizon"
    shutil.copytree(repo / "src", folder / "src")
    graph = folder / "src/Graph.java"
    lines = graph.read_text().splitlines()
    remove = [
        l
        for l in lines
        if l.strip().startswith(
            ("FileComparator fc2 =", "fc2.CompareAndGenerateCells();")
        )
    ]
    if len(remove) != 2:
        raise ValueError("Unexpected Horizon evaluation code")
    graph.write_text("\n".join(l for l in lines if l not in remove) + "\n")
    (folder / "evaluation_isolation.json").write_text(
        json.dumps(dict(reference_read=False, removed=remove))
    )
    classes = folder / "classes"
    classes.mkdir()
    subprocess.run(
        [
            "javac",
            "-encoding",
            "UTF-8",
            "-cp",
            repo / "commons-collections4-4.3.jar",
            "-d",
            classes,
            *sorted((folder / "src").glob("*.java")),
        ],
        check=True,
        env=child_env(),
    )
