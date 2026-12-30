"""Runs a private PostgreSQL server from the project folder.

It listens on this computer only. To use another PostgreSQL server (with the
PostGIS extension available), set the DATABASE_URL environment variable.
"""

import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / ".postgres/bin"
DATA = ROOT / "data/pgdata"
LOG = ROOT / "data/postgres.log"
SECRETS = ROOT / "data/secrets.json"
PORT = 5433  # not the usual 5432, so it cannot clash with another PostgreSQL
USER = "masaa"


def _password() -> str:
    if not SECRETS.exists():
        if DATA.exists():
            raise SystemExit(f"{SECRETS} is missing, so the database cannot be opened.")
        SECRETS.write_text(json.dumps({"db_password": secrets.token_urlsafe(24)}))
    return json.loads(SECRETS.read_text())["db_password"]


def _run(program, *args, check=True):
    # Output goes to a file: a pipe would stay open as long as the database runs.
    # A separate hidden console keeps Ctrl+C from reaching the database directly.
    with tempfile.TemporaryFile() as out:
        done = subprocess.run(
            [str(BIN / program), *map(str, args)], stdout=out,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if check and done.returncode:
            out.seek(0)
            raise SystemExit(f"{program} failed: {out.read().decode(errors='replace')}"
                             f"\nSee {LOG}")
    return done.returncode


def start() -> bool:
    """Start the database if needed. True if this call started it."""
    if os.environ.get("DATABASE_URL"):
        return False
    if not (BIN / "pg_ctl.exe").exists() and not (BIN / "pg_ctl").exists():
        raise SystemExit("PostgreSQL is not in .postgres. See README.md, Database.")
    password = _password()
    if not DATA.exists():
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "pw"
            file.write_text(password)
            _run("initdb", "-D", DATA, "-U", USER, "--pwfile", file, "-A",
                 "scram-sha-256", "-E", "UTF8", "--locale=C")
        with open(DATA / "postgresql.conf", "a") as conf:
            conf.write(f"\nlisten_addresses = '127.0.0.1'\nport = {PORT}\n")
    if _run("pg_ctl", "status", "-D", DATA, check=False) == 0:
        return False
    _run("pg_ctl", "start", "-w", "-D", DATA, "-l", LOG)
    return True


def stop():
    _run("pg_ctl", "stop", "-m", "fast", "-w", "-D", DATA, check=False)


def url(database="masaa") -> str:
    """Connection details for the app's database, creating it if needed."""
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    server = {"host": "127.0.0.1", "port": PORT, "user": USER,
              "password": _password()}
    with psycopg.connect(make_conninfo(**server, dbname="postgres"),
                         autocommit=True) as db:
        if not db.execute("SELECT 1 FROM pg_database WHERE datname=%s",
                          (database,)).fetchone():
            db.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
    return make_conninfo(**server, dbname=database)
