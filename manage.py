"""Administrator accounts.

Run:  .venv\\Scripts\\python manage.py set-admin NAME

Adds the administrator NAME, or changes the password if NAME already exists.
"""

import argparse
import getpass

from server import localdb
from server.auth import MIN_PASSWORD, hash_password
from server.store import Store


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["set-admin"])
    ap.add_argument("name")
    args = ap.parse_args()
    password = getpass.getpass("New password (nothing shows while you type): ")
    if len(password) < MIN_PASSWORD:
        raise SystemExit(f"Use at least {MIN_PASSWORD} characters.")
    if getpass.getpass("Type it again: ") != password:
        raise SystemExit("The passwords do not match.")
    started = localdb.start()
    try:
        store = Store(localdb.url(), reset_runs=False)
        store.set_user(args.name, hash_password(password))
        store.close()
    finally:
        if started:
            localdb.stop()
    print(f"Administrator {args.name!r} is ready. Log in with the Admin button.")


if __name__ == "__main__":
    main()
