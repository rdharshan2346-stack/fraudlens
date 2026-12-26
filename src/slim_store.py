"""A smaller account history store for the public demo.

    python -m src.slim_store      # data/account_history.db -> data/account_history_small.db

It drops two kinds of rows:
  * merchants paid only once (in `received`);
  * senders who sent only once (in `sent`). The model never splits on sender
    history, so these cannot change a score, only the history count shown.
An account seen once has no earlier activity at its own transaction, so features
for every row of the PaySim log are unchanged. Every person who was ever paid is
kept, so a *new* payment to a person is scored as with the full store.
`python -m src.compare_stores` measures what is left.
"""
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from src.account_features import DATA_DIR, STORE_PATH

SMALL_STORE_PATH = DATA_DIR / "account_history_small.db"


def slim(source=STORE_PATH, target=SMALL_STORE_PATH):
    """Returns {table: (rows kept, rows in the full store)}."""
    source, target = Path(source), Path(target)
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing: run python -m src.account_features first")
    temporary = target.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    counts = {}
    with closing(sqlite3.connect(temporary)) as db:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("ATTACH ? AS full", (str(source),))
        # which rows stay, besides those of accounts seen more than once
        also_keep = {"received": "OR account NOT LIKE 'M%'", "sent": ""}
        for table in ("received", "sent"):
            db.execute(
                f"CREATE TABLE {table} (account TEXT, step INTEGER, row INTEGER, other TEXT, cents INTEGER, "
                "PRIMARY KEY (account, step, row)) WITHOUT ROWID"
            )
            db.execute(
                f"INSERT INTO {table} SELECT * FROM full.{table} WHERE account IN "
                f"(SELECT account FROM full.{table} GROUP BY account HAVING COUNT(*) > 1) {also_keep[table]}"
            )
            kept = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            counts[table] = (kept, db.execute(f"SELECT COUNT(*) FROM full.{table}").fetchone()[0])
            db.commit()
    os.replace(temporary, target)
    return counts


def main():
    for table, (kept, total) in slim().items():
        print(f"{table}: {kept:,} of {total:,} rows kept")
    print(f"{SMALL_STORE_PATH.name}: {SMALL_STORE_PATH.stat().st_size / 1e6:.0f} MB "
          f"(full store {STORE_PATH.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
