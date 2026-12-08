import json, os
import sqlite3
from io import BytesIO
from pathlib import Path
from typing import Iterator

import numpy as np


class FileStore:
    """Read-only interface to a SQLite BLOB store produced by dir_to_sqlite.py."""

    def __init__(self, db_path: str | Path):
        self._db_path = str(db_path)
        # Connection is opened lazily so that forked DataLoader workers each
        # create their own independent connection after the fork.
        self._conn_cache: sqlite3.Connection | None = None

    @property
    def _conn(self) -> sqlite3.Connection:
        if self._conn_cache is None:
            # check_same_thread=False lets the connection be used across threads;
            # safe here because we never write.
            self._conn_cache = sqlite3.connect(
                f"file:{self._db_path}?mode=ro", uri=True, check_same_thread=False
            )
            
        return self._conn_cache

    # ── context manager ───────────────────────────────────────────────────────

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._conn_cache is not None:
            self._conn_cache.close()
            self._conn_cache = None

    def __getstate__(self):
        # Drop the live connection before pickling so that DataLoader workers
        # using spawn/forkserver each re-open their own connection lazily.
        state = self.__dict__.copy()
        state['_conn_cache'] = None
        return state

    # ── core read ─────────────────────────────────────────────────────────────

    def read(self, filename: str) -> bytes:
        """Return raw bytes for *filename*, or raise KeyError if not found."""
        row = self._conn.execute(
            "SELECT data FROM files WHERE filename = ?", (filename,)
        ).fetchone()
        if row is None:
            raise KeyError(filename)
        return bytes(row[0])

    # ── typed helpers ─────────────────────────────────────────────────────────

    def read_numpy(self, filename: str) -> np.ndarray:
        """Load a .npy file stored as a BLOB and return a numpy array."""
        return np.load(BytesIO(self.read(filename)))

    def read_json(self, filename: str) -> object:
        """Load a JSON file stored as a BLOB and return the parsed object."""
        return json.loads(self.read(filename))

    # ── enumeration ───────────────────────────────────────────────────────────

    def filenames(self) -> Iterator[str]:
        """Yield every filename in the store, lazily."""
        cur = self._conn.execute("SELECT filename FROM files ORDER BY filename")
        while True:
            rows = cur.fetchmany(10_000)
            if not rows:
                break
            for (name,) in rows:
                yield name

    # ── convenience ───────────────────────────────────────────────────────────

    def __len__(self) -> int:
        (n,) = self._conn.execute("SELECT COUNT(*) FROM files").fetchone()
        return n

    def __contains__(self, filename: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM files WHERE filename = ?", (filename,)
        ).fetchone()
        return row is not None



def read(sql_conn: sqlite3.Connection, filename: str) -> bytes:
    """Return raw bytes for *filename*, or raise KeyError if not found."""
    row = sql_conn.execute(
        "SELECT data FROM files WHERE filename = ?", (filename,)
    ).fetchone()
    if row is None:
        raise KeyError(filename)
    return bytes(row[0])


def read_numpy(sql_conn: sqlite3.Connection, filename: str) -> np.ndarray:
    """Load a .npy file stored as a BLOB and return a numpy array."""
    return np.load(BytesIO(read(sql_conn, filename)))

def read_json(sql_conn: sqlite3.Connection, filename: str) -> dict[str, str]:
    """Load a JSON file stored as a BLOB and return the parsed object."""
    return json.loads(read(sql_conn, filename))
    

def read_from_db(db_path: str | Path, mode: str, filename: str = None) -> list[str]:
    if os.path.exists(db_path):
        try:
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
                if mode == 'list_filenames':
                    filenames = conn.execute("SELECT filename FROM files ORDER BY filename").fetchall()
                    return [name for (name,) in filenames]
                elif mode == 'read_numpy':
                    if filename is None:
                        raise ValueError("Filename must be provided for 'read_numpy' mode.")
                    return read_numpy(conn, filename)
                elif mode == 'read_json':
                    if filename is None:
                        raise ValueError("Filename must be provided for 'read_json' mode.")
                    return read_json(conn, filename)
                else:
                    raise ValueError(f"Unsupported mode: {mode}")
                

        except sqlite3.DatabaseError as e:
            print(f"CRITICAL ERROR: SQLite cannot read this file. Reason: {e}")
        except Exception as e:
            print(f"ANOTHER ERROR OCCURRED: {e}")
    
    else:
        raise FileNotFoundError(f"Database file not found at path: {db_path}")
    
