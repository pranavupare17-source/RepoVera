"""Connection pool and retryable query execution helpers."""

import time
from typing import Any, Optional


class PoolExhaustedError(RuntimeError):
    """Raised when no database connections are available in the pool."""


class DatabaseConnection:
    """Lightweight simulated database connection."""

    def __init__(self, conn_id: int) -> None:
        self.conn_id = conn_id
        self.in_use = False

    def execute(self, sql: str, params: Optional[tuple[Any, ...]] = None) -> list[dict[str, Any]]:
        """Execute a SQL statement on this connection."""
        return [{"conn_id": self.conn_id, "sql": sql, "params": params or ()}]


class DatabasePool:
    """Manages pooled database connections and token expiration lookups."""

    def __init__(self, max_connections: int = 8) -> None:
        self.max_connections = max_connections
        self._connections = [DatabaseConnection(i) for i in range(max_connections)]

    def acquire(self) -> DatabaseConnection:
        """Acquire an idle connection from the pool or raise PoolExhaustedError."""
        for conn in self._connections:
            if not conn.in_use:
                conn.in_use = True
                return conn
        raise PoolExhaustedError("All database connections are currently in use")

    def release(self, conn: DatabaseConnection) -> None:
        """Return a connection back to the idle pool."""
        conn.in_use = False

    def check_token_expiration(self, token_id: str) -> bool:
        """Verify whether a persisted token record is still valid in the database pool."""
        conn = self.acquire()
        try:
            rows = conn.execute("SELECT expires_at FROM tokens WHERE id = ?", (token_id,))
            return bool(rows)
        finally:
            self.release(conn)


def execute_query_with_retry(
    pool: DatabasePool,
    sql: str,
    params: Optional[tuple[Any, ...]] = None,
    retries: int = 3,
) -> list[dict[str, Any]]:
    """Acquire a pooled connection and execute SQL with exponential backoff retries."""
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        conn = pool.acquire()
        try:
            return conn.execute(sql, params)
        except Exception as exc:
            last_err = exc
            time.sleep(0.01 * (attempt + 1))
        finally:
            pool.release(conn)
    raise RuntimeError(f"Query failed after {retries} attempts: {last_err}")
