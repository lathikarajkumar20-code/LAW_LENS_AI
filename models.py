"""
User storage, backed directly by sqlite3 from the standard library.
No ORM, since the schema is small enough that sqlite3 directly is
less dependency than the job requires.
"""

import hashlib
import os
import secrets
import sqlite3
import time

from werkzeug.security import generate_password_hash, check_password_hash

# How long a password-reset link stays valid after it's requested.
PASSWORD_RESET_TTL_SECONDS = 60 * 60  # 1 hour

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist yet, and migrate older
    databases that predate the `email` column. Safe to call every
    startup."""
    conn = get_connection()

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT
        )
        """
    )

    # Migration for databases created before `email` existed.
    existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
    if "email" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN email TEXT")

    # SQLite can't add a UNIQUE constraint via ALTER TABLE, so enforce
    # email uniqueness with a separate unique index instead. Accounts
    # created before this change have email = NULL, and SQLite treats
    # NULLs as distinct from each other in a unique index, so that's
    # fine -- they just can't use the reset-by-email flow until they
    # add an email address.
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email)")

    # One-time tokens for the real (unauthenticated) password-recovery
    # flow -- see PasswordResetToken below. Only the sha256 hash of
    # the token is stored, never the raw value (which only ever exists
    # in the emailed link and the requester's browser), so a database
    # leak alone can't be used to hijack an in-flight reset.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id),
            token_hash TEXT UNIQUE NOT NULL,
            created_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            used INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reset_tokens_user ON password_reset_tokens(user_id)"
    )

    # Light housekeeping: drop tokens that expired more than a day ago
    # so this table doesn't grow forever. Not security-critical
    # (expired tokens are already rejected on use), just tidiness.
    conn.execute(
        "DELETE FROM password_reset_tokens WHERE expires_at < ?",
        (int(time.time()) - 86400,),
    )

    conn.commit()
    conn.close()


class User:
    def __init__(self, id, username, password, email=None):
        self.id = id
        self.username = username
        self.password = password
        self.email = email

    @staticmethod
    def _from_row(row):
        if row is None:
            return None
        return User(row["id"], row["username"], row["password"], row["email"])

    @staticmethod
    def get_by_username(username):
        conn = get_connection()
        row = conn.execute(
            "SELECT id, username, password, email FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        conn.close()
        return User._from_row(row)

    @staticmethod
    def get_by_email(email):
        conn = get_connection()
        row = conn.execute(
            "SELECT id, username, password, email FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        conn.close()
        return User._from_row(row)

    @staticmethod
    def get_by_username_or_email(identifier):
        """
        Look a user up by whichever of username/email `identifier`
        looks like it might be -- used by the "forgot password" form,
        which deliberately accepts either so someone who's forgotten
        their username can still recover their account via email.
        """
        conn = get_connection()
        row = conn.execute(
            "SELECT id, username, password, email FROM users WHERE username = ? OR email = ?",
            (identifier, identifier.lower()),
        ).fetchone()
        conn.close()
        return User._from_row(row)

    @staticmethod
    def get_by_id(user_id):
        conn = get_connection()
        row = conn.execute(
            "SELECT id, username, password, email FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        conn.close()
        return User._from_row(row)

    @staticmethod
    def create(username, password, email):
        password_hash = generate_password_hash(password)

        conn = get_connection()
        conn.execute(
            "INSERT INTO users (username, password, email) VALUES (?, ?, ?)",
            (username, password_hash, email),
        )
        conn.commit()
        conn.close()

    def check_password(self, password):
        return check_password_hash(self.password, password)

    @staticmethod
    def update_password(user_id, password):
        """Set a new password for the user with the given id."""
        password_hash = generate_password_hash(password)

        conn = get_connection()
        cursor = conn.execute(
            "UPDATE users SET password = ? WHERE id = ?",
            (password_hash, user_id),
        )
        conn.commit()
        conn.close()

        return cursor.rowcount > 0


def _hash_token(raw_token: str) -> str:
    # sha256 (not the slow, salted werkzeug password hasher) is the
    # right tool here: the token itself is already 32 bytes of
    # `secrets`-grade randomness, so there's nothing for a slow hash
    # to protect against brute force -- we just need a deterministic
    # digest so a lookup-by-token is a plain indexed WHERE clause,
    # while still not storing the usable raw token at rest.
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class PasswordResetToken:
    """
    A single-use, time-limited token proving that whoever clicked the
    emailed link controls the associated email address -- this is
    what makes /reset_password real account recovery (as opposed to
    the old /forgot_password, which required already knowing the
    current password).
    """

    def __init__(self, id, user_id, expires_at, used):
        self.id = id
        self.user_id = user_id
        self.expires_at = expires_at
        self.used = used

    @staticmethod
    def create(user_id, ttl_seconds=PASSWORD_RESET_TTL_SECONDS):
        """
        Issue a fresh reset token for `user_id` and return the raw
        (unhashed) token string to email to the user. Any previous,
        still-valid tokens for this user are invalidated first, so at
        most one reset link is ever live at a time -- clicking an
        older email after requesting a new one shouldn't work.
        """
        conn = get_connection()
        conn.execute("DELETE FROM password_reset_tokens WHERE user_id = ?", (user_id,))

        raw_token = secrets.token_urlsafe(32)
        now = int(time.time())

        conn.execute(
            """
            INSERT INTO password_reset_tokens (user_id, token_hash, created_at, expires_at, used)
            VALUES (?, ?, ?, ?, 0)
            """,
            (user_id, _hash_token(raw_token), now, now + ttl_seconds),
        )
        conn.commit()
        conn.close()

        return raw_token

    @staticmethod
    def get_valid(raw_token):
        """
        Return the PasswordResetToken for `raw_token` if it exists,
        hasn't been used, and hasn't expired -- otherwise None. Doesn't
        distinguish *why* a token is invalid in its return value, so
        callers can't accidentally leak that distinction to the user.
        """
        conn = get_connection()
        row = conn.execute(
            "SELECT id, user_id, expires_at, used FROM password_reset_tokens WHERE token_hash = ?",
            (_hash_token(raw_token),),
        ).fetchone()
        conn.close()

        if row is None:
            return None

        token = PasswordResetToken(row["id"], row["user_id"], row["expires_at"], row["used"])

        if token.used or token.expires_at < int(time.time()):
            return None

        return token

    @staticmethod
    def mark_used(token_id):
        conn = get_connection()
        conn.execute("UPDATE password_reset_tokens SET used = 1 WHERE id = ?", (token_id,))
        conn.commit()
        conn.close()
