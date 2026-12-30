"""Administrator login: hashed passwords, and a session cookie."""

import base64
import hashlib
import hmac
import secrets
import threading
import time

from fastapi import HTTPException, Request, Response

COOKIE = "masaa_session"
HOURS = 12
MIN_PASSWORD = 8
MAX_TRIES, WAIT_SECONDS = 5, 60


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1,
                         maxmem=64 * 1024 * 1024)
    return "$".join(base64.b64encode(b).decode() for b in (salt, key))


def password_matches(password: str, stored: str) -> bool:
    salt = base64.b64decode(stored.split("$")[0])
    return hmac.compare_digest(hash_password(password, salt), stored)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Auth:
    def __init__(self, store):
        self.store = store
        self.failures: dict[str, list[float]] = {}
        self.lock = threading.Lock()
        self.nobody = hash_password(secrets.token_urlsafe())

    def login(self, username: str, password: str, request: Request, response: Response):
        now = time.monotonic()
        with self.lock:
            self.failures = {u: t for u, times in self.failures.items()
                             if (t := [x for x in times if now - x < WAIT_SECONDS])}
            if len(self.failures.get(username, [])) >= MAX_TRIES:
                raise HTTPException(429, "Too many wrong tries. Wait a minute.")
            # Counted before checking, so parallel guesses cannot slip through.
            self.failures.setdefault(username, []).append(now)
        user = self.store.user(username)
        # Check a password even for unknown names, so timing reveals nothing.
        good = password_matches(password, user["password_hash"] if user else self.nobody)
        if not (user and good):
            raise HTTPException(401, "Wrong username or password")
        with self.lock:
            self.failures.pop(username, None)
        token = secrets.token_urlsafe(32)
        self.store.add_session(_digest(token), user["user_id"], HOURS)
        response.set_cookie(COOKIE, token, max_age=HOURS * 3600, httponly=True,
                            samesite="strict", secure=request.url.scheme == "https")

    def logout(self, request: Request, response: Response):
        if token := request.cookies.get(COOKIE):
            self.store.end_session(_digest(token))
        response.delete_cookie(COOKIE)

    def current(self, request: Request) -> str | None:
        token = request.cookies.get(COOKIE)
        return self.store.session_user(_digest(token)) if token else None

    def require(self, request: Request) -> str:
        user = self.current(request)
        if not user:
            raise HTTPException(401, "Please log in as an administrator")
        return user
