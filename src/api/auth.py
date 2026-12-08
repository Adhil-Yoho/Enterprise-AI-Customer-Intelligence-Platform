import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone
from typing import Annotated
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel, Field


JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = "HS256"

try:
    ACCESS_TOKEN_MINUTES = int(
        os.getenv("ACCESS_TOKEN_MINUTES", "60")
    )
except ValueError as exc:
    raise RuntimeError(
        "ACCESS_TOKEN_MINUTES must be a valid integer."
    ) from exc

if len(JWT_SECRET) < 32:
    raise RuntimeError(
        "JWT_SECRET must contain at least 32 characters."
    )

if not 1 <= ACCESS_TOKEN_MINUTES <= 1440:
    raise RuntimeError(
        "ACCESS_TOKEN_MINUTES must be between 1 and 1440."
    )


PASSWORD_HASH_ALGORITHM = "pbkdf2_sha256"

MIN_PBKDF2_ITERATIONS = 100_000
MAX_PBKDF2_ITERATIONS = 2_000_000
DUMMY_ITERATIONS = 600_000
DUMMY_SALT = b"dummy-salt-value"


def verify_password_hash(
    password: str,
    encoded_hash: str,
) -> bool:
    """
    Verify a password against a PBKDF2-SHA256 hash.

    Format:
    pbkdf2_sha256$iterations$salt_hex$digest_hex
    """

    try:
        algorithm, iterations_text, salt_hex, digest_hex = (
            encoded_hash.split("$")
        )

        if algorithm != PASSWORD_HASH_ALGORITHM:
            return False

        iterations = int(iterations_text)

        if not (
            MIN_PBKDF2_ITERATIONS
            <= iterations
            <= MAX_PBKDF2_ITERATIONS
        ):
            return False

        salt = bytes.fromhex(salt_hex)
        expected_digest = bytes.fromhex(digest_hex)

        if len(salt) != 16 or len(expected_digest) != 32:
            return False

        actual_digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        )

        return hmac.compare_digest(
            actual_digest,
            expected_digest,
        )

    except (ValueError, TypeError):
        return False


oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/login"
)


class LoginRequest(BaseModel):
    username: str = Field(
        min_length=1,
        max_length=100,
    )

    password: str = Field(
        min_length=1,
        max_length=200,
    )


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    username: str


def _configured_users():
    users = {}

    for role in ("ADMIN", "ANALYST", "VIEWER"):
        username = os.getenv(
            f"{role}_USERNAME",
            "",
        ).strip()

        password_hash = os.getenv(
            f"{role}_PASSWORD_HASH",
            "",
        ).strip()

        if not username:
            continue

        if not password_hash:
            raise RuntimeError(
                f"{role}_PASSWORD_HASH is not configured."
            )

        if username in users:
            raise RuntimeError(
                "Duplicate usernames are configured. "
                "Each role must have a unique username."
            )

        users[username] = {
            "username": username,
            "role": role.lower(),
            "password_hash": password_hash,
        }

    return users


def authenticate_user(
    username: str,
    password: str,
):
    users = _configured_users()
    user = users.get(username)

    if user is None:
        hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            DUMMY_SALT,
            DUMMY_ITERATIONS,
        )
        return None

    if not verify_password_hash(
        password,
        user["password_hash"],
    ):
        return None

    return {
        "username": user["username"],
        "role": user["role"],
    }


def create_access_token(user: dict):
    now = datetime.now(timezone.utc)

    expires = now + timedelta(
        minutes=ACCESS_TOKEN_MINUTES
    )

    payload = {
        "sub": user["username"],
        "role": user["role"],
        "exp": expires,
        "iat": now,
    }

    return jwt.encode(
        payload,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
):
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={
            "WWW-Authenticate": "Bearer",
        },
    )

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
        )

        username = payload.get("sub")
        role = payload.get("role")

        if (
            not isinstance(username, str)
            or not username
            or role not in {"admin", "analyst", "viewer"}
        ):
            raise credentials_error

        configured = _configured_users().get(username)

        if (
            configured is None
            or configured["role"] != role
        ):
            raise credentials_error

        return {
            "username": username,
            "role": role,
        }

    except jwt.InvalidTokenError:
        raise credentials_error


def require_roles(*allowed_roles):
    async def role_checker(
        user: Annotated[
            dict,
            Depends(get_current_user),
        ],
    ):
        if user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "You do not have permission "
                    "to perform this action."
                ),
            )

        return user

    return role_checker
