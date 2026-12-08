import getpass
import hashlib
import secrets


ITERATIONS = 600_000


def generate_password_hash(password: str) -> str:
    salt = secrets.token_bytes(16)

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        ITERATIONS,
    )

    return (
        f"pbkdf2_sha256${ITERATIONS}"
        f"${salt.hex()}${digest.hex()}"
    )


def main():
    password = getpass.getpass("Enter password: ")
    confirm = getpass.getpass("Confirm password: ")

    if not password:
        print("Error: Password cannot be empty.")
        return

    if password != confirm:
        print("Error: Passwords do not match.")
        return

    print("\nGenerated password hash:")
    print(generate_password_hash(password))


if __name__ == "__main__":
    main()