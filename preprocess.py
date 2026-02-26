"""
preprocess.py - Client Data Encryption/Decryption Module
PrivacyAI Financial Advisor - All data stays local, encrypted with Fernet (AES-128 CBC + HMAC-SHA256)
"""

from cryptography.fernet import Fernet, InvalidToken
import json
import os


KEY_FILE = "secret.key"


def generate_key():
    """Generate a new Fernet encryption key and save to file."""
    key = Fernet.generate_key()
    with open(KEY_FILE, "wb") as f:
        f.write(key)
    return key


def load_key():
    """Load existing key or generate a new one."""
    if os.path.exists(KEY_FILE):
        with open(KEY_FILE, "rb") as f:
            return f.read()
    else:
        return generate_key()


def get_cipher():
    """Get a Fernet cipher instance."""
    return Fernet(load_key())


def encrypt_json(file_path):
    """
    Encrypt a JSON file and save as _enc.json
    Returns the path to the encrypted file.
    """
    cipher = get_cipher()
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON in {file_path}. Please check the file format.")

    encrypted = cipher.encrypt(json.dumps(data).encode())
    enc_path = file_path.replace(".json", "_enc.json")
    with open(enc_path, "wb") as f:
        f.write(encrypted)

    # Remove the original unencrypted file for privacy
    if os.path.exists(file_path) and file_path != enc_path:
        os.remove(file_path)

    return enc_path


def decrypt_json(enc_path):
    """
    Decrypt an encrypted JSON file and return as dict.
    """
    cipher = get_cipher()
    try:
        with open(enc_path, "rb") as f:
            encrypted = f.read()
        decrypted = cipher.decrypt(encrypted).decode()
        return json.loads(decrypted)
    except InvalidToken:
        raise ValueError("Decryption failed. Key may have changed or file is corrupted.")
    except FileNotFoundError:
        raise FileNotFoundError(f"Encrypted file not found: {enc_path}")


def encrypt_data(data_dict):
    """Encrypt a dictionary directly (in-memory, no file I/O)."""
    cipher = get_cipher()
    return cipher.encrypt(json.dumps(data_dict).encode())


def decrypt_data(encrypted_bytes):
    """Decrypt bytes directly back to a dictionary."""
    cipher = get_cipher()
    return json.loads(cipher.decrypt(encrypted_bytes).decode())


if __name__ == "__main__":
    # Test encryption/decryption
    test_data = {"name": "Test Client", "risk_tolerance": "high"}
    encrypted = encrypt_data(test_data)
    print(f"Encrypted: {encrypted[:50]}...")
    decrypted = decrypt_data(encrypted)
    print(f"Decrypted: {decrypted}")
    print("Encryption module working correctly.")
