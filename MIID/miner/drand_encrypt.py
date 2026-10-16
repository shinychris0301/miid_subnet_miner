# MIID/miner/drand_encrypt.py
#
# Phase 4: Drand timelock encryption for miners.
# Encrypts image data with drand timelock so it can only be
# decrypted after the target drand round is released.

import bittensor as bt
from typing import Optional


# Use bittensor's built-in timelock (backed by bittensor_drand) so we don't
# need the separate `timelock` Python package. Available on bittensor>=9.
try:
    from bittensor import timelock as _bt_timelock
    from bittensor_drand import get_latest_round as _get_latest_round
    TLOCK_AVAILABLE = True
except ImportError:
    TLOCK_AVAILABLE = False
    # Don't log warning at import time - will be logged when used


# Drand Quicknet public key for encryption
# See: https://docs.drand.love/docs/cryptography/quicknet
DRAND_QUICKNET_PK = "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"


def encrypt_for_drand(data: bytes, target_round: int) -> bytes:
    """Encrypt data with drand timelock.

    Uses Identity-Based Encryption (IBE) where the drand round
    serves as the identity. The data can only be decrypted after
    the drand beacon releases the signature for the target round.

    Args:
        data: Raw bytes to encrypt
        target_round: Drand round number when decryption becomes possible

    Returns:
        Encrypted bytes (tlock ciphertext)

    Raises:
        ImportError: If timelock package is not installed
        Exception: If encryption fails
    """
    if not TLOCK_AVAILABLE:
        raise ImportError(
            "bittensor.timelock not available. "
            "Upgrade bittensor to >=9 (which ships bittensor_drand)."
        )

    # bittensor.timelock takes a relative `n_blocks`; convert from the
    # absolute target_round supplied by the validator. block_time=3.0
    # (drand QuickNet period) makes 1 block == 1 drand round.
    #
    # The current round is derived from the wall clock, NOT fetched over HTTP.
    # QuickNet is deterministic (genesis 1692803367, one round every 3s) and
    # the clock-derived value was verified to match the live API exactly —
    # while the HTTP fetch (bittensor_drand.get_latest_round) hung for ~20
    # minutes on 2026-08-19 and failed outright on 2026-08-20, each time
    # costing a submission slot (an in-band background_edit at identity 0.7135
    # was generated and then dropped because this fetch failed). The tlock
    # encryption itself is pure local crypto: verified to produce a valid
    # ciphertext with networking fully blocked.
    _QUICKNET_GENESIS = 1692803367
    _QUICKNET_PERIOD = 3.0
    import time as _time
    latest = int((_time.time() - _QUICKNET_GENESIS) / _QUICKNET_PERIOD) + 1
    if latest <= 0:
        # System clock is broken — fall back to the network fetch.
        latest = int(_get_latest_round())
    n_blocks = max(1, int(target_round) - latest)
    ciphertext, _reveal_round = _bt_timelock.encrypt(
        data, n_blocks=n_blocks, block_time=3.0
    )

    bt.logging.debug(
        f"Encrypted {len(data)} bytes for drand round {target_round}"
    )

    return ciphertext


def decrypt_with_drand(encrypted_data: bytes, drand_signature: bytes = None) -> bytes:
    """Decrypt timelock-encrypted data using drand signature.

    This can only succeed after the target round's signature is available.

    Args:
        encrypted_data: Tlock-encrypted ciphertext
        drand_signature: Unused; bittensor.timelock fetches the signature
            itself. Kept for backwards compatibility.

    Returns:
        Decrypted original data

    Raises:
        ImportError: If bittensor.timelock is not available
        Exception: If decryption fails
    """
    if not TLOCK_AVAILABLE:
        raise ImportError(
            "bittensor.timelock not available. "
            "Upgrade bittensor to >=9 (which ships bittensor_drand)."
        )

    plaintext = _bt_timelock.decrypt(encrypted_data, no_errors=False)
    if plaintext is None:
        raise RuntimeError("Decryption failed (drand round not yet revealed?)")

    bt.logging.debug(f"Decrypted {len(plaintext)} bytes")

    return plaintext


def encrypt_image_for_drand(
    image_bytes: bytes,
    target_round: int
) -> Optional[bytes]:
    """Encrypt image bytes with drand timelock.

    Wrapper around encrypt_for_drand with error handling.

    Args:
        image_bytes: Raw image bytes to encrypt
        target_round: Drand round when decryption becomes possible

    Returns:
        Encrypted bytes, or None if encryption fails
    """
    # encrypt_for_drand makes network calls (bittensor_drand fetches the
    # latest round over HTTP) with no usable timeout of its own. Measured
    # 2026-08-19: one such call hung for ~20 minutes waiting for the OS to
    # abandon the TCP connection, which burned an entire 1200s challenge
    # budget, skipped every pending retry, left a slot unfilled, and pushed
    # completion past the synapse deadline — one hung fetch zeroed the whole
    # challenge. Run the call under a hard deadline with one retry so the
    # worst case is ~2*DRAND_ENCRYPT_TIMEOUT_S instead of unbounded.
    import concurrent.futures
    import os
    deadline_s = float(os.environ.get("MIID_DRAND_ENCRYPT_TIMEOUT_S", "45"))
    last_err: Optional[Exception] = None
    for attempt in (1, 2):
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            fut = pool.submit(encrypt_for_drand, image_bytes, target_round)
            return fut.result(timeout=deadline_s)
        except ImportError as e:
            bt.logging.error(f"Timelock not available: {e}")
            return None
        except concurrent.futures.TimeoutError:
            last_err = TimeoutError(
                f"drand encrypt exceeded {deadline_s:.0f}s (attempt {attempt}/2)"
            )
            bt.logging.warning(f"Drand encryption timeout: {last_err}")
        except Exception as e:
            last_err = e
            bt.logging.warning(
                f"Drand encryption error (attempt {attempt}/2): {e}"
            )
        finally:
            # Don't block on a hung worker thread; let it die with the process.
            pool.shutdown(wait=False)
    bt.logging.error(f"Drand encryption failed: {last_err}")
    return None


def is_timelock_available() -> bool:
    """Check if timelock encryption is available.

    Returns:
        True if timelock package is installed and working
    """
    return TLOCK_AVAILABLE


def validate_encrypted_data(encrypted_data: bytes) -> bool:
    """Basic validation of encrypted data format.

    Args:
        encrypted_data: Bytes that should be tlock ciphertext

    Returns:
        True if data appears to be valid tlock ciphertext
    """
    if not encrypted_data:
        return False

    # Tlock ciphertext has a minimum size
    if len(encrypted_data) < 100:
        return False

    # TODO: Add more detailed validation if needed
    return True
