#!/usr/bin/env python3
"""
Automated Correctness, Boundary, and Persistent-Stdin Verification Suite for KeyHunt-Cuda.

Pure-Python implementation (zero third-party dependencies):
- Exact secp256k1 elliptic curve arithmetic
- SHA-256 + pure-Python RIPEMD-160 (works even when OpenSSL 3 disables legacy RIPEMD-160)
- Base58Check compressed P2PKH address & WIF generation
- Boundary, alignment, sub-step, multi-step, near-zero, --gpux auto, and --range-stdin verification
"""

import argparse
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Pure-Python secp256k1 & Bitcoin Compressed P2PKH / WIF Reference
# ---------------------------------------------------------------------------

SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SECP_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
SECP_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8


def ec_add(p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % SECP_P == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, SECP_P - 2, SECP_P)) % SECP_P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, SECP_P - 2, SECP_P)) % SECP_P
    x3 = (lam * lam - x1 - x2) % SECP_P
    y3 = (lam * (x1 - x3) - y1) % SECP_P
    return (x3, y3)


def ec_mul(k: int) -> Tuple[int, int]:
    assert 1 <= k < SECP_N, f"Invalid scalar {k}"
    res = None
    addend: Optional[Tuple[int, int]] = (SECP_GX, SECP_GY)
    while k > 0:
        if k & 1:
            res = ec_add(res, addend)
        addend = ec_add(addend, addend)
        k >>= 1
    assert res is not None
    return res


def _rol32(x: int, n: int) -> int:
    return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF


def ripemd160_pure(data: bytes) -> bytes:
    """Pure-Python RIPEMD-160 reference (independent of OpenSSL provider config)."""
    msg = bytearray(data)
    orig_bit_len = (len(msg) * 8) & 0xFFFFFFFFFFFFFFFF
    msg.append(0x80)
    while (len(msg) % 64) != 56:
        msg.append(0x00)
    msg += struct.pack("<Q", orig_bit_len)

    rl = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
        3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12,
        1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
        4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13,
    ]
    rr = [
        5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12,
        6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
        15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13,
        8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
        12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11,
    ]
    sl = [
        11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8,
        7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
        11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5,
        11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
        9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6,
    ]
    sr = [
        8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6,
        9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
        9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5,
        15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
        8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11,
    ]
    kl = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
    kr = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000]

    def f(j: int, x: int, y: int, z: int) -> int:
        if j < 16:
            return x ^ y ^ z
        elif j < 32:
            return (x & y) | ((~x & 0xFFFFFFFF) & z)
        elif j < 48:
            return (x | (~y & 0xFFFFFFFF)) ^ z
        elif j < 64:
            return (x & z) | (y & (~z & 0xFFFFFFFF))
        else:
            return x ^ (y | (~z & 0xFFFFFFFF))

    h0, h1, h2, h3, h4 = 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0

    for offset in range(0, len(msg), 64):
        X = struct.unpack("<16I", msg[offset:offset + 64])
        al, bl, cl, dl, el = h0, h1, h2, h3, h4
        ar, br, cr, dr, er = h0, h1, h2, h3, h4
        for j in range(80):
            rnd = j >> 4
            tl = (_rol32((al + f(j, bl, cl, dl) + X[rl[j]] + kl[rnd]) & 0xFFFFFFFF, sl[j]) + el) & 0xFFFFFFFF
            al, el, dl, cl, bl = el, dl, _rol32(cl, 10), bl, tl

            tr = (_rol32((ar + f(79 - j, br, cr, dr) + X[rr[j]] + kr[rnd]) & 0xFFFFFFFF, sr[j]) + er) & 0xFFFFFFFF
            ar, er, dr, cr, br = er, dr, _rol32(cr, 10), br, tr

        t = (h1 + cl + dr) & 0xFFFFFFFF
        h1 = (h2 + dl + er) & 0xFFFFFFFF
        h2 = (h3 + el + ar) & 0xFFFFFFFF
        h3 = (h4 + al + br) & 0xFFFFFFFF
        h4 = (h0 + bl + cr) & 0xFFFFFFFF
        h0 = t

    return struct.pack("<5I", h0, h1, h2, h3, h4)


B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def b58check_encode(payload: bytes) -> str:
    chk = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    raw = payload + chk
    zeros = 0
    for b in raw:
        if b == 0:
            zeros += 1
        else:
            break
    num = int.from_bytes(raw, "big")
    chars = []
    while num > 0:
        num, rem = divmod(num, 58)
        chars.append(B58_ALPHABET[rem])
    return ("1" * zeros) + "".join(reversed(chars))


def privkey_to_compressed_p2pkh(privkey: int) -> Tuple[str, str, str]:
    """Returns (btc_address, wif_compressed, pubkey_hex_compressed)."""
    x, y = ec_mul(privkey)
    prefix = b"\x03" if (y & 1) else b"\x02"
    pubkey = prefix + x.to_bytes(32, "big")
    h160 = ripemd160_pure(hashlib.sha256(pubkey).digest())
    addr = b58check_encode(b"\x00" + h160)
    wif = b58check_encode(b"\x80" + privkey.to_bytes(32, "big") + b"\x01")
    return addr, wif, pubkey.hex().upper()


def verify_reference_implementation() -> None:
    # k = 1 standard vector
    addr1, wif1, pub1 = privkey_to_compressed_p2pkh(1)
    assert addr1 == "1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH", f"Unexpected k=1 address: {addr1}"
    assert wif1 == "KwDiBf89QgGbjEhKnhXJuH7LrciVrZi3qYjgd9M7rFU73sVHnoWn", f"Unexpected k=1 WIF: {wif1}"
    # k = 0x46b9e861b63d3509c88b7817275a30d22d62c8cd8fa6486ddee35ef0d8e0495f from SECP256K1.cpp
    x, y = ec_mul(0x46b9e861b63d3509c88b7817275a30d22d62c8cd8fa6486ddee35ef0d8e0495f)
    assert x == 0x2500e7f3fbddf2842903f544ddc87494ce95029ace4e257d54ba77f2bc1f3a88
    assert y == 0x37a9461c4f1c57fecc499753381e772a128a5820a924a2fa05162eb662987a9f


# ---------------------------------------------------------------------------
# Test Runner Helpers
# ---------------------------------------------------------------------------

PRIV_HEX_RE = re.compile(r"Priv \(HEX\):\s*([0-9A-Fa-f]+)")
PRIV_WIF_RE = re.compile(r"Priv \(WIF\):\s*p2pkh:([1-9A-HJ-NP-Za-km-z]+)")
PUB_ADDR_RE = re.compile(r"PubAddress:\s*([1-9A-HJ-NP-Za-km-z]+)")
RANGE_DONE_RE = re.compile(
    r"\[RANGE_DONE\]\s+([0-9A-Fa-f]+):([0-9A-Fa-f]+)\s+elapsed=([0-9.]+)\s+speed=([0-9.]+)\s+found=([01])"
)


def parse_found_privkeys(stdout: str) -> List[int]:
    return [int(m.group(1), 16) for m in PRIV_HEX_RE.finditer(stdout)]


def run_cli_case(
    binary: str,
    gpu_id: int,
    start_key: int,
    end_key: int,
    target_key: Optional[int],
    extra_args: Optional[List[str]] = None,
    timeout: float = 60.0,
) -> Tuple[bool, str]:
    """Runs KeyHunt CLI on [start_key, end_key] and verifies exact key discovery (or non-discovery)."""
    if target_key is not None:
        addr, expected_wif, _ = privkey_to_compressed_p2pkh(target_key)
    else:
        # Use end_key + 1 (immediately outside range, often in the same GPU wave) to verify strict tail rejection
        outside_k = end_key + 1
        addr, expected_wif, _ = privkey_to_compressed_p2pkh(outside_k)

    with tempfile.NamedTemporaryFile(prefix="kh_found_", suffix=".txt", delete=False) as tf:
        out_path = tf.name

    try:
        cmd = [
            binary,
            "-t", "0",
            "-g",
            "--gpui", str(gpu_id),
            "-m", "address",
            "--coin", "BTC",
            "-o", out_path,
            "--range", f"{start_key:X}:{end_key:X}",
        ]
        if extra_args:
            cmd.extend(extra_args)
        cmd.append(addr)

        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        out = proc.stdout
        if proc.returncode != 0:
            return False, f"Non-zero exit code {proc.returncode}\nOutput:\n{out}"

        found_keys = parse_found_privkeys(out)
        if target_key is not None:
            if target_key not in found_keys:
                return (
                    False,
                    f"Expected key 0x{target_key:X} in [0x{start_key:X}, 0x{end_key:X}], "
                    f"found={[hex(k) for k in found_keys]}\nOutput:\n{out[-1200:]}",
                )
            wifs = PRIV_WIF_RE.findall(out)
            if expected_wif not in wifs:
                return False, f"WIF mismatch: expected {expected_wif}, got {wifs}"
            addrs = PUB_ADDR_RE.findall(out)
            if addr not in addrs:
                return False, f"PubAddress mismatch: expected {addr}, got {addrs}"
        else:
            if found_keys:
                return False, f"Expected 0 matches, but found {[hex(k) for k in found_keys]}"
        return True, "OK"
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout}s on range {start_key:X}:{end_key:X}"
    finally:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass


def build_boundary_cases() -> List[Tuple[str, int, int, Optional[int], Optional[List[str]]]]:
    """Returns list of (name, start, end, target_key_or_None, extra_args)."""
    cases: List[Tuple[str, int, int, Optional[int], Optional[List[str]]]] = []

    # 1. Tiny ranges near zero (guarded fallback path: dx == 0 / point doubling edge cases)
    cases.append(("near_zero_k1_first", 1, 1000, 1, None))
    cases.append(("near_zero_k2", 1, 1000, 2, None))
    cases.append(("near_zero_k255_boundary", 1, 5000, 255, None))
    cases.append(("near_zero_k256_boundary", 1, 5000, 256, None))
    cases.append(("near_zero_k1000_last", 1, 1000, 1000, None))
    cases.append(("near_zero_k0_1024_dx0", 1024, 5000, 1025, None))
    cases.append(("near_zero_cross_grp_1024", 1, 5000, 1024, None))
    cases.append(("near_zero_cross_grp_2048", 1, 5000, 2048, None))
    cases.append(("near_zero_cross_grp_4096", 1, 5000, 4096, None))

    # 2. Sub-step and single-key / two-key degenerate ranges & strict out-of-range tail rejection
    base64 = 0xDEADBEEFCAFEBABE
    cases.append(("single_key_range", base64, base64, base64, None))
    cases.append(("out_of_range_tail_reject", base64, base64, None, None))
    cases.append(("two_key_range_first", base64, base64 + 1, base64, None))
    cases.append(("two_key_range_second", base64, base64 + 1, base64 + 1, None))
    cases.append(("small_prime_len_start", base64 + 7, base64 + 7 + 997, base64 + 7, None))
    cases.append(("small_prime_len_end", base64 + 7, base64 + 7 + 997, base64 + 7 + 997, None))
    cases.append(("small_prime_len_empty", base64 + 7, base64 + 7 + 997, None, None))

    # 3. Exact start, start+1, mid, end-1, end on non-aligned 64-bit, 80-bit, and 128-bit offsets
    base80 = 0x7A3F9C1D5E8B204619AB
    span_med = 0x3579BD  # 3,504,573 keys (smaller than 1 full large-GPU step)
    cases.append(("80bit_range_start", base80, base80 + span_med, base80, None))
    cases.append(("80bit_range_start_plus_1", base80, base80 + span_med, base80 + 1, None))
    cases.append(("80bit_range_mid", base80, base80 + span_med, base80 + (span_med // 2), None))
    cases.append(("80bit_range_end_minus_1", base80, base80 + span_med, base80 + span_med - 1, None))
    cases.append(("80bit_range_end", base80, base80 + span_med, base80 + span_med, None))

    # 4. Warp (32), Block (128/256/512), GRP_SIZE (512/1024/2048), and stride boundaries
    base128 = 0x9F8E7D6C5B4A39281706F5E4D3C2B1A0
    span_128 = 0x800005  # 8,388,614 keys
    for off in [31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049]:
        cases.append((f"128bit_boundary_off_{off}", base128, base128 + span_128, base128 + off, None))
    cases.append(("128bit_exact_tail", base128, base128 + span_128, base128 + span_128, None))

    # 5. Multi-step range (>1 full GPU launch step) with unaligned prime span using explicit --gpux 64,128
    # For grid 64x128 = 8,192 threads, even at STEP_SIZE=2048 one step = 16,777,216 keys;
    # span = 60,000,013 (~3.57 steps) guarantees multiple full steps + a partial final step!
    base_multi = 0x13579BDF2468ACE0112233
    span_multi = 60_000_013
    cases.append(("multistep_step0_start", base_multi, base_multi + span_multi, base_multi, ["--gpux", "64,128"]))
    cases.append(("multistep_mid", base_multi, base_multi + span_multi, base_multi + 37_654_321, ["--gpux", "64,128"]))
    cases.append(("multistep_exact_end_minus_1", base_multi, base_multi + span_multi, base_multi + span_multi - 1, ["--gpux", "64,128"]))
    cases.append(("multistep_exact_end", base_multi, base_multi + span_multi, base_multi + span_multi, ["--gpux", "64,128"]))

    return cases


def test_range_stdin(binary: str, gpu_id: int) -> Tuple[bool, str]:
    """Tests persistent --range-stdin mode across multiple consecutive hit & miss ranges."""
    target_key = 0x55AA55AA1234567890ABCD
    addr, expected_wif, _ = privkey_to_compressed_p2pkh(target_key)

    ranges = [
        # (start, end, expected_found)
        (0x1000000, 0x10FFFFF, 0),                                   # Miss 1
        (target_key, target_key + 0x200000, 1),                      # Hit at exact range_start
        (0x2000000, 0x21FFFFF, 0),                                   # Miss 2 (verify zero state leakage)
        (target_key - 0x200000, target_key, 1),                      # Hit at exact range_end
        (target_key - 0x123456, target_key + 0x123456, 1),           # Hit mid-range
        (0x3000000, 0x3054321, 0),                                   # Miss 3
    ]
    stdin_payload = "\n".join(f"{s:X}:{e:X}" for s, e, _ in ranges) + "\n"

    with tempfile.NamedTemporaryFile(prefix="kh_stdin_", suffix=".txt", delete=False) as tf:
        out_path = tf.name

    try:
        cmd = [
            binary,
            "-t", "0",
            "-g",
            "--gpui", str(gpu_id),
            "-m", "address",
            "--coin", "BTC",
            "-o", out_path,
            "--range-stdin",
            addr,
        ]
        proc = subprocess.run(
            cmd,
            input=stdin_payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90.0,
        )
        out = proc.stdout
        if proc.returncode != 0:
            return False, f"--range-stdin exited with code {proc.returncode}\nOutput:\n{out}"

        done_matches = RANGE_DONE_RE.findall(out)
        if len(done_matches) != len(ranges):
            return (
                False,
                f"Expected {len(ranges)} [RANGE_DONE] lines, got {len(done_matches)}\nOutput:\n{out}",
            )

        for idx, ((exp_s, exp_e, exp_f), (got_s, got_e, elapsed_s, speed_s, got_f)) in enumerate(
            zip(ranges, done_matches)
        ):
            if int(got_s, 16) != exp_s or int(got_e, 16) != exp_e:
                return False, f"Range {idx} mismatch: expected {exp_s:X}:{exp_e:X}, got {got_s}:{got_e}"
            if int(got_f) != exp_f:
                return False, f"Range {idx} found flag mismatch: expected {exp_f}, got {got_f}\nOutput:\n{out}"

        found_keys = parse_found_privkeys(out)
        expected_hits = sum(r[2] for r in ranges)
        if len(found_keys) != expected_hits or any(k != target_key for k in found_keys):
            return False, f"Expected {expected_hits} hits of 0x{target_key:X}, got {[hex(k) for k in found_keys]}"

        return True, f"OK ({len(ranges)} consecutive ranges verified cleanly)"
    finally:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass


def test_gpux_auto(binary: str, gpu_id: int) -> Tuple[bool, str]:
    """Tests --gpux auto micro-benchmark and subsequent exact key discovery."""
    base = 0xABCDEF01234567891000
    span = 0x400000
    target = base + span - 7
    return run_cli_case(
        binary=binary,
        gpu_id=gpu_id,
        start_key=base,
        end_key=base + span,
        target_key=target,
        extra_args=["--gpux", "auto"],
        timeout=60.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify KeyHunt-Cuda correctness and boundary coverage")
    parser.add_argument("--binary", required=True, help="Path to KeyHunt / KeyHunt-Cuda executable")
    parser.add_argument("--gpui", type=int, default=0, help="GPU device index (default: 0)")
    parser.add_argument(
        "--skip-new-flags",
        action="store_true",
        help="Skip --range-stdin and --gpux auto tests (for testing legacy baseline binary)",
    )
    args = parser.parse_args()

    print("[1/4] Verifying pure-Python secp256k1 + Hash160 + Base58Check reference...")
    verify_reference_implementation()
    print("      Reference self-check PASSED.")

    cases = build_boundary_cases()
    print(f"[2/4] Running {len(cases)} boundary, alignment, sub-step, multi-step & near-zero cases...")
    passed = 0
    failed = 0
    t0 = time.time()
    for idx, (name, s, e, target, extra) in enumerate(cases, 1):
        ok, msg = run_cli_case(args.binary, args.gpui, s, e, target, extra_args=extra)
        status = "PASS" if ok else "FAIL"
        print(f"  [{idx:02d}/{len(cases):02d}] {status:4s} | {name:32s} | {msg if not ok else 'OK'}")
        if ok:
            passed += 1
        else:
            failed += 1

    if not args.skip_new_flags:
        print("[3/4] Testing persistent --range-stdin multi-range mode...")
        ok_stdin, msg_stdin = test_range_stdin(args.binary, args.gpui)
        print(f"  [{'PASS' if ok_stdin else 'FAIL':4s}] --range-stdin | {msg_stdin}")
        if ok_stdin:
            passed += 1
        else:
            failed += 1

        print("[4/4] Testing --gpux auto autotuner mode...")
        ok_auto, msg_auto = test_gpux_auto(args.binary, args.gpui)
        print(f"  [{'PASS' if ok_auto else 'FAIL':4s}] --gpux auto   | {msg_auto}")
        if ok_auto:
            passed += 1
        else:
            failed += 1
    else:
        print("[3/4] Skipping --range-stdin & --gpux auto (--skip-new-flags enabled).")

    elapsed = time.time() - t0
    print(f"\nSummary: {passed} passed, {failed} failed in {elapsed:.2f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
