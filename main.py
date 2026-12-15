"""Factor up to 128 integers below 2^62 into primes, fast.

Strategy, cheapest first:
  * strip prime factors below 1000 with one batch gcd against their
    primorial (the gcd and the primorial arithmetic run in C),
  * deterministic Miller-Rabin, with the base set tiered by size
    (2,7,61 below 4.76e9; 2,3,5,7,11 below 2.16e12; the seven bases
    proven for everything below 2^64 above that),
  * for composites, strip prime factors below 10000 with a few more
    batch gcds against primorial chunks,
  * perfect-square check via isqrt (prime squares are common),
  * before rho, a perfect-cube check (float cube root, adjusted
    exactly) and 32 Fermat steps, which crack prime cubes and
    semiprimes whose factors sit close together almost for free,
  * Pollard-Brent rho with the gcd batched every 128 steps for the rest.
Results are cached per distinct input value; everything is
deterministic (fixed rho polynomial constants, no randomness).
"""

import os
from math import gcd, isqrt, prod
from itertools import compress

# ---------------------------------------------------------------- sieve
# Primes below 10000, plus primorial chunks for batch-gcd trial division.
_LIMIT = 10000
_sieve = bytearray(b"\x01") * _LIMIT
_sieve[0:2] = b"\x00\x00"
for _i in range(2, 100):
    if _sieve[_i]:
        _sieve[_i * _i:_LIMIT:_i] = b"\x00" * ((_LIMIT - 1 - _i * _i) // _i + 1)
_PRIMES = list(compress(range(_LIMIT), _sieve))

# First chunk: primes below 1000 (checked before Miller-Rabin).
# Remaining chunks: 128 primes each (checked only for composites).
_CHUNKS = [(prod(_PRIMES[:168]), _PRIMES[:168])]
for _j in range(168, len(_PRIMES), 128):
    _part = _PRIMES[_j:_j + 128]
    _CHUNKS.append((prod(_part), _part))


def _strip(m, chunk, out):
    """Divide out of m every prime factor from one primorial chunk.

    Appends each such prime (with multiplicity) to out and returns the
    remaining cofactor, which is coprime to every prime in the chunk.
    """
    g = gcd(m, chunk[0])
    if g == 1:
        return m
    if g < _LIMIT and _sieve[g]:
        found = (g,)  # the common case: one distinct small factor
    else:
        found = []
        for p in chunk[1]:
            if p * p > g:
                break
            if g % p == 0:
                found.append(p)
                while g % p == 0:
                    g //= p
                if g == 1:
                    break
        if g > 1:
            found.append(g)  # leftover of the gcd is prime
    for p in found:
        while m % p == 0:
            out.append(p)
            m //= p
    return m


def _is_prime(n):
    """Deterministic Miller-Rabin for n < 2^62.

    Callers guarantee n is odd, above 10^6 and free of prime factors
    below 1000, so no base below is a multiple of n.
    """
    d = n - 1
    s = (d & -d).bit_length() - 1  # exponent of 2 in n - 1
    d >>= s
    if n < 4759123141:
        bases = (2, 7, 61)
    elif n < 2152302898747:
        bases = (2, 3, 5, 7, 11)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    for a in bases:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n):
    """Pollard-Brent: return a nontrivial factor of composite n."""
    c = 1
    while True:
        y = 2
        r = 1
        g = 1
        x = ys = 2
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = 128 if r - k > 128 else r - k
                q = 1
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
        if g == n:
            # The batch caught both factors at once; replay it slowly.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1  # degenerate polynomial for this n; try the next one


def _factor(m, out):
    """Append the prime factors of m (unsorted) to out."""
    m = _strip(m, _CHUNKS[0], out)
    if m == 1:
        return
    if m <= 1000000:
        out.append(m)  # no factor below 1000 left, so m is prime
        return
    r = isqrt(m)
    if r * r == m:
        _factor(r, out)
        _factor(r, out)
        return
    if _is_prime(m):
        out.append(m)
        return
    # Composite with no small factor below 1000: try the wider chunks.
    before = m
    for chunk in _CHUNKS[1:]:
        m = _strip(m, chunk, out)
        if m == 1:
            return
    if m != before:
        _factor(m, out)
        return
    # Perfect cube?  The float root of m < 2^62 is within 1 of the true
    # root (the root is below 2^21, far inside double precision), and
    # the two adjustment loops make the check exact regardless.
    r = round(m ** (1 / 3))
    while (r + 1) ** 3 <= m:
        r += 1
    while r ** 3 > m:
        r -= 1
    if r ** 3 == m:
        _factor(r, out)
        _factor(r, out)
        _factor(r, out)
        return
    # A few Fermat steps: semiprimes built from two primes near the
    # same bound split here in microseconds instead of a rho run.
    a = isqrt(m) + 1
    b2 = a * a - m
    for _ in range(32):
        b = isqrt(b2)
        if b * b == b2 and a - b > 1:
            _factor(a - b, out)
            _factor(a + b, out)
            return
        b2 += 2 * a + 1
        a += 1
    d = _rho(m)
    _factor(d, out)
    _factor(m // d, out)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = ""
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    values = list(map(int, data.split()))
    cache = {}
    lines = []
    for x in values[1:1 + values[0]]:
        line = cache.get(x)
        if line is None:
            factors = []
            _factor(x, factors)
            factors.sort()
            line = " ".join(map(str, factors))
            cache[x] = line
        lines.append(line)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(lines))
        fh.write("\n")


if __name__ == "__main__":
    main()
