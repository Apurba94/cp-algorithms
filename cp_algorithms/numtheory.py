"""Number theory: extended gcd, inverses, CRT, linear sieve with smallest prime factors, Miller-Rabin,
Pollard's rho, divisors, Euler phi, binomials mod p (factorials and Lucas), matrix power, NTT
convolution modulo 998244353, baby-step giant-step discrete log, primitive roots."""
import math
import random

MOD = 998_244_353


def ext_gcd(a, b):
    """Return (g, x, y) with a*x + b*y = g = gcd(a, b)."""
    x0, y0, x1, y1 = 1, 0, 0, 1
    while b:
        q, a, b = a // b, b, a % b
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    return a, x0, y0


def mod_inverse(a, m):
    g, x, _ = ext_gcd(a % m, m)
    if g != 1:
        raise ValueError("%d has no inverse modulo %d" % (a, m))
    return x % m


def crt(remainders, moduli):
    """Chinese remainder theorem for possibly non-coprime moduli. Returns (x, lcm) or None if inconsistent."""
    x, m = 0, 1
    for r, mi in zip(remainders, moduli):
        g, p, _ = ext_gcd(m, mi)
        if (r - x) % g:
            return None
        lcm = m // g * mi
        x = (x + (r - x) // g * p % (mi // g) * m) % lcm
        m = lcm
    return x, m


def linear_sieve(n):
    """Smallest prime factor for 0..n and the list of primes, O(n)."""
    spf = [0] * (n + 1)
    primes = []
    for i in range(2, n + 1):
        if spf[i] == 0:
            spf[i] = i
            primes.append(i)
        for p in primes:
            if p > spf[i] or i * p > n:
                break
            spf[i * p] = p
    return spf, primes


def factorize_spf(x, spf):
    out = {}
    while x > 1:
        p = spf[x]
        while x % p == 0:
            x //= p
            out[p] = out.get(p, 0) + 1
    return out


def is_prime(n):
    """Deterministic Miller-Rabin primality test (exact for every n < 3.3e24)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):   # deterministic for n < 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_rho(n, rng=random.Random(12345)):
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    while True:
        c = rng.randrange(1, n)
        f = lambda x: (x * x + c) % n
        x = y = rng.randrange(2, n)
        d = 1
        while d == 1:                 # Brent-style batching of gcds
            q, xs = 1, []
            for _ in range(64):
                x = f(x)
                y = f(f(y))
                q = q * abs(x - y) % n
                xs.append((x, y))
            d = math.gcd(q, n)
            if d == n:                # back off: redo one step at a time
                for x1, y1 in xs:
                    d = math.gcd(abs(x1 - y1), n)
                    if d > 1:
                        break
        if d != n:
            return d


def factorize(n):
    """Prime factorization {p: e} of any n >= 1 (trial division + Pollard's rho)."""
    out = {}
    for p in (2, 3, 5, 7, 11, 13):
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            out[m] = out.get(m, 0) + 1
            continue
        d = pollard_rho(m)
        stack += [d, m // d]
    return dict(sorted(out.items()))


def divisors(n):
    divs = [1]
    for p, e in factorize(n).items():
        divs = [d * p ** k for d in divs for k in range(e + 1)]
    return sorted(divs)


def phi(n):
    result = n
    for p in factorize(n):
        result -= result // p
    return result


class Binomial:
    """nCr, nPr modulo a prime with precomputed factorials up to `limit`."""

    def __init__(self, limit, mod=MOD):
        self.mod = mod
        self.fact = [1] * (limit + 1)
        for i in range(1, limit + 1):
            self.fact[i] = self.fact[i - 1] * i % mod
        self.inv = [1] * (limit + 1)
        self.inv[limit] = pow(self.fact[limit], mod - 2, mod)
        for i in range(limit, 0, -1):
            self.inv[i - 1] = self.inv[i] * i % mod

    def C(self, n, r):
        if r < 0 or r > n or n < 0:
            return 0
        return self.fact[n] * self.inv[r] % self.mod * self.inv[n - r] % self.mod

    def P(self, n, r):
        if r < 0 or r > n:
            return 0
        return self.fact[n] * self.inv[n - r] % self.mod

    def catalan(self, n):
        return self.C(2 * n, n) * pow(n + 1, self.mod - 2, self.mod) % self.mod


def lucas(n, r, p):
    """C(n, r) mod small prime p for huge n."""
    res = 1
    while n or r:
        ni, ri = n % p, r % p
        if ri > ni:
            return 0
        res = res * math.comb(ni, ri) % p
        n //= p
        r //= p
    return res


def mat_mul(a, b, mod=None):
    n, m, k = len(a), len(b), len(b[0])
    out = [[0] * k for _ in range(n)]
    for i in range(n):
        ai, oi = a[i], out[i]
        for t in range(m):
            x = ai[t]
            if x:
                bt = b[t]
                for j in range(k):
                    oi[j] += x * bt[j]
        if mod:
            out[i] = [v % mod for v in oi]
    return out


def mat_pow(mat, e, mod=None):
    """Square matrix to the power e by repeated squaring (optionally modulo mod), O(k^3 log e)."""
    n = len(mat)
    res = [[int(i == j) for j in range(n)] for i in range(n)]
    while e:
        if e & 1:
            res = mat_mul(res, mat, mod)
        mat = mat_mul(mat, mat, mod)
        e >>= 1
    return res


def fibonacci(n, mod=None):
    return mat_pow([[1, 1], [1, 0]], n, mod)[0][1]


def ntt(a, invert=False, mod=MOD, root=3):
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        w = pow(root, (mod - 1) // length, mod)
        if invert:
            w = pow(w, mod - 2, mod)
        half = length // 2
        ws = [1] * half
        for k in range(1, half):
            ws[k] = ws[k - 1] * w % mod
        for i in range(0, n, length):
            for k in range(half):
                u, v = a[i + k], a[i + k + half] * ws[k] % mod
                a[i + k] = (u + v) % mod
                a[i + k + half] = (u - v) % mod
        length <<= 1
    if invert:
        inv_n = pow(n, mod - 2, mod)
        for i in range(n):
            a[i] = a[i] * inv_n % mod
    return a


def convolve(a, b, mod=MOD):
    """Polynomial product modulo 998244353 via NTT (naive for tiny inputs)."""
    if not a or not b:
        return []
    if min(len(a), len(b)) <= 32:
        out = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                out[i + j] = (out[i + j] + x * y) % mod
        return out
    size = 1
    while size < len(a) + len(b) - 1:
        size <<= 1
    fa = [x % mod for x in a] + [0] * (size - len(a))
    fb = [x % mod for x in b] + [0] * (size - len(b))
    ntt(fa, mod=mod)
    ntt(fb, mod=mod)
    for i in range(size):
        fa[i] = fa[i] * fb[i] % mod
    ntt(fa, invert=True, mod=mod)
    return fa[:len(a) + len(b) - 1]


def discrete_log(a, b, m):
    """Smallest x >= 0 with a^x = b (mod m), or None (baby-step giant-step, gcd-safe)."""
    a %= m
    b %= m
    if m == 1:
        return 0
    k, add = 1, 0
    while True:                    # strip common factors so a becomes invertible
        g = math.gcd(a, m)
        if g == 1:
            break
        if b == k:
            return add
        if b % g:
            return None
        b //= g
        m //= g
        k = k * (a // g) % m
        add += 1
    if k == b:                     # covers x = add (including x = 0 when b == 1)
        return add
    n = math.isqrt(m) + 1
    table = {}
    cur = b
    for j in range(n):
        table[cur] = j
        cur = cur * a % m
    an = pow(a, n, m)
    cur = k
    for i in range(1, n + 1):
        cur = cur * an % m
        if cur in table:
            return i * n - table[cur] + add
    return None


def primitive_root(p):
    """Smallest primitive root modulo a prime p."""
    if p == 2:
        return 1
    fs = list(factorize(p - 1))
    for g in range(2, p):
        if all(pow(g, (p - 1) // f, p) != 1 for f in fs):
            return g
    raise ValueError("no primitive root")
