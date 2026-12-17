"""Cost-bounded SAT completion for 3x3 GF(2) matrix multiplication (rank 23, XOR budget).

Freeze all but k of the 23 products of a known 55-XOR scheme (rows55.json: (A_t, B_t, C_t) masks).
The free products get unknown linear forms A_t, B_t (9 bits each) and output column C_t (9 bits).
Constraints:
  - Brent equations: for every (x, y, o) over 9 x 9 x 9:  sum_t A_t[x] B_t[y] C_t[o] = T[x, y, o].
  - Three SLP budgets (XOR gates): the 23 L-forms A_t over 9 inputs (cL gates), the 23 R-forms B_t over
    9 inputs (cR gates), and the 9 output combinations C_o over 23 products (cO gates).
    cL + cR + cO = 54 is the target; the seed's split is 13 + 14 + 28 = 55.
Any model is a scheme with exactly cL + cR + cO XORs in its three stages, so SAT at 54 is a 54-XOR scheme.

Usage:
  python3 -I cost_sat.py control           # positive control: free k=2 products, budgets 13,14,28 must be SAT
  python3 -I cost_sat.py run K SEED        # free K products chosen with SEED, try every split of 54 with CS_LO<=cL,cR<=CS_HI (default 12..14)
  python3 -I cost_sat.py one K SEED cL cR cO
Solver: ./kissat (copied next to this file). Output lines go to stdout; any SAT scheme is written to found/.
Made by SLIME
"""
import json, os, random, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = json.load(open(os.path.join(HERE, 'rows55.json')))  # 23 rows (A, B, C) masks
NIN_L = 9


def T(q):  # output index permutation used by xorcount.py
    return 3 * (q % 3) + q // 3


# Brent tensor: output o = T(3i+j) carries sum_k a[3i+k] b[3k+j]
TENS = {}
for i in range(3):
    for j in range(3):
        for k in range(3):
            TENS[(3 * i + k, 3 * k + j, T(3 * i + j))] = TENS.get((3 * i + k, 3 * k + j, T(3 * i + j)), 0) ^ 1


class CNF:
    def __init__(self):
        self.n = 0
        self.cl = []
        self.TRUE = self.new()
        self.cl.append([self.TRUE])

    def new(self):
        self.n += 1
        return self.n

    def add(self, c):
        self.cl.append(c)

    def const(self, b):
        return self.TRUE if b else -self.TRUE

    def xor2(self, p, q):
        m = self.new()
        self.add([-m, p, q]); self.add([-m, -p, -q]); self.add([m, -p, q]); self.add([m, p, -q])
        return m

    def and3(self, a, b, c):
        z = self.new()
        self.add([-z, a]); self.add([-z, b]); self.add([-z, c]); self.add([z, -a, -b, -c])
        return z

    def write(self, path):
        with open(path, 'w') as f:
            f.write('p cnf %d %d\n' % (self.n, len(self.cl)))
            for c in self.cl:
                f.write(' '.join(map(str, c)) + ' 0\n')


def slp(cnf, nin, targets, c):
    """Add an SLP with c XOR gates over nin inputs computing every target mask (list of literals).
    Returns (gate_sel, tgt_sel, N) so a model can be read back."""
    N = nin + c
    masks = [[cnf.const(b == g) for b in range(nin)] for g in range(nin)]
    gate_sel = {}
    for g in range(nin, N):
        m = [cnf.new() for _ in range(nin)]
        masks.append(m)
        sels = []
        for i in range(g):
            for j in range(i + 1, g):
                s = cnf.new()
                sels.append(s)
                gate_sel[(g, i, j)] = s
                for b in range(nin):
                    p, q, mb = masks[i][b], masks[j][b], m[b]
                    cnf.add([-s, -mb, p, q]); cnf.add([-s, -mb, -p, -q])
                    cnf.add([-s, mb, -p, q]); cnf.add([-s, mb, p, -q])
        cnf.add(sels)  # at least one pair is chosen for this gate (sound: a real SLP picks exactly one)
    tgt_sel = {}
    for t, tgt in enumerate(targets):
        ts = []
        for g in range(N):
            s = cnf.new()
            ts.append(s)
            tgt_sel[(t, g)] = s
            for b in range(nin):
                cnf.add([-s, -masks[g][b], tgt[b]]); cnf.add([-s, masks[g][b], -tgt[b]])
        cnf.add(ts)
    return gate_sel, tgt_sel, N


def build(free, cL, cR, cO):
    cnf = CNF()
    # literals for A_t, B_t, C_t bits: fixed products are constants, free ones are variables
    Al, Bl, Cl = [], [], []
    for t, (a, b, c) in enumerate(ROWS):
        if t in free:
            Al.append([cnf.new() for _ in range(9)])
            Bl.append([cnf.new() for _ in range(9)])
            Cl.append([cnf.new() for _ in range(9)])
        else:
            Al.append([cnf.const(a >> x & 1) for x in range(9)])
            Bl.append([cnf.const(b >> y & 1) for y in range(9)])
            Cl.append([cnf.const(c >> o & 1) for o in range(9)])
    # Brent equations
    for x in range(9):
        for y in range(9):
            for o in range(9):
                c0 = 0
                zs = []
                for t in range(23):
                    if t in free:
                        zs.append(cnf.and3(Al[t][x], Bl[t][y], Cl[t][o]))
                    else:
                        c0 ^= (ROWS[t][0] >> x & 1) & (ROWS[t][1] >> y & 1) & (ROWS[t][2] >> o & 1)
                want = TENS.get((x, y, o), 0) ^ c0
                if not zs:
                    if want:
                        cnf.add([])  # contradiction
                    continue
                acc = zs[0]
                for z in zs[1:]:
                    acc = cnf.xor2(acc, z)
                cnf.add([acc] if want else [-acc])
    sL = slp(cnf, 9, [Al[t] for t in range(23)], cL)
    sR = slp(cnf, 9, [Bl[t] for t in range(23)], cR)
    sO = slp(cnf, 23, [[Cl[t][o] for t in range(23)] for o in range(9)], cO)
    return cnf, Al, Bl, Cl, (sL, sR, sO)


def solve(cnf, timeout):
    # Child process + hard kill: pysat's in-process interrupt did not stop CaDiCaL (run 50059884068, 13:14).
    # The child solves one DIMACS file; the parent kills it at `timeout` seconds.
    import subprocess, tempfile, json as _j
    fd, path = tempfile.mkstemp(suffix='.cnf')
    os.close(fd)
    cnf.write(path)
    code = ("import json,sys\n"
            "from pysat.formula import CNF\n"
            "from pysat.solvers import Cadical153\n"
            "f = CNF(from_file=sys.argv[1])\n"
            "s = Cadical153(bootstrap_with=f.clauses)\n"
            "r = s.solve()\n"
            "if not r:\n"
            "    print('UNSAT', flush=True)\n"
            "else:\n"
            "    print('SAT', flush=True)\n"
            "    print(json.dumps(s.get_model()), flush=True)\n")
    try:
        p = subprocess.run([sys.executable, '-c', code, path], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.unlink(path)
        return 'TIMEOUT', None
    os.unlink(path)
    out = p.stdout.strip().split('\n')
    if not out or out[0] not in ('SAT', 'UNSAT'):
        return 'ERROR', (p.stderr or '')[-400:]
    if out[0] == 'UNSAT':
        return 'UNSAT', None
    val = {}
    for v in _j.loads(out[1]):
        val[abs(v)] = v > 0
    return 'SAT', val


def lit_val(l, val):
    return val.get(abs(l), False) == (l > 0)


def extract(Al, Bl, Cl, val):
    """Read A, B, C masks for every product from the model and check the Brent equations in Python."""
    def mask(lits):
        return sum(1 << i for i, l in enumerate(lits) if lit_val(l, val))
    prods = [(mask(Al[t]), mask(Bl[t]), mask(Cl[t])) for t in range(23)]
    for x in range(9):
        for y in range(9):
            for o in range(9):
                s = 0
                for a, b, c in prods:
                    s ^= (a >> x & 1) & (b >> y & 1) & (c >> o & 1)
                if s != TENS.get((x, y, o), 0):
                    return None
    return prods


def try_split(free, cL, cR, cO, timeout):
    t0 = time.time()
    cnf, Al, Bl, Cl, sls = build(free, cL, cR, cO)
    res, val = solve(cnf, timeout)
    dt = time.time() - t0
    prods = extract(Al, Bl, Cl, val) if res == 'SAT' and val is not None else None
    if res == 'SAT' and prods is None:
        res = 'BADMODEL'
    if res == 'SAT':
        os.makedirs(os.path.join(HERE, 'found'), exist_ok=True)
        with open(os.path.join(HERE, 'found', 'scheme_%d_%d_%d_%s.json' % (cL, cR, cO, '-'.join(map(str, sorted(free))))), 'w') as f:
            json.dump({'budgets': [cL, cR, cO], 'products': prods}, f)
    line = 'free=%s split=%d,%d,%d result=%s vars=%d clauses=%d time=%.1f' % (
        sorted(free), cL, cR, cO, res, cnf.n, len(cnf.cl), dt)
    print(line, flush=True)
    return res


def pick_free(k, seed):
    rnd = random.Random(seed)
    return set(rnd.sample(range(23), k))


if __name__ == '__main__':
    mode = sys.argv[1]
    timeout = float(os.environ.get('CS_TIMEOUT', '3600'))
    if mode == 'control':
        try_split({0, 5}, 13, 14, 28, timeout)
    elif mode == 'one':
        k, seed = int(sys.argv[2]), int(sys.argv[3])
        try_split(pick_free(k, seed), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), timeout)
    elif mode == 'run':
        k, seed = int(sys.argv[2]), int(sys.argv[3])
        free = pick_free(k, seed)
        lo, hi = int(os.environ.get('CS_LO', '12')), int(os.environ.get('CS_HI', '14'))
        for cL in range(lo, hi + 1):
            for cR in range(lo, hi + 1):
                cO = 54 - cL - cR
                if cO < 9:
                    continue
                try_split(free, cL, cR, cO, timeout)
