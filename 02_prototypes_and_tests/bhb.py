#!/usr/bin/env python3
"""
bhb.py - BHB (Black Hole Binary) prototype.

A tiny virtual machine whose instructions ARE BH 2-byte nodes, plus:
  - a compiler from plain readable text to nodes
  - a safety checker that runs BEFORE a program is allowed to run
  - a disassembler (nodes back to readable text)
  - tests: edge cases, program size, and random bit flips

NODE LAYOUT (same as BH core)
  STACK   0 | A (5 bits) | B (5 bits) | C (5 bits)    A = opcode, B and C = small operands
  BUBBLE  1 | 15-bit value                            in BHB: push this number (0-32767)

  Opcode slot A: 0 = empty (NOP) and 31 = escape (extended opcodes, not built yet),
  so 30 opcodes fit in one page.

Run: python3 bhb.py
"""
import gzip
import marshal
import random
import re

MAX_STACK, N_LOCALS, BUDGET = 32, 32, 1000      # stack depth, variables, instructions per tick

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def stack(a, b=0, c=0):
    assert 0 <= a < 32 and 0 <= b < 32 and 0 <= c < 32
    return (a << 10) | (b << 5) | c

def bubble(v):
    assert 0 <= v < 32768
    return 0x8000 | v

def fields(n):
    return n >> 15, (n >> 10) & 31, (n >> 5) & 31, n & 31

def bc10(b, c):                 # B and C together = one 10-bit number
    return (b << 5) | c

def signed10(v):                # 10-bit two's complement: -512 .. +511
    return v - 1024 if v >= 512 else v

# ---------------------------------------------------------------------------
# Instruction set (slot A)
# ---------------------------------------------------------------------------
#        code  name      pops pushes  what it does
ISA = [
    (0,  "NOP",      0, 0, "do nothing (an all-zero node)"),
    (1,  "TILDE",    0, 0, "batch: B = count; next node = the op to repeat; then B data nodes (3 values each)"),
    (2,  "PUSH",     0, 1, "push B:C as a number 0-1023"),
    (3,  "GET",      0, 1, "push variable B"),
    (4,  "SET",      1, 0, "pop into variable B"),
    (5,  "ADD",      2, 1, "a + b"),
    (6,  "SUB",      2, 1, "a - b"),
    (7,  "MUL",      2, 1, "a * b"),
    (8,  "DIV",      2, 1, "a / b (whole number; divide by 0 = fault)"),
    (9,  "MOD",      2, 1, "a % b (divide by 0 = fault)"),
    (10, "CMP",      2, 1, "compare, C = test: 0 ==, 1 !=, 2 <, 3 <=, 4 >, 5 >= ; pushes 1 or 0"),
    (11, "NOT",      1, 1, "1 if zero, else 0"),
    (12, "JMP",      0, 0, "jump by B:C nodes (-512..+511, counted from the next node)"),
    (13, "JZ",       1, 0, "pop; if zero, jump like JMP"),
    (14, "CALL",     0, 0, "reserved (functions: next step)"),
    (15, "RET",      0, 0, "reserved (functions: next step)"),
    (16, "DUP",      1, 2, "copy top"),
    (17, "DROP",     1, 0, "throw away top"),
    (18, "SWAP",     2, 2, "swap top two"),
    (19, "READ",     0, 1, "push sensor channel B:C (0-1023)"),
    (20, "SEND",     1, 0, "pop and send to downlink channel B:C"),
    (21, "DRAW",     None, 0, "draw shape B on plane C (0-7); pops the shape's numbers"),
    (22, "SHOWNUM",  3, 0, "pop x, y, value; draw the value as digits on plane C"),
    (23, "BEEP",     0, 0, "sound tone C"),
    (24, "WAIT",     0, 0, "stop until C ticks (frames) from now"),
    (25, "HALT",     0, 0, "stop the program"),
    (26, "ADDI",     1, 1, "add B:C as a signed number (-512..+511)"),
    (27, "NEG",      1, 1, "-a"),
    (28, "AND",      2, 1, "1 if both are non-zero"),
    (29, "OR",       2, 1, "1 if either is non-zero"),
    (30, "-",        0, 0, "spare"),
    (31, "ESC",      0, 0, "escape: extended opcode page (not built yet)"),
]
OP = {name: code for code, name, *_ in ISA}
NAME = {code: name for code, name, *_ in ISA}
EFFECT = {code: (p, q) for code, _, p, q, _ in ISA}
RESERVED = {14, 15, 30, 31}
SHAPES = {"dot": (1, 3), "box": (2, 5), "ring": (3, 4), "line": (4, 5)}   # name: (shape number, numbers popped)
SHAPE_POPS = {num: pops for num, pops in SHAPES.values()}
TESTS = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}

def effect(node):
    """(pops, pushes) of one ordinary instruction, or None if it is not valid."""
    s, a, b, c = fields(node)
    if s:
        return (0, 1)                       # BUBBLE = push a number
    if a in RESERVED:
        return None
    if a == OP["DRAW"]:
        if b not in SHAPE_POPS or c > 7:
            return None
        return (SHAPE_POPS[b], 0)
    if a == OP["CMP"] and c > 5:
        return None
    if a in (OP["SHOWNUM"],) and c > 7:
        return None
    return EFFECT[a]

# ---------------------------------------------------------------------------
# Safety checker (runs before a program is accepted)
# ---------------------------------------------------------------------------
class Rejected(Exception):
    pass

def starts_of(prog):
    """Where each instruction starts (a batch is one instruction spanning several nodes)."""
    starts, i = [], 0
    while i < len(prog):
        starts.append(i)
        s, a, b, c = fields(prog[i])
        if not s and a == OP["TILDE"]:
            if b == 0 or i + 1 + b >= len(prog):
                raise Rejected(f"node {i}: batch count {b} runs past the end of the program")
            t = prog[i + 1]
            e = effect(t)
            if fields(t)[0] or e != (3, 0):
                raise Rejected(f"node {i}: a batch can only repeat an op that takes 3 numbers")
            for k in range(b):
                if fields(prog[i + 2 + k])[0]:
                    raise Rejected(f"node {i + 2 + k}: batch data must be a STACK node (3 small numbers)")
            i += 2 + b
        else:
            i += 1
    return starts

def check(prog):
    """Reject anything that could crash or confuse the VM. Returns the maximum stack depth."""
    starts = starts_of(prog)
    sset, n = set(starts), len(prog)
    nxt = {s: (starts[k + 1] if k + 1 < len(starts) else n) for k, s in enumerate(starts)}
    depth_at, work, deepest = {0: 0}, [0], 0
    while work:
        pc = work.pop()
        if pc == n:
            continue
        d = depth_at[pc]
        node = prog[pc]
        s, a, b, c = fields(node)
        if not s and a == OP["TILDE"]:
            pops, pushes = 0, 0                   # pushes 3 then the op pops 3, per data node
            if d + 3 > MAX_STACK:
                raise Rejected(f"node {pc}: stack would overflow")
        else:
            e = effect(node)
            if e is None:
                raise Rejected(f"node {pc}: {NAME.get(a, a)} with these operands is not allowed")
            pops, pushes = e
        if d < pops:
            raise Rejected(f"node {pc}: {NAME[a] if not s else 'BUBBLE'} needs {pops} numbers, stack has {d}")
        d2 = d - pops + pushes
        if d2 > MAX_STACK:
            raise Rejected(f"node {pc}: stack would overflow")
        deepest = max(deepest, d2)
        succ = []
        if not s and a == OP["HALT"]:
            succ = []
        elif not s and a in (OP["JMP"], OP["JZ"]):
            tgt = pc + 1 + signed10(bc10(b, c))
            if tgt != n and tgt not in sset:
                raise Rejected(f"node {pc}: jump to {tgt} is outside the program or into batch data")
            succ = [tgt] if a == OP["JMP"] else [nxt[pc], tgt]
        else:
            succ = [nxt[pc]]
        for t in succ:
            if t in depth_at and depth_at[t] != d2:
                raise Rejected(f"node {t}: stack depth differs between paths ({depth_at[t]} vs {d2})")
            if t not in depth_at:
                depth_at[t] = d2
                work.append(t)
    return deepest

# ---------------------------------------------------------------------------
# The virtual machine
# ---------------------------------------------------------------------------
def wrap32(v):
    return ((v + 2 ** 31) % 2 ** 32) - 2 ** 31

class VM:
    def __init__(self, prog, sensors):
        check(prog)                                # never run an unchecked program
        self.p, self.sensors = prog, sensors
        self.pc, self.st, self.var = 0, [], [0] * N_LOCALS
        self.sleep, self.state, self.fault = 0, "running", None
        self.over_budget = 0

    def tick(self, t):
        """Run one frame. Returns (drawings, beeps, sends)."""
        out = ([], [], [])
        if self.state != "running":
            return out
        if self.sleep:
            self.sleep -= 1
            return None                            # screen keeps last frame
        used = 0
        while used < BUDGET:
            if self.pc >= len(self.p):
                self.state = "done"
                return out
            used += 1
            try:
                if self.step(t, out) == "yield":
                    return out
            except ZeroDivisionError:
                self.state, self.fault = "fault", f"divide by zero at node {self.pc}"
                return out
        self.over_budget += 1                     # endless loop protection: pause until next tick
        return out

    def step(self, t, out):
        st, node = self.st, self.p[self.pc]
        s, a, b, c = fields(node)
        self.pc += 1
        if s:
            st.append(node & 0x7FFF)
            return
        if a == OP["TILDE"]:
            tmpl = self.p[self.pc]
            for k in range(b):
                _, x, y, z = fields(self.p[self.pc + 1 + k])
                st += [x, y, z]
                self.exec_op(tmpl, t, out)
            self.pc += 1 + b
            return
        self.pc -= 1
        r = self.exec_op(node, t, out)
        self.pc += 1
        if r == "jump":
            self.pc += signed10(bc10(b, c))
        return "yield" if a == OP["WAIT"] else None

    def exec_op(self, node, t, out):
        st = self.st
        _, a, b, c = fields(node)
        name = NAME[a]
        if name in ("ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "CMP"):
            y, x = st.pop(), st.pop()
            if name == "ADD": v = x + y
            elif name == "SUB": v = x - y
            elif name == "MUL": v = x * y
            elif name == "DIV": v = int(x / y) if y else 1 // 0
            elif name == "MOD": v = x - y * int(x / y) if y else 1 // 0
            elif name == "AND": v = int(bool(x) and bool(y))
            elif name == "OR": v = int(bool(x) or bool(y))
            else: v = int([x == y, x != y, x < y, x <= y, x > y, x >= y][c])
            st.append(wrap32(v))
        elif name == "PUSH": st.append(bc10(b, c))
        elif name == "GET": st.append(self.var[b])
        elif name == "SET": self.var[b] = st.pop()
        elif name == "NOT": st.append(int(st.pop() == 0))
        elif name == "NEG": st.append(wrap32(-st.pop()))
        elif name == "ADDI": st.append(wrap32(st.pop() + signed10(bc10(b, c))))
        elif name == "DUP": st.append(st[-1])
        elif name == "DROP": st.pop()
        elif name == "SWAP": st[-1], st[-2] = st[-2], st[-1]
        elif name == "READ": st.append(int(self.sensors(bc10(b, c), t)))
        elif name == "SEND": out[2].append((bc10(b, c), st.pop()))
        elif name == "BEEP": out[1].append(c)
        elif name == "JMP": return "jump"
        elif name == "JZ": return "jump" if st.pop() == 0 else None
        elif name == "DRAW":
            k = SHAPE_POPS[b]
            args = st[-k:]
            del st[-k:]
            out[0].append(({v: n for n, (v, _) in SHAPES.items()}[b], c, tuple(args)))
        elif name == "SHOWNUM":
            v, y, x = st.pop(), st.pop(), st.pop()
            out[0].append(("num", c, (x, y, v)))
        elif name == "WAIT": self.sleep = max(0, c - 1)
        elif name == "HALT": self.state = "halted"; self.pc = len(self.p)

# ---------------------------------------------------------------------------
# Compiler: plain text -> nodes
# ---------------------------------------------------------------------------
TOKEN = re.compile(r"\s*(?:(#[^\n]*)|(\d+)|([A-Za-z_]\w*)|(==|!=|<=|>=|[-+*/%<>=(){};]))")

class CompileError(Exception):
    pass

def tokenize(src):
    toks, pos, line = [], 0, 1
    src = src.rstrip()
    while pos < len(src):
        m = TOKEN.match(src, pos)
        if not m:
            raise CompileError(f"line {line}: can't read {src[pos:pos + 10]!r}")
        line += src[pos:m.end()].count("\n")
        pos = m.end()
        if m.group(1):
            continue
        tok = m.group(2) or m.group(3) or m.group(4)
        toks.append((int(tok) if m.group(2) else tok, line))
    return toks

class Compiler:
    def __init__(self, src):
        self.t, self.i, self.code, self.vars, self.n_lab = tokenize(src), 0, [], {}, 0

    # -- token helpers
    def peek(self, k=0):
        return self.t[self.i + k][0] if self.i + k < len(self.t) else None

    def take(self, want=None):
        if self.i >= len(self.t):
            raise CompileError("program ended too early")
        tok, line = self.t[self.i]
        if want is not None and tok != want:
            raise CompileError(f"line {line}: expected {want!r}, got {tok!r}")
        self.i += 1
        return tok

    def number(self, lo, hi, what):
        tok = self.take()
        if not isinstance(tok, int) or not lo <= tok <= hi:
            raise CompileError(f"{what} must be a number {lo}-{hi}, got {tok!r}")
        return tok

    def label(self):
        self.n_lab += 1
        return f"L{self.n_lab}"

    def emit(self, op, b=0, c=0):
        self.code.append(("node", stack(OP[op], b, c)))

    def emit_jump(self, op, lab):
        self.code.append(("jump", OP[op], lab))

    # -- expressions
    def push_const(self, v):
        if 0 <= v <= 1023:
            self.emit("PUSH", v >> 5, v & 31)
        elif 1024 <= v <= 32767:
            self.code.append(("node", bubble(v)))
        elif -32767 <= v < 0:
            self.push_const(-v)
            self.emit("NEG")
        else:
            raise CompileError(f"number {v} is too big for one node (limit 32767)")

    def expr(self):
        self.and_expr()
        while self.peek() == "or":
            self.take(); self.and_expr(); self.emit("OR")

    def and_expr(self):
        self.cmp_expr()
        while self.peek() == "and":
            self.take(); self.cmp_expr(); self.emit("AND")

    def cmp_expr(self):
        self.add_expr()
        if self.peek() in TESTS:
            test = TESTS[self.take()]
            self.add_expr()
            self.emit("CMP", 0, test)

    def add_expr(self):
        self.mul_expr()
        while self.peek() in ("+", "-"):
            op = self.take()
            if isinstance(self.peek(), int) and self.peek() <= 511 and self.peek(1) not in ("*", "/", "%"):
                k = self.take() * (1 if op == "+" else -1)          # small constant: one ADDI node
                v = k & 1023
                self.emit("ADDI", v >> 5, v & 31)
            else:
                self.mul_expr()
                self.emit("ADD" if op == "+" else "SUB")

    def mul_expr(self):
        self.unary()
        while self.peek() in ("*", "/", "%"):
            op = self.take()
            self.unary()
            self.emit({"*": "MUL", "/": "DIV", "%": "MOD"}[op])

    def unary(self):
        tok = self.peek()
        if tok == "not":
            self.take(); self.unary(); self.emit("NOT")
        elif tok == "-":
            self.take()
            if isinstance(self.peek(), int):
                self.push_const(-self.take())
            else:
                self.unary(); self.emit("NEG")
        elif tok == "(":
            self.take(); self.expr(); self.take(")")
        elif tok == "read":
            self.take()
            ch = self.number(0, 1023, "sensor channel")
            self.emit("READ", ch >> 5, ch & 31)
        elif isinstance(tok, int):
            self.push_const(self.take())
        elif isinstance(tok, str) and re.match(r"[A-Za-z_]", tok):
            name = self.take()
            if name not in self.vars:
                raise CompileError(f"variable {name!r} used before it was set")
            self.emit("GET", self.vars[name])
        else:
            raise CompileError(f"unexpected {tok!r}")

    # -- statements
    def block(self):
        self.take("{")
        while self.peek() != "}":
            self.statement()
        self.take("}")

    def plane(self):
        if self.peek() == "plane":
            self.take()
            return self.number(0, 7, "plane")
        return 0

    def statement(self):
        tok = self.take()
        if tok == "if":
            self.expr()
            l_else, l_end = self.label(), self.label()
            self.emit_jump("JZ", l_else)
            self.block()
            if self.peek() == "else":
                self.take()
                self.emit_jump("JMP", l_end)
                self.code.append(("label", l_else))
                self.block()
                self.code.append(("label", l_end))
            else:
                self.code.append(("label", l_else))
        elif tok == "while":
            top, end = self.label(), self.label()
            self.code.append(("label", top))
            self.expr()
            self.emit_jump("JZ", end)
            self.block()
            self.emit_jump("JMP", top)
            self.code.append(("label", end))
        elif tok == "loop":
            top = self.label()
            self.code.append(("label", top))
            self.block()
            self.emit_jump("JMP", top)
        elif tok == "wait":
            self.emit("WAIT", 0, self.number(1, 31, "wait"))
        elif tok == "beep":
            self.emit("BEEP", 0, self.number(0, 31, "tone"))
        elif tok == "halt":
            self.emit("HALT")
        elif tok == "send":
            ch = self.number(0, 1023, "channel")
            self.expr()
            self.emit("SEND", ch >> 5, ch & 31)
        elif tok == "draw":
            shape = self.take()
            if shape not in SHAPES:
                raise CompileError(f"unknown shape {shape!r} (known: {', '.join(SHAPES)})")
            num, pops = SHAPES[shape]
            for _ in range(pops):
                self.unary()
            self.emit("DRAW", num, self.plane())
        elif tok == "shownum":
            for _ in range(3):
                self.unary()
            self.emit("SHOWNUM", 0, self.plane())
        elif tok == "points":                       # batch mode: many dots, 3 small numbers each
            p = self.plane()
            self.take("{")
            triples = []
            while self.peek() != "}":
                triples.append(tuple(self.number(0, 31, "point value") for _ in range(3)))
                if self.peek() == ";":
                    self.take()
            self.take("}")
            for k in range(0, len(triples), 30):
                chunk = triples[k:k + 30]
                self.emit("TILDE", len(chunk), 0)
                self.emit("DRAW", SHAPES["dot"][0], p)
                for x, y, z in chunk:
                    self.code.append(("node", stack(x, y, z)))
        elif isinstance(tok, str) and self.peek() == "=":
            self.take()
            self.expr()
            if tok not in self.vars:
                if len(self.vars) >= N_LOCALS:
                    raise CompileError(f"too many variables (limit {N_LOCALS})")
                self.vars[tok] = len(self.vars)
            self.emit("SET", self.vars[tok])
        else:
            raise CompileError(f"don't know how to start a statement with {tok!r}")

    def compile(self):
        while self.peek() is not None:
            self.statement()
        where, n = {}, 0
        for item in self.code:
            if item[0] == "label":
                where[item[1]] = n
            else:
                n += 1
        prog, n = [], 0
        for item in self.code:
            if item[0] == "label":
                continue
            if item[0] == "node":
                prog.append(item[1])
            else:
                off = where[item[2]] - (n + 1)
                if not -512 <= off <= 511:
                    raise CompileError("jump too far for one node (limit 512 nodes)")
                v = off & 1023
                prog.append(stack(item[1], v >> 5, v & 31))
            n += 1
        check(prog)
        return prog

def compile_bhb(src):
    return Compiler(src).compile()

def disassemble(prog):
    lines, i = [], 0
    while i < len(prog):
        s, a, b, c = fields(prog[i])
        if s:
            txt = f"BUBBLE {prog[i] & 0x7FFF}"
        else:
            name = NAME[a]
            if name in ("PUSH", "READ", "SEND"):
                txt = f"{name} {bc10(b, c)}"
            elif name in ("JMP", "JZ"):
                txt = f"{name} -> {i + 1 + signed10(bc10(b, c))}"
            elif name == "ADDI":
                txt = f"ADDI {signed10(bc10(b, c)):+d}"
            elif name in ("GET", "SET"):
                txt = f"{name} v{b}"
            elif name == "CMP":
                txt = f"CMP {list(TESTS)[c]}"
            elif name == "DRAW":
                txt = f"DRAW {[k for k, (v, _) in SHAPES.items() if v == b][0]} plane {c}"
            elif name in ("SHOWNUM",):
                txt = f"SHOWNUM plane {c}"
            elif name in ("BEEP", "WAIT"):
                txt = f"{name} {c}"
            elif name == "TILDE":
                lines.append(f"{i:4}  {prog[i]:04X}  TILDE batch x{b}")
                s2, a2, b2, c2 = fields(prog[i + 1])
                lines.append(f"{i + 1:4}  {prog[i + 1]:04X}    repeat: DRAW dot plane {c2}")
                for k in range(b):
                    _, x, y, z = fields(prog[i + 2 + k])
                    lines.append(f"{i + 2 + k:4}  {prog[i + 2 + k]:04X}    data {x} {y} {z}")
                i += 2 + b
                continue
            else:
                txt = name
        lines.append(f"{i:4}  {prog[i]:04X}  {txt}")
        i += 1
    return "\n".join(lines)

def to_bytes(prog):
    return b"".join(n.to_bytes(2, "big") for n in prog)

# ---------------------------------------------------------------------------
# Demo + tests
# ---------------------------------------------------------------------------
DEMO = """
# Moon base life-support panel. Sensor 3 = oxygen (tenths of a percent), 4 = CO2 (ppm / 100)
frame = 0
points plane 0 { 2 2 7; 9 4 7; 15 1 6; 22 5 7; 28 3 6; 5 8 5 }   # star map, sent once as a batch
loop {
  o2 = read 3
  co2 = read 4
  draw box 10 20 120 30 1 plane 1
  shownum 14 24 o2 plane 2
  shownum 70 24 co2 plane 2
  if o2 < 195 or co2 > 50 {
    if frame % 2 == 0 { draw box 8 18 124 34 2 plane 3 }   # blink a red frame
    beep 1
  }
  if o2 < 180 { send 9 o2 }                                 # tell mission control
  frame = frame + 1
  wait 1
}
"""

PY_EQUIV = """
def panel(read, draw, shownum, beep, send, wait):
    frame = 0
    for x, y, c in ((2,2,7),(9,4,7),(15,1,6),(22,5,7),(28,3,6),(5,8,5)):
        draw('dot', x, y, c, 0)
    while True:
        o2 = read(3)
        co2 = read(4)
        draw('box', 10, 20, 120, 30, 1, 1)
        shownum(14, 24, o2, 2)
        shownum(70, 24, co2, 2)
        if o2 < 195 or co2 > 50:
            if frame % 2 == 0:
                draw('box', 8, 18, 124, 34, 2, 3)
            beep(1)
        if o2 < 180:
            send(9, o2)
        frame = frame + 1
        wait(1)
"""

def sensors(ch, t):
    if ch == 3:
        return 209 - 4 * t           # oxygen falling: 20.9% -> ...
    if ch == 4:
        return 30 + 3 * t
    return 0

def run(prog, ticks=8, sens=sensors):
    vm = VM(prog, sens)
    frames = [vm.tick(t) for t in range(ticks)]
    return vm, frames

def expect_reject(label, prog):
    try:
        check(prog)
        print(f"  {label:<44} ACCEPTED  <-- problem")
    except Rejected as e:
        print(f"  {label:<44} rejected: {e}")

def main():
    prog = compile_bhb(DEMO)
    print("=== Demo program: life-support panel ===\n")
    print(disassemble(prog))
    print(f"\n{len(prog)} nodes = {len(prog) * 2} bytes; checker OK, max stack depth {check(prog)}\n")

    vm, frames = run(prog)
    for t, f in enumerate(frames):
        if f is None:
            print(f"tick {t}: (sleeping)")
            continue
        draws, beeps, sends = f
        nums = [a[2] for k, p, a in draws if k == "num"]
        print(f"tick {t}: o2 {sensors(3, t) / 10:.1f}%  shapes {len(draws):2}  numbers {nums}  "
              f"beep {beeps}  sent {sends}")

    # --- size comparison
    src = "\n".join(l.split("#")[0].rstrip() for l in DEMO.strip().splitlines() if l.split("#")[0].strip())
    code = compile(PY_EQUIV, "panel", "exec").co_consts[0]
    print("\n=== Program size (what has to be sent up to the device) ===")
    rows = [("BHB nodes", len(prog) * 2),
            ("BHB script as text", len(src.encode())),
            ("BHB script as text, gzip", len(gzip.compress(src.encode(), 9))),
            ("Same logic as Python bytecode (full .pyc body)", len(marshal.dumps(code))),
            ("  Python's instructions only (2-byte wordcode)", len(code.co_code))]
    for label, n in rows:
        print(f"  {label:<48}{n:>6} bytes")

    # --- edge cases
    print("\n=== Edge cases: the checker must reject these before they run ===")
    S = stack
    expect_reject("ADD with an empty stack", [S(OP["ADD"])])
    expect_reject("jump past the end of the program", [S(OP["JMP"], 0, 20), S(OP["NOP"])])
    expect_reject("jump into batch data", [S(OP["JMP"], 0, 2), S(OP["TILDE"], 2), S(OP["DRAW"], 1, 0),
                                           S(1, 2, 3), S(4, 5, 6)])
    expect_reject("batch count longer than the program", [S(OP["TILDE"], 9), S(OP["DRAW"], 1, 0), S(1, 2, 3)])
    expect_reject("batch repeating an op that isn't 3 numbers", [S(OP["TILDE"], 1), S(OP["ADD"]), S(1, 2, 3)])
    expect_reject("loop that grows the stack every turn", [S(OP["PUSH"], 0, 1), S(OP["JMP"], 31, 30)])
    expect_reject("if/else paths leave different stack depths",
                  [S(OP["PUSH"], 0, 1), S(OP["JZ"], 0, 1), S(OP["PUSH"], 0, 5), S(OP["NOP"])])
    expect_reject("reserved opcode (CALL, not built)", [S(OP["CALL"])])
    expect_reject("draw on plane 9 (only 0-7 exist)", [S(OP["PUSH"])] * 3 + [S(OP["DRAW"], 1, 9)])
    expect_reject("stack deeper than 32", [S(OP["PUSH"])] * 33)

    print("\n=== Edge cases at run time ===")
    p = compile_bhb("loop { x = read 5\ny = 100 / x\nshownum 1 1 y\nwait 1 }")
    vm, fr = run(p, 3, lambda ch, t: 2 - t)          # sensor hits 0 on tick 2
    print(f"  divide by zero        -> state '{vm.state}', {vm.fault}; earlier frames still drew "
          f"{[len(f[0]) for f in fr]} shapes")
    p = compile_bhb("n = 0\nloop { n = n + 1 }")      # forgot to wait
    vm, fr = run(p, 5)
    print(f"  endless loop, no wait -> paused at the {BUDGET}-instruction limit on {vm.over_budget} of 5 ticks; "
          f"device stays responsive (n = {vm.var[0]})")
    for bad, why in (("x = 40000", "number too big"), ("y = z + 1", "unknown variable"),
                     ("draw star 1 2 3", "unknown shape")):
        try:
            compile_bhb(bad)
        except CompileError as e:
            print(f"  compile '{bad}' -> error: {e}")

    # --- random single-bit flips
    print("\n=== One random bit flipped in the demo program (2,000 tries) ===")
    rng = random.Random(1)
    _, base = run(prog, 12)
    res = {"rejected by checker": 0, "ran, but did something different": 0, "ran the same": 0}
    for _ in range(2000):
        q = list(prog)
        k = rng.randrange(len(q))
        q[k] ^= 1 << rng.randrange(16)
        try:
            _, fr = run(q, 12)
            res["ran the same" if fr == base else "ran, but did something different"] += 1
        except Rejected:
            res["rejected by checker"] += 1
    for k, v in res.items():
        print(f"  {k:<36}{v / 20:>6.1f}%")
    print("  -> the checker stops crashes, not wrong behavior. Programs still need a CRC or signature.")

if __name__ == "__main__":
    main()
