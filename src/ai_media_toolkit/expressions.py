"""Expressions on animated values, like After Effects expressions.

Any number that can be keyframed can instead be driven by a short formula:

    {"expression": "wiggle(2, 15)"}                      shake around the value by up to 15, twice a second
    {"expression": "value + time * 90"}                  spin 90 degrees a second on top of the value
    {"keyframes": [...], "expression": "loop_out('cycle')"}   repeat the keyframed move for ever
    {"expression": "linear(time, 0, 2, 0, 100)"}         go from 0 to 100 over the first two seconds

The formula is ordinary maths. Names you can use:
    time (t), value (the keyframed or plain value at this moment), frame, fps, index, width, height,
    pi, e; and the functions below. `Math.sin` style (from After Effects) is accepted too.
Only maths is allowed: no imports, no attribute access, nothing that reads or writes files.
"""

from __future__ import annotations

import ast
import math
import zlib
from typing import Any, Callable, Optional

import numpy as np

from .core import MediaError

MAX_LEN = 600


# ------------------------------------------------------------------ noise for wiggle

def _hash01(seed: int, i: np.ndarray) -> np.ndarray:
    x = (i.astype(np.int64) * 374761393 + seed * 668265263) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def _noise1(seed: int, x: float) -> float:
    """Smooth value noise in -1..1."""
    i = math.floor(x)
    f = x - i
    a, b = _hash01(seed, np.array([i, i + 1]))
    u = f * f * (3 - 2 * f)
    return float((a + (b - a) * u) * 2 - 1)


# ------------------------------------------------------------------ helpers

def _arr(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return np.array([float(x) for x in v])
    return v


def _out(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return [float(x) for x in v.reshape(-1)]
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, (int, float, np.floating, np.integer)):
        f = float(v)
        if not math.isfinite(f):
            raise MediaError("The expression gave an impossible number (infinite or not a number).")
        return f
    if isinstance(v, str):
        return v
    raise MediaError("An expression must give a number or a list of numbers.")


def _ease(u: float, kind: str) -> float:
    u = min(1.0, max(0.0, u))
    if kind == "in":
        return u * u
    if kind == "out":
        return 1 - (1 - u) * (1 - u)
    return u * u * (3 - 2 * u)


def _remap(kind: str):
    def f(t, a, b=None, c=None, d=None, e=None):
        if c is None:  # linear(t, v1, v2) over 0..1
            tmin, tmax, v1, v2 = 0.0, 1.0, _arr(a), _arr(b)
        else:
            tmin, tmax, v1, v2 = float(a), float(b), _arr(c), _arr(d)
        u = 0.0 if tmax == tmin else (float(t) - tmin) / (tmax - tmin)
        u = _ease(u, kind) if kind != "linear" else min(1.0, max(0.0, u))
        return v1 + (v2 - v1) * u
    return f


class _Ctx:
    def __init__(self, t: float, value: Any, keys: Optional[Callable[[float], Any]], key_times: list[float],
                 seed: int, extra: dict[str, Any]):
        self.t, self.value, self.keys, self.key_times, self.seed, self.extra = t, value, keys, key_times, seed, extra

    def wiggle(self, freq, amp, octaves=1, amp_mult=0.5, t=None):
        t = self.t if t is None else float(t)
        freq, amp = float(freq), _arr(amp)
        octaves = max(1, min(8, int(octaves)))
        base = _arr(self.value) if self.value is not None else 0.0
        n = len(base) if isinstance(base, np.ndarray) else 1
        offs = []
        for c in range(n):
            s, a, f, tot = 0.0, 1.0, freq, 0.0
            for o in range(octaves):
                s += a * _noise1(self.seed * 31 + c * 7919 + o * 104729, t * f)
                tot += a
                a *= float(amp_mult)
                f *= 2
            offs.append(s / tot if tot else 0.0)
        off = np.array(offs) * amp if n > 1 else offs[0] * (float(amp) if not isinstance(amp, np.ndarray) else amp[0])
        return base + off

    def _loop(self, mode: str, after: bool):
        if self.keys is None or len(self.key_times) < 2:
            return _arr(self.value)
        t0, t1 = self.key_times[0], self.key_times[-1]
        span = t1 - t0
        t = self.t
        if span <= 0 or (after and t <= t1) or (not after and t >= t0):
            return _arr(self.keys(t))
        mode = str(mode).lower().replace("-", "_")
        k = (t - t0) / span
        n = math.floor(k)
        frac = (t - t0) - n * span
        if mode in ("cycle", "repeat"):
            return _arr(self.keys(t0 + frac))
        if mode in ("pingpong", "ping_pong", "bounce"):
            return _arr(self.keys(t0 + frac if n % 2 == 0 else t1 - frac))
        if mode in ("offset", "continue_offset"):
            delta = _arr(self.keys(t1)) - _arr(self.keys(t0))
            return _arr(self.keys(t0 + frac)) + delta * n
        if mode in ("continue", "hold"):
            edge = t1 if after else t0
            if mode == "hold":
                return _arr(self.keys(edge))
            h = max(span * 0.01, 1e-3)
            slope = (_arr(self.keys(edge)) - _arr(self.keys(edge - h if after else edge + h))) / h
            return _arr(self.keys(edge)) + slope * abs(t - edge)
        raise MediaError(f"Unknown loop type {mode!r}: use cycle, pingpong, offset, continue or hold.")

    def value_at(self, t):
        if self.keys is None:
            return _arr(self.value)
        return _arr(self.keys(float(t)))

    def random(self, a=None, b=None):
        r = float(_hash01(self.seed * 13 + int(self.extra.get("frame", 0)), np.array([7]))[0])
        if a is None:
            return r
        if b is None:
            return _arr(a) * r
        return _arr(a) + (_arr(b) - _arr(a)) * r


def _functions(ctx: _Ctx) -> dict[str, Callable]:
    def clamp(v, lo, hi):
        return np.clip(_arr(v), lo, hi) if isinstance(_arr(v), np.ndarray) else min(max(v, lo), hi)

    def length(a, b=None):
        a = _arr(a)
        if b is not None:
            a = a - _arr(b)
        return float(np.linalg.norm(a))

    return {
        "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos,
        "atan": math.atan, "atan2": math.atan2, "sqrt": math.sqrt, "exp": math.exp, "log": math.log,
        "pow": lambda a, b: float(a) ** float(b), "abs": lambda v: np.abs(_arr(v)) if isinstance(_arr(v), np.ndarray) else abs(v),
        "floor": math.floor, "ceil": math.ceil, "round": round, "min": min, "max": max, "clamp": clamp,
        "sign": lambda v: math.copysign(1.0, v) if v else 0.0, "length": length,
        "degrees": math.degrees, "radians": math.radians,
        "linear": _remap("linear"), "ease": _remap("ease"), "ease_in": _remap("in"), "ease_out": _remap("out"),
        "wiggle": ctx.wiggle, "noise": lambda x: _noise1(ctx.seed, float(x)),
        "random": ctx.random, "value_at": ctx.value_at,
        "loop_out": lambda mode="cycle": ctx._loop(mode, True), "loop_in": lambda mode="cycle": ctx._loop(mode, False),
        "posterize": lambda t, fps: math.floor(float(t) * float(fps)) / float(fps),
        "smoothstep": lambda a, b, x: _ease((float(x) - a) / (b - a) if b != a else 1.0, "smooth"),
    }


_CAMEL = {"loopOut": "loop_out", "loopIn": "loop_in", "easeIn": "ease_in", "easeOut": "ease_out",
          "valueAtTime": "value_at", "posterizeTime": "posterize", "radiansToDegrees": "degrees",
          "degreesToRadians": "radians", "thisComp.width": "width", "thisComp.height": "height",
          "thisLayer.index": "index"}


def _prepare(src: str) -> str:
    if not isinstance(src, str) or not src.strip():
        raise MediaError("An expression must be a formula written as text, like \"wiggle(2, 10)\".")
    if len(src) > MAX_LEN:
        raise MediaError(f"Expressions are limited to {MAX_LEN} characters.")
    s = src.strip().rstrip(";")
    for a, b in _CAMEL.items():
        s = s.replace(a, b)
    s = s.replace("Math.PI", "pi").replace("Math.E", "e").replace("Math.", "")
    s = s.replace("&&", " and ").replace("||", " or ").replace("===", "==").replace("!==", "!=")
    s = s.replace("true", "True").replace("false", "False")
    if "!" in s.replace("!=", ""):
        s = s.replace("!", " not ").replace(" not =", "!=")
    return s


_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.Name,
            ast.Load, ast.Constant, ast.List, ast.Tuple, ast.Subscript, ast.Index if hasattr(ast, "Index") else ast.Load,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not,
            ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.keyword)


class _ToFloat(ast.NodeTransformer):
    def visit_Constant(self, node):  # whole numbers become floats so 9**9**9 can't run for ever
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return ast.copy_location(ast.Constant(float(node.value)), node)
        return node


_CACHE: dict[str, Any] = {}


def compile_expr(src: str):
    if src in _CACHE:
        return _CACHE[src]
    s = _prepare(src)
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        raise MediaError(f"The expression {src!r} isn't valid maths. Example: \"value + wiggle(2, 10)\".") from None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise MediaError(f"The expression {src!r} uses something that isn't allowed "
                             f"({type(node).__name__}); only maths and the listed functions work.")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            raise MediaError(f"In {src!r}, only the listed functions can be called.")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 40:
            raise MediaError("Text in an expression is limited to short words like 'cycle'.")
    tree = ast.fix_missing_locations(_ToFloat().visit(tree))
    code = compile(tree, "<expression>", "eval")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    _CACHE[src] = (code, names)
    return code, names


def evaluate(src: str, t: float, value: Any = None, *, keys: Optional[Callable[[float], Any]] = None,
             key_times: Optional[list[float]] = None, extra: Optional[dict[str, Any]] = None) -> Any:
    code, names = compile_expr(src)
    extra = dict(extra or {})
    fps = float(extra.get("fps", 30) or 30)
    extra.setdefault("frame", int(math.floor(t * fps + 1e-6)))
    seed = int(extra.pop("seed", 0)) ^ (zlib.crc32(src.encode()) & 0xFFFF)
    ctx = _Ctx(float(t), value, keys, sorted(key_times or []), seed, extra)
    env: dict[str, Any] = {"time": float(t), "t": float(t), "value": _arr(value) if value is not None else 0.0,
                           "pi": math.pi, "e": math.e, "fps": fps, "index": 1, "width": 1920.0, "height": 1080.0,
                           "True": True, "False": False}
    env.update({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in extra.items()})
    env.update(_functions(ctx))
    unknown = names - set(env)
    if unknown:
        raise MediaError(f"The expression {src!r} uses {', '.join(sorted(unknown))}, which isn't known. Names: time, "
                         "value, frame, fps, index, width, height and the functions wiggle, loop_out, loop_in, "
                         "linear, ease, ease_in, ease_out, value_at, random, noise, clamp, sin, cos and other maths.")
    try:
        res = eval(code, {"__builtins__": {}}, env)  # noqa: S307 - tree checked above: maths only
    except MediaError:
        raise
    except (OverflowError, ZeroDivisionError, ValueError, TypeError, IndexError) as exc:
        raise MediaError(f"The expression {src!r} failed at {t:.2f} s: {exc}.") from None
    return _out(res)


def is_expr(v: Any) -> bool:
    return isinstance(v, dict) and "expression" in v and set(v) <= {"expression", "keyframes", "value", "seed"}


__all__ = ["evaluate", "compile_expr", "is_expr"]
