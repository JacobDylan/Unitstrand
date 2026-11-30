# coding=utf-8
"""
Dimensional-analysis engine: walks a sympy expression tree and propagates
physical units through +, -, *, /, **, sqrt, and the common transcendental
functions. This module has no dependency on any particular dataset, so it
works as-is for any unit_map the app builds from a user's uploaded columns.

A "unit" here is just a dict of {base_symbol: exponent}. Base symbols are
whatever strings the user types (e.g. "m", "N", "kg", "N/m^2") -- there's no
requirement that they be reduced to fundamental SI base units. "N" and "m"
are simply treated as independent bases unless the user spells one out in
terms of the other.
"""
from fractions import Fraction
import re

import sympy as sp
from sympy import Symbol, Number, Add, Mul, Pow


class Unit:
    """Represents a physical unit as a dict of {base_unit_string: exponent}."""

    def __init__(self, bases=None):
        self.bases: dict = {}
        if bases:
            for k, v in bases.items():
                v = Fraction(v)
                if v != 0:
                    self.bases[k] = v

    def __mul__(self, other: "Unit") -> "Unit":
        result = dict(self.bases)
        for k, v in other.bases.items():
            result[k] = result.get(k, Fraction(0)) + v
        return Unit({k: v for k, v in result.items() if v != 0})

    def __truediv__(self, other: "Unit") -> "Unit":
        result = dict(self.bases)
        for k, v in other.bases.items():
            result[k] = result.get(k, Fraction(0)) - v
        return Unit({k: v for k, v in result.items() if v != 0})

    def __pow__(self, exp) -> "Unit":
        exp = Fraction(exp)
        return Unit({k: v * exp for k, v in self.bases.items()})

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Unit):
            return NotImplemented
        return self.bases == other.bases

    def __hash__(self):
        return hash(tuple(sorted(self.bases.items())))

    def is_dimensionless(self) -> bool:
        return len(self.bases) == 0

    def compatible_with(self, other: "Unit") -> bool:
        return self == other

    def __str__(self) -> str:
        if not self.bases:
            return "dimensionless"
        pos = sorted((u, e) for u, e in self.bases.items() if e > 0)
        neg = sorted((u, e) for u, e in self.bases.items() if e < 0)

        def fmt(u, e):
            if e == 1:
                return u
            elif e.denominator == 1:
                return f"{u}^{e.numerator}"
            else:
                return f"{u}^({e})"

        num_str = "·".join(fmt(u, e) for u, e in pos) or "1"
        if neg:
            den_str = "·".join(fmt(u, -e) for u, e in neg)
            return f"{num_str}/{den_str}"
        return num_str

    def __repr__(self) -> str:
        return f"Unit({self})"


DIMENSIONLESS = Unit()


def unit_distance(u1: "Unit", u2: "Unit") -> float:
    """Continuous 'how far apart' measure between two units: sum of absolute exponent
    differences over the union of their base dimensions. 0.0 for identical units,
    growing smoothly as they diverge -- lets the fitness function climb a gradient
    toward correct units instead of facing an all-or-nothing pass/fail cliff."""
    all_bases = set(u1.bases) | set(u2.bases)
    if not all_bases:
        return 0.0
    return sum(abs(float(u1.bases.get(b, 0)) - float(u2.bases.get(b, 0))) for b in all_bases)


class UnitError(Exception):
    pass


class UnitResolver:
    """Walks a sympy expression tree and propagates units. unit_map maps variable
    name -> unit string (e.g. "m", "kg*m/s^2") or directly to a Unit object."""

    def __init__(self, unit_map: dict):
        self.unit_map: dict = {}
        for var, unit in unit_map.items():
            if isinstance(unit, str):
                self.unit_map[var] = self._parse_unit_string(unit)
            else:
                self.unit_map[var] = unit

    def resolve(self, expr) -> Unit:
        """Return the unit of *expr*. Hard-fails (UnitError) on incompatible add/sub."""
        if isinstance(expr, str):
            expr = expr.replace("^", "**")
            sym_expr = sp.sympify(expr)
        else:
            sym_expr = expr
        return self._walk(sym_expr)

    def resolve_graded(self, expr):
        """Like resolve(), but never hard-fails on an incompatible add/subtract. Returns
        (unit, internal_mismatch_cost): 0.0 cost means fully unit-consistent throughout."""
        if isinstance(expr, str):
            expr = expr.replace("^", "**")
            sym_expr = sp.sympify(expr)
        else:
            sym_expr = expr
        return self._walk_graded(sym_expr)

    def _walk(self, expr) -> Unit:
        if isinstance(expr, (Number, int, float)):
            return DIMENSIONLESS
        if isinstance(expr, Symbol):
            name = str(expr)
            if name in self.unit_map:
                return self.unit_map[name]
            raise ValueError(f"Variable '{name}' has no unit mapping. Known: {list(self.unit_map.keys())}")
        if isinstance(expr, Add):
            units = [self._walk(arg) for arg in expr.args]
            ref = units[0]
            for u in units[1:]:
                if not u.compatible_with(ref):
                    raise UnitError(f"Cannot add/subtract incompatible units: '{ref}' and '{u}'")
            return ref
        if isinstance(expr, Mul):
            result = DIMENSIONLESS
            for arg in expr.args:
                result = result * self._walk(arg)
            return result
        if isinstance(expr, Pow):
            base, exp_sym = expr.args
            base_unit = self._walk(base)
            if not self._walk(exp_sym).is_dimensionless():
                raise UnitError("Exponent must be dimensionless.")
            exp_val = self._numeric_value(exp_sym)
            if exp_val is None:
                raise UnitError(f"Cannot handle non-numeric exponent: {exp_sym}")
            return base_unit ** Fraction(exp_val).limit_denominator(1000)

        func_type = type(expr)
        if func_type in (sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan, sp.sinh, sp.cosh, sp.tanh):
            arg_unit = self._walk(expr.args[0])
            if not arg_unit.is_dimensionless():
                raise UnitError(f"{func_type.__name__}() requires dimensionless argument, got '{arg_unit}'")
            return DIMENSIONLESS
        if func_type in (sp.exp,):
            arg_unit = self._walk(expr.args[0])
            if not arg_unit.is_dimensionless():
                raise UnitError(f"exp() requires dimensionless argument, got '{arg_unit}'")
            return DIMENSIONLESS
        if func_type in (sp.log,):
            arg_unit = self._walk(expr.args[0])
            if not arg_unit.is_dimensionless():
                raise UnitError(f"log() requires dimensionless argument, got '{arg_unit}'")
            return DIMENSIONLESS
        if func_type == sp.sqrt:
            return self._walk(expr.args[0]) ** Fraction(1, 2)
        if func_type == sp.Abs:
            return self._walk(expr.args[0])

        if hasattr(expr, 'args') and expr.args:
            try:
                arg_units = [self._walk(a) for a in expr.args]
                if all(u.is_dimensionless() for u in arg_units):
                    return DIMENSIONLESS
            except Exception:
                pass
        raise UnitError(f"Unsupported expression type: {type(expr).__name__} ({expr})")

    def _walk_graded(self, expr):
        if isinstance(expr, (Number, int, float)):
            return DIMENSIONLESS, 0.0
        if isinstance(expr, Symbol):
            name = str(expr)
            if name in self.unit_map:
                return self.unit_map[name], 0.0
            raise ValueError(f"Variable '{name}' has no unit mapping. Known: {list(self.unit_map.keys())}")
        if isinstance(expr, Add):
            results = [self._walk_graded(arg) for arg in expr.args]
            units = [u for u, c in results]
            cost = sum(c for u, c in results)
            ref = units[0]
            cost += sum(unit_distance(ref, u) for u in units[1:])
            return ref, cost
        if isinstance(expr, Mul):
            result = DIMENSIONLESS
            cost = 0.0
            for arg in expr.args:
                u, c = self._walk_graded(arg)
                result = result * u
                cost += c
            return result, cost
        if isinstance(expr, Pow):
            base, exp_sym = expr.args
            base_unit, cost = self._walk_graded(base)
            exp_unit, exp_cost = self._walk_graded(exp_sym)
            cost += exp_cost
            if not exp_unit.is_dimensionless():
                raise UnitError("Exponent must be dimensionless.")
            exp_val = self._numeric_value(exp_sym)
            if exp_val is None:
                raise UnitError(f"Cannot handle non-numeric exponent: {exp_sym}")
            return base_unit ** Fraction(exp_val).limit_denominator(1000), cost

        func_type = type(expr)
        if func_type in (sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan,
                         sp.sinh, sp.cosh, sp.tanh, sp.exp, sp.log):
            arg_unit, cost = self._walk_graded(expr.args[0])
            cost += unit_distance(arg_unit, DIMENSIONLESS)
            return DIMENSIONLESS, cost
        if func_type == sp.sqrt:
            u, cost = self._walk_graded(expr.args[0])
            return u ** Fraction(1, 2), cost
        if func_type == sp.Abs:
            return self._walk_graded(expr.args[0])

        if hasattr(expr, 'args') and expr.args:
            try:
                results = [self._walk_graded(a) for a in expr.args]
                arg_units = [u for u, c in results]
                arg_cost = sum(c for u, c in results)
                if all(u.is_dimensionless() for u in arg_units):
                    return DIMENSIONLESS, arg_cost
            except Exception:
                pass
        raise UnitError(f"Unsupported expression type: {type(expr).__name__} ({expr})")

    @staticmethod
    def _numeric_value(expr):
        try:
            val = float(expr)
            return Fraction(val).limit_denominator(1000)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _parse_unit_string(unit_str: str) -> "Unit":
        if unit_str.strip().lower() in ("", "1", "dimensionless", "-"):
            return DIMENSIONLESS
        s = unit_str.replace("**", "^").replace("·", "*").strip()
        parts = s.split("/", 1)
        numerator_str = parts[0]
        denominator_str = parts[1] if len(parts) > 1 else ""

        def parse_factors(factor_str: str, sign: int) -> dict:
            result: dict = {}
            if not factor_str.strip():
                return result
            tokens = re.split(r"[\*\s]+", factor_str.strip())
            for token in tokens:
                token = token.strip()
                if not token:
                    continue
                m = re.match(r"([A-Za-zΩ°μ]+)\^?\(?(-?\d+(?:/\d+)?)\)?$", token)
                if m:
                    base = m.group(1)
                    exp_str = m.group(2)
                    exp_val = Fraction(exp_str) * sign
                else:
                    base = token
                    exp_val = Fraction(sign)
                result[base] = result.get(base, Fraction(0)) + exp_val
            return result

        bases: dict = {}
        for k, v in parse_factors(numerator_str, 1).items():
            bases[k] = bases.get(k, Fraction(0)) + v
        for k, v in parse_factors(denominator_str, -1).items():
            bases[k] = bases.get(k, Fraction(0)) + v
        return Unit({k: v for k, v in bases.items() if v != 0})


def parse_unit_string(unit_str: str) -> Unit:
    """Public wrapper around UnitResolver._parse_unit_string, for the app's live
    unit-string validation/preview in the UI (so it doesn't need to reach into a
    "private" method)."""
    return UnitResolver._parse_unit_string(unit_str)


def get_units(equation: str, unit_map: dict) -> str:
    """Return the unit of *equation* as a string. Raises UnitError on incompatible units."""
    resolver = UnitResolver(unit_map)
    result = resolver.resolve(equation)
    return str(result)


def get_units_graded(equation: str, unit_map: dict):
    """Like get_units(), but never raises on an incompatible add/subtract. Returns
    (unit_string, internal_mismatch_cost); cost is 0.0 for a fully unit-consistent equation."""
    resolver = UnitResolver(unit_map)
    unit, cost = resolver.resolve_graded(equation)
    return str(unit), cost


def compute_unit_penalty(symb_units, target_unit) -> float:
    """Turn a derived-unit string (or None on total resolution failure) into a smooth
    fitness-penalty multiplier: 1.0 means exactly dimensionally correct, growing above 1.0
    as the derived unit diverges from *target_unit*, capped at 2.0. *target_unit* may be a
    unit string or a Unit object; *symb_units* likewise (or None)."""
    if symb_units is None:
        return 2.0
    correct = UnitResolver._parse_unit_string(target_unit) if isinstance(target_unit, str) else target_unit
    predicted = UnitResolver._parse_unit_string(symb_units) if isinstance(symb_units, str) else symb_units
    all_bases = set(correct.bases.keys()) | set(predicted.bases.keys())
    if not all_bases:
        return 1.0
    total_diff = sum(abs(float(correct.bases.get(b, 0)) - float(predicted.bases.get(b, 0))) for b in all_bases)
    return 1.0 + min(total_diff / (2 * len(all_bases)), 1.0)
