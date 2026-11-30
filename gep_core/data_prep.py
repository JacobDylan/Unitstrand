# coding=utf-8
"""
Dataset loading, column-name sanitization, and train/val/test dataset construction
(the "DataBundle"). Kept deliberately dependency-light (pandas/numpy/sklearn only) so the
app can call it directly on whatever the user uploads.
"""
import keyword
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Names sympy treats specially even as bare identifiers (I = imaginary unit, E = Euler's
# number, S/N/O/Q = sympy singleton/assumption registries, pi/oo/zoo/nan/im/re/beta/gamma/
# zeta = constants/functions). If a user's column collided with one of these EXACT-CASE
# tokens, sp.sympify(expr_string) would silently parse it as that special object instead of
# a plain Symbol, breaking unit resolution. This is genuinely case-sensitive in sympy (e.g.
# 'q' and 'Pi' are perfectly ordinary Symbols; only the exact tokens below are special), so
# the check below must NOT lowercase before comparing.
_SYMPY_RESERVED = {'I', 'E', 'S', 'N', 'O', 'Q', 'pi', 'oo', 'zoo', 'nan',
                    'im', 're', 'beta', 'gamma', 'zeta'}


def sanitize_symbol_name(name: str, taken: Optional[set] = None) -> str:
    """Turn an arbitrary column name into a valid, unique Python/sympy identifier suitable
    for use as a GEP terminal name. Non-alphanumeric runs become underscores, a leading
    digit gets a 'v_' prefix, empty/blank names become 'col', Python keywords and sympy's
    reserved single-letter/constant names get a trailing underscore, and collisions (either
    with each other after sanitization, or with anything already in *taken*) are resolved by
    appending _2, _3, ... . *taken* is mutated in place to include the returned name, so
    callers can pass the same set across repeated calls to keep a whole batch of columns
    unique."""
    if taken is None:
        taken = set()
    s = str(name).strip()
    s = re.sub(r'\W+', '_', s)
    s = s.strip('_')
    if not s:
        s = 'col'
    if s[0].isdigit():
        s = 'v_' + s
    if keyword.iskeyword(s) or s in _SYMPY_RESERVED:
        s = s + '_'
    base = s
    i = 2
    while s in taken:
        s = f'{base}_{i}'
        i += 1
    taken.add(s)
    return s


def load_dataframe(file_or_path, filename: Optional[str] = None) -> pd.DataFrame:
    """Load a dataset from a path or a file-like object (e.g. Streamlit's UploadedFile).
    Dispatches on file extension -- .csv vs .xlsx/.xls. *filename* overrides the name used to
    detect the extension, needed for file-like objects whose .name may not be reliable."""
    name = filename or getattr(file_or_path, 'name', None) or str(file_or_path)
    ext = os.path.splitext(name)[1].lower()
    if ext in ('.xlsx', '.xls'):
        return pd.read_excel(file_or_path)
    if ext == '.csv':
        return pd.read_csv(file_or_path)
    raise ValueError(f"Unsupported file type '{ext}'. Please upload a .csv or .xlsx/.xls file.")


def _safe_scale(arr: np.ndarray) -> float:
    """Mean-ratio scaling assumes a strictly positive, nonzero train-set mean -- true for the
    original script's physical beam quantities, but not safe for arbitrary uploaded columns
    (e.g. a column that's mean-zero, like a signed offset). Fall back to the train-set std,
    and finally to 1.0, so scaling never divides by (near-)zero."""
    mean = float(np.mean(arr))
    if abs(mean) > 1e-9:
        return mean
    std = float(np.std(arr))
    if std > 1e-9:
        return std
    return 1.0


# Scaling methods available for INPUT columns only (never the target -- see module note
# below build_data_bundle for why the target must stay mean-ratio-only). 'none', 'mean_ratio'
# and 'min_max' are all pure ratios (or the identity) of same-unit quantities (no-op,
# divide-by-scalar, or affine map built from train-set min/max), so they leave the column's
# declared unit meaningful for the dimensional-analysis checker. 'log' is nonlinear --
# ln(length) is not itself a "length" in any unit sense -- so any column using it has its
# declared unit forcibly overridden to '1' (dimensionless) by build_data_bundle, regardless of
# what the user typed for it. 'none' (raw, unscaled) matches 2M2P's default behavior -- useful
# for comparing against it directly, or for columns already in a convenient numeric range.
SCALING_METHODS = ('mean_ratio', 'min_max', 'log', 'none')


def _fit_scaler(train_arr: np.ndarray, method: str, col_name: str):
    """Fit a scaling transform on a TRAIN-only array, returning a callable that applies that
    SAME fitted transform (same divisor/min/max, never refit) to train/val/test arrays alike
    -- this matters because val/test splits must be transformed with train-set statistics,
    not their own, to avoid leaking split-specific information into the model."""
    if method == 'none':
        return lambda x: np.asarray(x, dtype=float)
    if method == 'mean_ratio':
        scale = _safe_scale(train_arr)
        return lambda x: x / scale
    if method == 'min_max':
        lo, hi = float(np.min(train_arr)), float(np.max(train_arr))
        span = hi - lo if hi > lo else 1.0
        return lambda x: (x - lo) / span
    if method == 'log':
        if np.any(train_arr <= 0):
            raise ValueError(
                f"Column '{col_name}': log scaling requires strictly positive values, but the "
                f"training split contains zero or negative values. Pick a different scaling "
                f"method for this column.")

        def _log_transform(x: np.ndarray) -> np.ndarray:
            if np.any(x <= 0):
                raise ValueError(
                    f"Column '{col_name}': log scaling requires strictly positive values, but "
                    f"a value <= 0 was found outside the training split. Pick a different "
                    f"scaling method for this column.")
            return np.log(x)

        return _log_transform
    raise ValueError(f"Unknown scaling method {method!r} for column '{col_name}'. "
                      f"Must be one of {SCALING_METHODS}.")


@dataclass
class DataBundle:
    variable_names: List[str]              # sanitized raw input symbol names
    unit_map: Dict[str, str]                # symbol name -> unit string (inputs only)
    target_unit: str
    target_col: str                         # sanitized target symbol name
    orig_to_symbol: Dict[str, str]          # original column name -> sanitized symbol name
    train_df: pd.DataFrame                  # unscaled, columns renamed to symbol names
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    scaling_methods: Dict[str, str]         # symbol name -> 'mean_ratio' | 'min_max' | 'log' (inputs only)
    Y_scale: float
    S_train_list: List[np.ndarray] = field(default_factory=list)
    S_val_list: List[np.ndarray] = field(default_factory=list)
    S_test_list: List[np.ndarray] = field(default_factory=list)
    Y_train_real: np.ndarray = None
    Y_val_real: np.ndarray = None
    Y_test_real: np.ndarray = None


def build_data_bundle(df: pd.DataFrame, input_cols: List[str], target_col: str,
                       units_by_col: Dict[str, str], target_unit: str,
                       train_frac: float = 0.6, val_frac: float = 0.2, test_frac: float = 0.2,
                       split_seed: int = 0, scaling_by_col: Optional[Dict[str, str]] = None) -> DataBundle:
    """Clean, split, sanitize, and scale an uploaded dataframe into a DataBundle ready for the
    GEP pipeline. *input_cols*/*target_col* are ORIGINAL column names as they appear in *df*;
    *units_by_col* maps those original names -> unit strings (inputs only; target's unit is
    *target_unit*). train_frac/val_frac/test_frac need not be exactly normalized (they're
    renormalized here) but must all be >= 0 with val_frac+test_frac > 0.

    *scaling_by_col* optionally maps those same ORIGINAL input-column names -> one of
    SCALING_METHODS ('mean_ratio' default | 'min_max' | 'log'); columns not present default
    to 'mean_ratio'. This ONLY applies to input columns, never the target -- the target is
    always mean-ratio-scaled (a pure scalar ratio), because run_mass_extinction_gep's
    residual-boosting math (residual_scaled = residual_real / Y_scale, and the reverse
    term_real = term_scaled * Y_scale, with no offset anywhere) and the unit-penalty
    dimensional-consistency check both assume that multiplicative, offset-free round-trip --
    a nonlinear target transform would break both. Input columns have no such constraint
    (S_*_list is never inverse-transformed anywhere), EXCEPT that 'log' is nonlinear, so any
    column using it has its declared *units_by_col* unit forcibly overridden to '1'
    (dimensionless) below, regardless of what was passed in for it."""
    total = train_frac + val_frac + test_frac
    if total <= 0:
        raise ValueError('train_frac + val_frac + test_frac must be > 0')
    train_frac, val_frac, test_frac = train_frac / total, val_frac / total, test_frac / total
    if val_frac + test_frac <= 0:
        raise ValueError('val_frac + test_frac must be > 0 (need held-out data for round '
                          'acceptance and final test reporting)')

    cols = list(dict.fromkeys(list(input_cols) + [target_col]))  # dedup, preserve order
    work = df[cols].copy()
    for c in cols:
        work[c] = pd.to_numeric(work[c], errors='coerce')
    work = work.drop_duplicates().dropna()
    if len(work) < 10:
        raise ValueError(f'Only {len(work)} usable rows remain after cleaning (dropping '
                          f'non-numeric/duplicate/missing rows) -- need at least 10.')

    taken: set = set()
    orig_to_symbol = {c: sanitize_symbol_name(c, taken) for c in cols}
    work = work.rename(columns=orig_to_symbol)

    variable_names = [orig_to_symbol[c] for c in input_cols]
    target_sym = orig_to_symbol[target_col]
    unit_map = {orig_to_symbol[c]: units_by_col[c] for c in input_cols}

    scaling_by_col = scaling_by_col or {}
    scaling_methods = {orig_to_symbol[c]: scaling_by_col.get(c, 'mean_ratio') for c in input_cols}
    for c in input_cols:
        sym = orig_to_symbol[c]
        if scaling_methods[sym] == 'log':
            unit_map[sym] = '1'  # nonlinear transform -- see docstring above.

    train_df, temp_df = train_test_split(work, test_size=(val_frac + test_frac), random_state=split_seed)
    rel_test = test_frac / (val_frac + test_frac)
    val_df, test_df = train_test_split(temp_df, test_size=rel_test, random_state=split_seed)

    input_scalers = {
        c: _fit_scaler(train_df[c].to_numpy(), scaling_methods[c], c) for c in variable_names
    }
    Y_scale = _safe_scale(train_df[target_sym].to_numpy())

    def scaled_list(frame):
        return [input_scalers[c](frame[c].to_numpy()) for c in variable_names]

    bundle = DataBundle(
        variable_names=variable_names,
        unit_map=unit_map,
        target_unit=target_unit,
        target_col=target_sym,
        orig_to_symbol=orig_to_symbol,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        scaling_methods=scaling_methods,
        Y_scale=Y_scale,
        S_train_list=scaled_list(train_df),
        S_val_list=scaled_list(val_df),
        S_test_list=scaled_list(test_df),
        Y_train_real=train_df[target_sym].to_numpy(),
        Y_val_real=val_df[target_sym].to_numpy(),
        Y_test_real=test_df[target_sym].to_numpy(),
    )
    return bundle
