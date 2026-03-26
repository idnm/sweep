from dataclasses import dataclass
from typing import Iterable, Any, Callable
from itertools import product
import pandas as pd
import inspect
from tqdm import tqdm
from pathlib import Path
import numpy as np
from typing import Optional
import traceback  # NEW


@dataclass
class SweepArgument:
    values: Iterable
    axis: int = 0

def normalize_val(v):
    """Make values comparable across pandas/csv boundaries."""
    if isinstance(v, float):
        return round(v, 10)
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return str(v)  # because tuples in CSV get stringified
    return v

def sweep(
    f: Callable,
    save_dir: str | Path | None = None,
    recompute: bool = False,
    overwrite_existing: bool = False,
    quiet: bool = False,
    **kwargs: Any
) -> pd.DataFrame:
    sig = inspect.signature(f)
    param_names = list(sig.parameters.keys())

    static_kwargs = {}
    sweep_axes = {}

    for k, v in kwargs.items():
        if isinstance(v, SweepArgument):
            sweep_axes.setdefault(v.axis, []).append((k, list(v.values)))
        else:
            static_kwargs[k] = v

    for axis, arglist in sweep_axes.items():
        lengths = [len(values) for _, values in arglist]
        if len(set(lengths)) != 1:
            raise ValueError(f"All SweepArguments for axis {axis} must have the same length")

    axis_to_value_sets = {
        axis: list(zip(*[vals for _, vals in arglist]))
        for axis, arglist in sweep_axes.items()
    }

    all_combinations = list(product(*axis_to_value_sets.values())) if axis_to_value_sets else [()]

    existing_df = None
    used_keys = set()
    input_columns = [k for k in kwargs if not isinstance(kwargs[k], SweepArgument)] + \
                    [k for axis in sorted(sweep_axes) for k, _ in sweep_axes[axis]]

    if save_dir and not overwrite_existing and Path(save_dir).exists():
        existing_df = pd.read_csv(save_dir)
        used_keys = {
            tuple(normalize_val(row[k]) for k in input_columns)
            for _, row in existing_df.iterrows()
        }

    new_records = []

    for combo in tqdm(all_combinations, desc="Sweeping", leave=True, disable=quiet):
        argset = static_kwargs.copy()

        current_desc = []
        for (axis, arglist), values in zip(sweep_axes.items(), combo):
            for (k, _), v in zip(arglist, values):
                argset[k] = v
                current_desc.append(f"{k}={v}")

        input_key = tuple(normalize_val(argset[k]) for k in input_columns)

        if not recompute and input_key in used_keys:
            if not quiet:
                tqdm.write(f"[SKIP] {' | '.join(current_desc)}")
            continue

        if not quiet:
            tqdm.write(f"[RUN]  {' | '.join(current_desc)}")

        call_args = {k: argset[k] for k in param_names if k in argset}

        # NEW: isolate failures so the sweep continues
        try:
            output = f(**call_args)
            if not isinstance(output, dict):
                raise ValueError("Function `f` must return a dictionary")
            record = argset.copy()
            record.update(output)
            record["_ok"] = True
            record["_error"] = ""
            record["_traceback"] = ""
        except Exception as e:
            if not quiet:
                tqdm.write(f"[FAIL] {' | '.join(current_desc)} | {type(e).__name__}: {e}")
            record = argset.copy()
            record["_ok"] = False
            record["_error"] = f"{type(e).__name__}: {e}"
            record["_traceback"] = traceback.format_exc()

        new_records.append(record)

        # Save intermediate results after each function call
        if save_dir:
            sp = Path(save_dir)
            partial_df = pd.DataFrame.from_records(new_records)
            if overwrite_existing or not sp.exists():
                partial_df.to_csv(sp, index=False)
            else:
                full_df = pd.concat([existing_df, partial_df], ignore_index=True) if existing_df is not None else partial_df
                full_df.to_csv(sp, index=False)

    result_df = pd.DataFrame.from_records(new_records)

    if existing_df is not None and not overwrite_existing:
        return pd.concat([existing_df, result_df], ignore_index=True)
    else:
        return result_df
