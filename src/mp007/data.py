
"""Detect the seven handbook issues and clean the historical training file."""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET


def read_settings():
    with Path("params.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def read_inputs(settings):
    paths = settings["paths"]
    return tuple(pd.read_csv(paths[name]) for name in ("train", "later", "holdout"))


def field_result(**fields):
    return {"present": all(value is not None for value in fields.values()), **fields}


def find_unit_mixup(raw):
    # A unit conversion must explain all three scale comparisons for one wing.
    distances = raw.groupby("wing")["distance_km"].agg(["min", "median", "max"])
    for wing, scale in distances.iterrows():
        other_scale = distances.drop(index=wing).median()
        ratios = scale / other_scale
        for factor in (10, 12, 60, 100, 1000):
            if ((ratios >= factor * 0.7) & (ratios <= factor * 1.3)).all():
                return field_result(column="distance_km", group_value=wing, factor=factor)
    return field_result(column=None, group_value=None, factor=None)


def find_sentinel(raw):
    for column in NUMERIC_FEATURES:
        counts = raw[column].value_counts()
        for sentinel in (-9999, -999, -1, 999, 9999):
            if counts.get(sentinel, 0) >= 3:
                return field_result(column=column, value=sentinel, count=int(counts[sentinel]))
    return field_result(column=None, value=None, count=None)


def find_stuck_sensor(raw):
    # Use complete days to avoid including ordinary identical readings on the
    # two boundary dates. Dates with varying readings cannot be part of a run.
    daily = raw.groupby("date", sort=True)
    best = None
    for column in NUMERIC_FEATURES:
        values = daily[column].first().where(daily[column].nunique(dropna=False).eq(1))
        for value, group in groupby(values.items(), key=lambda row: row[1]):
            dates = [date for date, _ in group]
            if pd.notna(value) and len(dates) >= 7 and (best is None or len(dates) > best[0]):
                best = (len(dates), column, dates[0], dates[-1])
    if best is None:
        return field_result(column=None, start_date=None, end_date=None)
    _, column, start, end = best
    return field_result(column=column, start_date=start, end_date=end)


def typo_mask(target):
    unique = np.sort(target.dropna().unique())
    mask = pd.Series(False, index=target.index)
    # An extra zero creates a small upper cluster separated by a large gap.
    for split in np.flatnonzero(unique[1:] > 3 * unique[:-1]) + 1:
        suspicious = target.ge(unique[split])
        corrected = target[suspicious] / 10
        if suspicious.mean() <= 0.10 and corrected.between(unique[0], unique[split - 1]).all():
            return suspicious
    return mask


def audit_data(raw, later, holdout):
    train_only = sorted(set(raw.columns) - set(holdout.columns) - {TARGET})
    leaking = next(
        (column for column in train_only
         if pd.api.types.is_numeric_dtype(raw[column])
         and abs(raw[column].corr(raw[TARGET])) >= 0.98),
        None,
    )
    duplicates = int(raw.duplicated().sum())
    typos = int(typo_mask(raw[TARGET]).sum())
    variants = next(
        (column for column in CATEGORICAL_FEATURES
         if set(raw[column].dropna()) - set(later[column].dropna())),
        None,
    )
    return {
        "leaking_column": field_result(column=leaking),
        "unit_mixup": find_unit_mixup(raw),
        "sentinel_value": find_sentinel(raw),
        "duplicate_rows": field_result(count=duplicates or None),
        "stuck_sensor": find_stuck_sensor(raw),
        "target_typos": field_result(count=typos or None),
        "spelling_variants": field_result(
            column=variants, true_levels=int(later[variants].nunique()) if variants else None
        ),
    }


def clean_training(raw, later, issues):
    clean = raw.drop_duplicates().copy()
    issue = issues["leaking_column"]
    if issue["present"]:
        clean = clean.drop(columns=issue["column"])
    issue = issues["unit_mixup"]
    if issue["present"]:
        column = issue["column"]
        clean[column] = clean[column].astype(float)
        affected = clean["wing"].eq(issue["group_value"])
        clean.loc[affected, column] /= issue["factor"]
    issue = issues["sentinel_value"]
    if issue["present"]:
        column = issue["column"]
        clean[column] = clean[column].replace(issue["value"], np.nan)
    issue = issues["stuck_sensor"]
    if issue["present"]:
        affected = clean["date"].between(issue["start_date"], issue["end_date"])
        clean.loc[affected, issue["column"]] = np.nan
    issue = issues["target_typos"]
    if issue["present"]:
        clean[TARGET] = clean[TARGET].astype(float)
        clean.loc[typo_mask(clean[TARGET]), TARGET] /= 10
    issue = issues["spelling_variants"]
    if issue["present"]:
        column = issue["column"]
        canonical = dict((value.casefold(), value) for value in later[column].dropna().unique())
        # The source uses three-letter, punctuated abbreviations.
        canonical.update({key[:3]: value for key, value in canonical.copy().items()})
        normalized = clean[column].str.strip().str.rstrip(".").str.casefold()
        clean[column] = normalized.map(canonical)
        if clean[column].isna().sum() > normalized.isna().sum():
            raise ValueError(f"Unrecognized spelling in {column}")
    return clean.sort_values("date", kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(yaml.safe_dump(audit_data(*read_inputs(read_settings())), sort_keys=False), end="")
