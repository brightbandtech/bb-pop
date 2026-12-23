"""The channel dictionary (channels.yaml): units, meaning and NNJA-AI source of every store array and model channel.

attrs(product, name)  -> {"units", "long_name", "nnja"?, "transform"?} for one array (zarr / xarray attributes)
store_attrs(product)  -> product-level attributes (NNJA source, transform, note)
rule(product, name, kind) -> (the matching entry, its regex match) or None
public()              -> the dictionary as shipped
"""

from __future__ import annotations

import copy
import functools
import re
from pathlib import Path

import yaml

PATH = Path(__file__).with_name("channels.yaml")
INTERNAL = ("training_names",)  # never shipped; removed here too in case a copy carries it


@functools.cache
def load() -> dict:
    with open(PATH) as f:
        return yaml.safe_load(f)


def public() -> dict:
    d = copy.deepcopy(load())
    for k in INTERNAL:
        d.pop(k, None)
    return d


def has_product(product: str) -> bool:
    return product in load()["products"]


def rule(product: str, name: str, kind: str = "array") -> tuple[dict, re.Match] | None:
    """The rule for `name` of `product`; kind: values, meta or array (any store array)."""
    d = load()
    p = d["products"][product]
    groups = {
        "values": [p.get("values", [])],
        "meta": [p.get("meta", []), d["common"]["meta"]],
        "array": [d["common"]["arrays"], p.get("values", []), p.get("meta", []), d["common"]["meta"]],
    }[kind]
    for rules in groups:
        for r in rules:
            m = re.fullmatch(r["match"], name)
            if m:
                return r, m
    return None


def _fill(text: str, m: re.Match) -> str:
    def sub(g):
        k, fmt = int(g.group(1)), g.group(2)
        v = m.group(k)
        return f"{int(v) / 10:g}" if fmt == "km" else v

    return re.sub(r"\{(\d)(?::(\w+))?\}", sub, text)


def attrs(product: str, name: str) -> dict:
    found = rule(product, name)
    if found is None:
        raise KeyError(f"{product}/{name}: no entry in channels.yaml")
    r, m = found
    out = {"units": r["units"], "long_name": _fill(r["meaning"], m)}
    for k in ("nnja", "transform"):
        if k in r:
            out[k] = _fill(str(r[k]), m)
    return out


def store_attrs(product: str) -> dict:
    p = load()["products"][product]
    out = {"product": product, "conventions": "see channels.yaml"}
    if "nnja" in p:
        out["nnja_source"] = p["nnja"]
    for k in ("transform", "note", "bands", "description"):
        if k in p:
            out[k] = p[k] if isinstance(p[k], str) else yaml.safe_dump(p[k], default_flow_style=True).strip()
    return out
