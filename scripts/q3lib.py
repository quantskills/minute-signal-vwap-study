"""Shared loading / IO helpers for LSY04-Q3.

All paths resolve against the study directory (parent of scripts/).
Read-only external data: ../AG成本校准研究/data/
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_IM = os.path.join(ROOT, "data")
DATA_AG = os.path.abspath(os.path.join(ROOT, "..", "AG成本校准研究", "data"))
WORK = os.path.join(ROOT, "_work")

IM_FILES = sorted(glob.glob(os.path.join(DATA_IM, "IM_1m_*.parquet")))
AG_FILES = sorted(glob.glob(os.path.join(DATA_AG, "AG_1m_*.parquet")))

# CFFEX IM day session, bar start stamps (240 bars / day)
IM_SESSION_TIMES = (
    [f"{h:02d}:{m:02d}:00" for h in (9,) for m in range(31, 60)]
    + [f"{h:02d}:{m:02d}:00" for h in (10,) for m in range(0, 60)]
    + [f"11:{m:02d}:00" for m in range(0, 31)]
    + [f"13:{m:02d}:00" for m in range(1, 60)]
    + [f"14:{m:02d}:00" for m in range(0, 60)]
    + ["15:00:00"]
)

# SHFE AG sessions: night 21:01-02:30 belongs to the next trading_date,
# day 09:01-10:15, 10:31-11:30, 13:31-15:00.
AG_SESSION_TIMES = (
    [f"21:{m:02d}:00" for m in range(1, 60)]
    + [f"22:{m:02d}:00" for m in range(0, 60)]
    + [f"23:{m:02d}:00" for m in range(0, 60)]
    + [f"0{m}:{mm:02d}:00" for m in range(1, 10) for mm in range(0, 60)]
    + [f"00:{mm:02d}:00" for mm in range(0, 60)]
    + [f"01:{m:02d}:00" for m in range(0, 60)]
    + [f"02:{m:02d}:00" for m in range(0, 31)]
    + [f"09:{m:02d}:00" for m in range(1, 60)]
    + [f"10:{m:02d}:00" for m in range(0, 16)]
    + [f"10:{m:02d}:00" for m in range(31, 60)]
    + [f"11:{m:02d}:00" for m in range(0, 31)]
    + [f"13:{m:02d}:00" for m in range(31, 60)]
    + [f"14:{m:02d}:00" for m in range(0, 60)]
    + ["15:00:00"]
)

PRICE_COLS = ["open", "high", "low", "close"]


def read_parquets(files, cols=None):
    frames = []
    for f in files:
        frames.append(pd.read_parquet(f, columns=cols))
    df = pd.concat(frames, ignore_index=True)
    return df


def normalise_minute_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Cast the raw PandaData minute frame to a computation-friendly frame."""
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    out["trading_date"] = out["trading_date"].astype(str)
    out["date"] = out["date"].astype(str)
    out["symbol"] = out["symbol"].astype(str)
    for c in PRICE_COLS + ["volume", "amount", "open_interest"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.sort_values(["trading_date", "datetime"]).reset_index(drop=True)
    out["bar_time"] = out["datetime"].dt.strftime("%H:%M:%S")
    return out


def load_im_raw():
    df = normalise_minute_frame(read_parquets(IM_FILES))
    return df


def load_dominant():
    dm = pd.read_parquet(os.path.join(DATA_IM, "dominant.parquet"))
    dm["date"] = dm["date"].astype(str)
    dm["symbol"] = dm["symbol"].astype(str)
    return dm.sort_values("date").reset_index(drop=True)


def build_im_dominant(df_raw: pd.DataFrame, dm: pd.DataFrame) -> pd.DataFrame:
    """Keep only bars whose symbol equals the dominant contract mapped for that date."""
    m = df_raw.merge(dm[["date", "symbol"]].rename(columns={"symbol": "dom_symbol"}),
                     on="date", how="left")
    keep = m["dom_symbol"].notna() & (m["symbol"] == m["dom_symbol"])
    out = m.loc[keep].copy()
    out["is_dominant"] = 1
    return out


def load_ag_raw():
    df = normalise_minute_frame(read_parquets(AG_FILES))
    return df


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    raise TypeError(type(o))
