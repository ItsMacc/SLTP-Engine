# -------- fx.py --------
# Daily FX to USD, read from MARKET_DATA/fx.parquet. One row per session, one column per
# currency holding USD per unit, so 1 GBP = 1.31 USD and 1 JPY = 0.0063 USD. A day with
# no quote uses the last rate at or before it. Years before a currency's first real quote
# repeat that quote: real_since() and is_approximate() say exactly where the join is.

# -------- Imports --------
import numpy as np

from pathlib import Path

from sltp.market import meta
from sltp.market.layout import FX_NAME, symbol_data_dir


# -------- Constants --------
# The unit every rate is expressed in; converting USD to USD is the identity.
BASE: str = "USD"
EPOCH: np.datetime64 = np.datetime64("1970-01-01")


# Where the table lives, next to the symbol catalogue.
def fx_path() -> Path:
    return Path(symbol_data_dir()) / FX_NAME


# USD per one unit of the currency on the given day.
def rate(currency: str, day) -> float:
    code: str = str(currency).strip().upper()
    if code == BASE:
        return 1.0
    days, columns, _starts = _rates()
    values = columns.get(code)
    if values is None:
        raise KeyError(f"no FX rate for {code!r}; known currencies: {', '.join(sorted(columns))}")
    return _asof(days, values, _days(day), code)


# An amount in the given currency, expressed in USD on the given day.
def to_usd(amount: float, currency: str, day) -> float:
    return float(amount) * rate(currency, day)


# The currency a symbol's bars are quoted in, from the catalogue.
def currency_of(symbol: str) -> str:
    currencies = _currencies()
    code = currencies.get(str(symbol).strip().upper())
    if code is None:
        raise KeyError(f"{symbol!r} is not in the symbol catalogue")
    return code


# A whole series converted in one call: prices, dividends, anything in that currency.
def to_usd_series(values: np.ndarray, codes: np.ndarray, currency: str) -> np.ndarray:
    code: str = str(currency).strip().upper()
    amounts = np.asarray(values, dtype="float64")
    if code == BASE:
        return amounts.astype("float32")
    days, columns, _starts = _rates()
    lookup = columns.get(code)
    if lookup is None:
        raise KeyError(f"no FX rate for {code!r}")
    index = np.searchsorted(days, np.asarray(codes, dtype="int64"), side="right") - 1
    return (amounts * lookup[np.clip(index, 0, lookup.size - 1)]).astype("float32")


# The first day a currency had a real quote; earlier days carry it backwards.
def real_since(currency: str) -> str:
    code: str = str(currency).strip().upper()
    days, _columns, starts = _rates()
    if code == BASE:
        return _label(int(days[0]))
    if code not in starts:
        raise KeyError(f"no FX rate for {code!r}; known currencies: {', '.join(sorted(starts))}")
    return starts[code]


# True when the rate for that day was carried back from a later quote.
def is_approximate(currency: str, day) -> bool:
    return _days(day) < _days(real_since(currency))


# -------- Reading --------
# The parsed table: session days, one array per currency, and the first real quotes.
def _rates() -> tuple:
    return meta.fx()


# Symbol to currency code, from the catalogue parse the rest of the app already holds.
def _currencies() -> dict:
    return meta.currency_map()


# A YYYY-MM-DD (or a day count) as days since the epoch.
def _days(day) -> int:
    if isinstance(day, (int, np.integer)):
        return int(day)
    return int((np.datetime64(str(day)[:10]) - EPOCH).astype("int64"))


# A day count back to YYYY-MM-DD.
def _label(days: int) -> str:
    return str(EPOCH + np.timedelta64(int(days), "D"))


# The last rate at or before a day, never before the first row.
def _asof(days: np.ndarray, values: np.ndarray, day: int, code: str) -> float:
    index = int(np.searchsorted(days, day, side="right")) - 1
    value = float(values[max(index, 0)])
    if not np.isfinite(value):
        raise ValueError(f"{code} has no usable rate at day {day}")
    return value
