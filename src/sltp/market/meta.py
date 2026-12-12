# -------- meta.py --------
# One derived metadata file beside the parquet: the symbol block, its code columns, the
# corporate actions and the FX table, all as flat arrays. The parquet stays the source of
# truth and this file is rebuilt when a source's digest changes, so a backtest reads a
# mapping and never imports pyarrow. The sidecar index does the same for the bar bundles.
#
#   MARKET_DATA/
#     symbol_catalog.parquet    source of truth, written by the data pipeline
#     metadata.bin              everything below, derived from the parquet beside it
#       symbol block            UTF-8 names plus u4 offsets
#       code columns            u2 rank into each code table (universe, market, category, currency)
#       actions                 per market: symbol block, u4 spans, i4 date, i1 kind, f4 amount
#       fx                      i4 days plus one f8 column per currency

# -------- Imports --------
import hashlib
import json
import mmap
import os
import struct

from pathlib import Path

import numpy as np

from sltp.market import layout
from sltp.market.layout import ACTIONS_NAME, CATALOG_NAME, FX_NAME, META_NAME, symbol_data_dir


# -------- Format --------
MAGIC: bytes = b"SLTPMTA1"
VERSION: int = 1
# magic, format version, manifest length
_HEADER: struct.Struct = struct.Struct("<8sII")
# Every block starts on an eight-byte boundary, so a view is aligned whatever its dtype.
_ALIGN: int = 8
# The catalogue columns every selection reads, and the currency column FX shares.
FIELDS: tuple = ("Symbol", "Universe", "Market", "Category")
CURRENCY: str = "CurrencyCode"
# The schema key the FX builder stamps its approximation boundaries under.
REAL_SINCE_KEY: bytes = b"sltp_fx_real_since"
# The parsed file, once per process. `refresh()` clears it with the rest of the read caches.
_CACHE: dict = {}


# -------- Paths --------
# Where the derived file sits: beside the catalogue, so it travels with a data folder.
def metadata_path() -> Path:
    return Path(symbol_data_dir()) / META_NAME


# Drop the parsed metadata so the next read checks the digests again.
def forget() -> None:
    _CACHE.clear()


# -------- Catalogue --------
# The catalogue columns as arrays, in the order the file stores them.
def columns() -> dict:
    return state()["columns"]


# The catalogue rows as plain dicts, built only when a caller asks to read rows.
def rows() -> list:
    parsed = state()
    if parsed["rows"] is None:
        values = [parsed["columns"][field].tolist() for field in FIELDS]
        parsed["rows"] = [dict(zip(FIELDS, row)) for row in zip(*values)]
    return parsed["rows"]


# Every market label the catalogue uses.
def markets() -> set:
    return state()["markets"]


# The symbols carrying any of the given categories, in the catalogue's own order.
def categorized(categories) -> list:
    parsed = state()
    values = parsed["columns"]["Category"]
    keep = np.zeros(values.size, dtype=bool)
    for category in categories:
        keep |= values == category
    return parsed["columns"]["Symbol"][keep].tolist()


# Symbol to currency code, read from the same parse as everything else.
def currency_map() -> dict:
    parsed = state()
    if parsed["currencies"] is None:
        parsed["currencies"] = dict(zip(parsed["symbols"], parsed["columns"][CURRENCY].tolist()))
    return parsed["currencies"]


# -------- Actions --------
# One market's corporate actions, or None when the archive holds none for it.
def actions(market: str) -> dict | None:
    parsed = state()
    if market in parsed["actions"]:
        return parsed["actions"][market]
    entry = parsed["tables"]["actions"].get(market)
    parsed["actions"][market] = None if entry is None else _actions_from(parsed, entry)
    return parsed["actions"][market]


# -------- FX --------
# Session days, one float64 array per currency, and the first real quote per currency.
def fx() -> tuple:
    parsed = state()
    if "fx_date" not in parsed["arrays"]:
        raise RuntimeError(f"{FX_NAME} is missing; run scripts/build_fx.py once to build it")
    if parsed["fx"] is None:
        entry = parsed["tables"]["fx"]
        arrays = parsed["arrays"]
        days = arrays["fx_date"].astype(np.int64)
        columns = {name: arrays[f"fx_{at}"] for at, name in enumerate(entry["columns"])}
        parsed["fx"] = (days, columns, dict(entry["real_since"]))
    return parsed["fx"]


# -------- Reading --------
# The parsed file, built from the parquet on first use and checked against it once a process.
def state() -> dict:
    if "state" in _CACHE:
        return _CACHE["state"]
    path = metadata_path()
    sources = _signatures()
    parsed = _read(path) if path.is_file() else None
    if sources is None:
        # No parquet to compare against, so a metadata-only folder runs on what it holds.
        if parsed is None:
            raise RuntimeError(
                f"{path} is missing and there is no {CATALOG_NAME} to build it from. "
                f"Run `sltp data update`, or point at a data folder with `sltp data use <dir>`."
            )
    elif parsed is None or parsed["sources"] != sources:
        parsed = _build(path, sources)
    _CACHE["state"] = parsed
    return parsed


# A mapping of one block per stored array, described by a small JSON manifest.
def _read(path: Path) -> dict:
    handle = open(path, "rb")
    try:
        mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    finally:
        handle.close()
    magic, version, length = _HEADER.unpack(mapping[:_HEADER.size])
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"{path}: not a metadata file this build wrote")
    manifest = json.loads(mapping[_HEADER.size:_HEADER.size + length].decode("utf-8"))
    base = _align(_HEADER.size + length)
    arrays: dict = {}
    for name, entry in manifest["arrays"].items():
        dtype = np.dtype(entry["dtype"])
        count = int(np.prod(entry["shape"])) if entry["shape"] else 1
        if count:
            view = np.frombuffer(mapping, dtype=dtype, count=count, offset=base + int(entry["offset"]))
            arrays[name] = view.reshape(entry["shape"])
        else:
            arrays[name] = np.zeros(0, dtype=dtype)
    return _assemble(manifest, arrays, mapping)


# The derived lookups every accessor above answers from, built lazily.
def _assemble(manifest: dict, arrays: dict, mapping) -> dict:
    codes = manifest["tables"]["codes"]
    symbols = _names(arrays["symbol_bytes"], arrays["symbol_offset"])
    columns: dict = {"Symbol": np.array(symbols, dtype=object)}
    for field, key in (("Universe", "universe"), ("Market", "market"),
                       ("Category", "category"), (CURRENCY, "currency")):
        columns[field] = np.array(codes[key], dtype=object)[arrays[f"code_{key}"]]
    parsed = {
        "arrays": arrays,
        "mapping": mapping,
        "tables": manifest["tables"],
        "sources": manifest["sources"],
        "symbols": symbols,
        "columns": columns,
        "markets": set(codes["market"]),
        "actions": {},
        "currencies": None,
        "rows": None,
        "fx": None,
    }
    return parsed


# One market's action blocks as the dict shape the dividend reader already expects.
def _actions_from(parsed: dict, entry: dict) -> dict:
    arrays = parsed["arrays"]
    at = int(entry["index"])
    names = _names(arrays[f"act{at}_symbol_bytes"], arrays[f"act{at}_symbol_offset"])
    spans = arrays[f"act{at}_span"]
    return {
        "rows": {name: (int(spans[position, 0]), int(spans[position, 1]))
                 for position, name in enumerate(names)},
        "date": arrays[f"act{at}_date"],
        "kind": arrays[f"act{at}_kind"],
        "amount": arrays[f"act{at}_amount"],
    }


# -------- Building --------
# Read the parquet and write the flat file, then map it back so every read takes one path.
def _build(path: Path, sources: dict) -> dict:
    import pyarrow.parquet as pq  # only a build pays for this import; a read never does

    root = Path(symbol_data_dir())
    arrays: dict = {}
    tables: dict = {"codes": {}, "actions": {}, "fx": {}}

    catalogue = pq.read_table(root / CATALOG_NAME, columns=[*FIELDS, CURRENCY])
    arrays["symbol_offset"], arrays["symbol_bytes"] = _block(catalogue.column("Symbol").to_pylist())
    for field, key in (("Universe", "universe"), ("Market", "market"),
                       ("Category", "category"), (CURRENCY, "currency")):
        values = catalogue.column(field).to_pylist()
        names = sorted(set(values))
        rank = {name: at for at, name in enumerate(names)}
        arrays[f"code_{key}"] = np.array([rank[value] for value in values], dtype=np.uint16)
        tables["codes"][key] = names

    for at, source in enumerate(_action_files()):
        market = source.parent.name
        table = pq.read_table(source, columns=["Symbol", "Date", "Kind", "Amount"])
        order = np.argsort(table.column("Symbol").to_numpy(zero_copy_only=False), kind="stable")
        names, first, counts = np.unique(
            table.column("Symbol").to_numpy(zero_copy_only=False)[order],
            return_index=True,
            return_counts=True,
        )
        arrays[f"act{at}_symbol_offset"], arrays[f"act{at}_symbol_bytes"] = _block(names.tolist())
        arrays[f"act{at}_span"] = np.stack([first, first + counts], axis=1).astype(np.uint32)
        arrays[f"act{at}_date"] = table.column("Date").to_numpy()[order]
        arrays[f"act{at}_kind"] = table.column("Kind").to_numpy()[order]
        arrays[f"act{at}_amount"] = table.column("Amount").to_numpy()[order]
        tables["actions"][market] = {"index": at, "rows": int(order.size)}

    tables["fx"] = {"columns": [], "real_since": {}}
    if (root / FX_NAME).is_file():
        rates = pq.read_table(root / FX_NAME)
        names = sorted(name for name in rates.column_names if name != "Date")
        arrays["fx_date"] = rates.column("Date").to_numpy()
        for at, name in enumerate(names):
            arrays[f"fx_{at}"] = rates.column(name).to_numpy().astype(np.float64)
        tables["fx"] = {"columns": names, "real_since": _real_since(rates.schema.metadata)}

    _write(path, arrays, tables, sources)
    return _read(path)


# Every actions file the archive holds, in one stable order.
def _action_files() -> list:
    base = layout.frequency_dir()
    if not base.is_dir():
        return []
    return sorted(path for path in base.glob(f"*/{ACTIONS_NAME}") if path.is_file())


# The approximation boundaries the FX builder stamped into the parquet schema.
def _real_since(metadata: dict | None) -> dict:
    if not metadata or REAL_SINCE_KEY not in metadata:
        return {}
    return json.loads(metadata[REAL_SINCE_KEY].decode("utf-8"))


# -------- Writing --------
# Header, manifest, then one aligned block per array, written through a temp file.
def _write(path: Path, arrays: dict, tables: dict, sources: dict) -> None:
    layout_of: dict = {}
    blocks: list = []
    span = 0
    for name in sorted(arrays):
        block = np.ascontiguousarray(arrays[name])
        data = block.tobytes()
        layout_of[name] = {"dtype": block.dtype.str, "shape": list(block.shape), "offset": span}
        blocks.append(data)
        span += len(data)
        padding = _align(span) - span
        blocks.append(b"\0" * padding)
        span += padding
    manifest = json.dumps(
        {"version": VERSION, "tables": tables, "sources": sources, "arrays": layout_of},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    head = _HEADER.pack(MAGIC, VERSION, len(manifest)) + manifest
    base = _align(len(head))
    payload = b"".join([head, b"\0" * (base - len(head)), *blocks])
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(payload)
    os.replace(temp, path)


# -------- Small helpers --------
# A UTF-8 name block with the u4 offset of every name and of the end of the last one.
def _block(names) -> tuple:
    encoded = [str(name).encode("utf-8") for name in names]
    offsets = np.zeros(len(encoded) + 1, dtype=np.uint32)
    offsets[1:] = np.cumsum([len(item) for item in encoded])
    return offsets, np.frombuffer(b"".join(encoded), dtype=np.uint8)


# The names a block and its offsets describe.
def _names(blob, offsets) -> list:
    data = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
    bounds = offsets.tolist()
    return [data[bounds[at]:bounds[at + 1]].decode("utf-8") for at in range(len(bounds) - 1)]


# Byte size and SHA-256 of every file the derived one is built from, keyed by relative path.
# None means the parquet is absent altogether, which is a metadata-only folder.
def _signatures() -> dict | None:
    root = Path(symbol_data_dir())
    paths = [root / CATALOG_NAME, root / FX_NAME, *_action_files()]
    found: dict = {}
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        found[str(path.relative_to(root))] = [stat.st_size, _digest(path)]
    return found or None


# The SHA-256 of one file, read in blocks so a large one never lands in memory whole.
def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


# Round a length up to the block alignment.
def _align(value: int) -> int:
    return (value + _ALIGN - 1) // _ALIGN * _ALIGN
