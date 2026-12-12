# -------- remote.py --------
# Fetch market bundles from the public R2 bucket into a local cache.
# No credentials, no new dependencies: plain HTTPS with urllib, reads with pyarrow.
# The browser passes its own fetch (JS fetch bridge); the desktop uses the default.
#
#   from sltp.market.remote import ensure_local, sync_bars, sync_catalog

# -------- Imports --------
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from collections.abc import Callable
from pathlib import Path


# -------- Constants --------
# Public bucket URL, straight at the R2 custom domain: R2 serves the keys itself, so no
# worker sits in front. Readers never authenticate; upload tokens stay on your machine.
REMOTE_BASE_URL: str = "https://data.sltp-app.com"
# The signed link route on Render: GET {link}?key=<r2 key> with a Bearer token.
# It returns JSON {"url": "<signed r2 url>"} good for about 60 seconds.
# Used when no override or env var is set, so installs work without setup.
DEFAULT_LINK_URL: str = "https://api.sltp-app.com/api/data/link"
LINK_ENV_VAR: str = "SLTP_DATA_LINK_URL"
# The token sent as Bearer to the link route: a Supabase session or an sltp_ key.
TOKEN_ENV_VAR: str = "SLTP_API_TOKEN"
# Where `sltp data login` keeps the token, outside the cache so prune never eats it.
TOKEN_PATH = Path.home() / ".sltp" / "token"
# How long one signed link is reused when the route omits expires_in.
LINK_TTL_S: int = 50
# Refresh early so Range reads never touch an expired link.
LINK_SAFETY_S: int = 30
# The bucket refuses the stock urllib user agent, so every request names us.
USER_AGENT: str = "sltp"
# Small file naming which bundles exist and what data version they belong to.
MANIFEST_KEY: str = "META/manifest.json"
VERSION_KEY: str = "META/version.txt"
# Keys are cache-relative paths, so the bucket tree is the cache tree: a URL is the
# base plus the key, nothing more.
# The catalogue sits at the root, then one directory per bar market, one bundle per
# year named <year>.bin, and one actions file per market.
BARS_PREFIX: str = "MARKET_DATA/DAILY/"
CATALOG_KEY: str = "MARKET_DATA/symbol_catalog.parquet"
ACTIONS_NAME: str = "actions.parquet"
# The manifest lists every file with its size and session range, so sync, prune
# and range overlap treat bundle bytes as plain downloads.
# Where downloaded files live. Separate from the repo so cached R2 files never
# mix with a user's own bar files.
CACHE_ROOT: Path = Path.home() / ".sltp" / "cache"
CACHE_MARKET_DIR: Path = CACHE_ROOT / "MARKET_DATA" / "DAILY" / "US"
CACHE_SYMBOL_DIR: Path = CACHE_ROOT / "MARKET_DATA"
# One process checks the published version once; later calls trust the marker.
_VERSION_CHECKED: bool = False
# True while `sltp data update` runs: an explicit refresh downloads even when
# the user turned auto-update off for ordinary runs.
_REFRESHING: bool = False
# The manifest, parsed once per process.
_MANIFEST: dict | None = None
# The browser's download function, set once at startup. The desktop never sets it,
# so the CLI always uses the urllib default below.
_FETCH: Callable | None = None
# Explicit overrides for the link route and the token, set by CLI login or tests.
_LINK_ENDPOINT: str | None = None
_AUTH_TOKEN: str | None = None
# One signed URL per key plus its expiry, so Range reads reuse one link.
_LINK_CACHE: dict = {}


# -------- Fetching --------
# Use this download function for every later sync instead of urllib. The browser
# passes its JS fetch bridge here once at startup; the desktop never calls this.
def set_fetch(fetch: Callable) -> None:
    global _FETCH
    _FETCH = fetch


# Forget the override and go back to urllib.
def reset_fetch() -> None:
    global _FETCH
    _FETCH = None


# Use this link route for later downloads, or None for the public bucket path.
def set_link_endpoint(url: str | None) -> None:
    global _LINK_ENDPOINT
    _LINK_ENDPOINT = (url or "").rstrip("/") or None
    _LINK_CACHE.clear()


# Use this Bearer token for the link route in this process.
def set_auth_token(token: str | None) -> None:
    global _AUTH_TOKEN
    _AUTH_TOKEN = token or None
    _LINK_CACHE.clear()


# Drop cached signed links so the next read asks Render again.
def reset_link_cache() -> None:
    _LINK_CACHE.clear()


# The link route in use: explicit override, env var, then the default API.
def _link_base() -> str:
    if _LINK_ENDPOINT:
        return _LINK_ENDPOINT
    return os.environ.get(LINK_ENV_VAR, "").rstrip("/") or DEFAULT_LINK_URL


# The Bearer token in use: explicit override, environment, then the login file.
def _auth_token() -> str:
    if _AUTH_TOKEN:
        return _AUTH_TOKEN
    raw = os.environ.get(TOKEN_ENV_VAR, "").strip()
    if raw:
        return raw
    try:
        saved = TOKEN_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return saved


# Save a login token for later runs; empty clears it.
def save_token(token: str) -> Path:
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned = token.strip()
    if cleaned:
        TOKEN_PATH.write_text(cleaned + "\n", encoding="utf-8")
    else:
        TOKEN_PATH.unlink(missing_ok=True)
    _LINK_CACHE.clear()
    return TOKEN_PATH


# Ask Render for a dying link to one key. The reply holds url and expires_in.
# Missing route or keys fall back to the public bucket during the changeover.
def _signed_url(key: str) -> str:
    base = _link_base()
    if not base:
        return f"{REMOTE_BASE_URL}/{key}"
    token = _auth_token()
    if not token:
        return f"{REMOTE_BASE_URL}/{key}"
    cached = _LINK_CACHE.get(key)
    if cached and cached[1] > time.time():
        return cached[0]
    query = urllib.parse.quote(key, safe="")
    request = urllib.request.Request(
        f"{base}?key={query}",
        headers={"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        if error.code in (404, 503):
            return f"{REMOTE_BASE_URL}/{key}"
        if error.code == 401:
            raise RuntimeError("login expired: run `sltp data login --token <key>` again") from error
        if error.code == 400:
            raise RuntimeError(f"bad data key {key}: the route refuses it") from error
        if error.code == 429:
            raise RuntimeError("link rate capped: wait a minute and retry") from error
        raise RuntimeError(f"link route refused {key}: HTTP {error.code}") from error
    url = ""
    ttl = LINK_TTL_S
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            url = str(parsed.get("url") or "")
            seen = parsed.get("expires_in")
            if isinstance(seen, (int, float)) and seen > 0:
                ttl = max(5, int(seen) - LINK_SAFETY_S)
    except ValueError:
        url = ""
    if not url:
        url = body.strip().strip('"')
    if not url.startswith("http"):
        raise RuntimeError(f"link route refused {key}: {body[:200]}")
    _LINK_CACHE[key] = (url, time.time() + ttl)
    return url


# Read one URL as text with the standard agent header.
def _read_url(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        return response.read().decode("utf-8")


# The explicit hook first, then the browser override, then the urllib default.
def _resolve_fetch(fetch: Callable | None) -> Callable:
    return fetch or _FETCH or _default_fetch


# Download one URL straight to a file: single GET, atomic rename, resumable
# nowhere because a killed download restarts from zero on the next call.
def _default_fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response, open(tmp, "wb") as out:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)
    os.replace(tmp, dest)


# One small GET returning decoded text, through the same hook as everything else.
# A 403 retries once with a fresh link: the cached one likely just expired.
def _get_text(key: str, fetch=None) -> str:
    fetch = _resolve_fetch(fetch)
    if fetch is _default_fetch:
        try:
            return _read_url(_signed_url(key))
        except urllib.error.HTTPError as error:
            if error.code != 403:
                raise
            if not _auth_token():
                raise RuntimeError("data is private: run `sltp data login --token <key>`") from error
            _LINK_CACHE.pop(key, None)
            return _read_url(_signed_url(key))
    tmp = CACHE_ROOT / ".tmp-text"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    fetch(f"{REMOTE_BASE_URL}/{key}", tmp)
    try:
        return tmp.read_text(encoding="utf-8")
    finally:
        tmp.unlink(missing_ok=True)


# The manifest: bundle names, byte sizes, row counts and session ranges.
def read_manifest(fetch=None) -> dict:
    global _MANIFEST
    if _MANIFEST is None:
        _MANIFEST = json.loads(_get_text(MANIFEST_KEY, fetch))
    return _MANIFEST


# Drop the parsed manifest so the next read fetches it again.
def reset_manifest() -> None:
    global _MANIFEST
    _MANIFEST = None


# The data version currently published, e.g. "2026-11-03".
def read_remote_version(fetch=None) -> str:
    return _get_text(VERSION_KEY, fetch).strip()


# -------- Cache --------
# The version the local cache was downloaded against, or "" when never fetched.
def cached_version(cache_root: Path = CACHE_ROOT) -> str:
    marker = cache_root / "version.txt"
    if not marker.is_file():
        return ""
    return marker.read_text(encoding="utf-8").strip()


# True when the cache matches what R2 publishes, using one tiny version request.
def cache_is_fresh(cache_root: Path = CACHE_ROOT, fetch=None) -> bool:
    remote = read_remote_version(fetch)
    return bool(remote) and cached_version(cache_root) == remote


# Download one bundle with a single GET, skipping it when the local copy already
# matches the manifest size. A custom fetch (the browser's JS bridge) swaps in
# through the same parameter; the desktop default uses urllib.
def ensure_local(key: str, cache_root: Path = CACHE_ROOT, fetch=None, size: int | None = None) -> Path:
    dest = cache_root / key
    if dest.is_file() and (size is None or dest.stat().st_size == size):
        return dest
    from sltp.market import config as _config

    if not _REFRESHING and not _config.auto_update():
        raise RuntimeError(
            f"{dest.name} is not cached and auto-update is off;"
            " run `sltp data update` once or `sltp data auto on` to fetch it"
        )
    fetch = _resolve_fetch(fetch)
    if fetch is not _default_fetch:
        fetch(_signed_url(key), dest)
        return dest
    try:
        fetch(_signed_url(key), dest)
        return dest
    except urllib.error.HTTPError as error:
        if error.code != 403:
            raise
        if not _auth_token():
            raise RuntimeError("data is private: run `sltp data login --token <key>`") from error
        _LINK_CACHE.pop(key, None)
        fetch(_signed_url(key), dest)
        return dest


# Once per process, compare the cache marker against the published version and
# forget anything stale: the manifest is re-read and unknown files are pruned.
def _check_version(fetch=None, cache_root: Path = CACHE_ROOT) -> None:
    global _VERSION_CHECKED
    if _VERSION_CHECKED:
        return
    _VERSION_CHECKED = True
    from sltp.market import config as _config

    if not _REFRESHING and not _config.auto_update():
        return
    if cache_is_fresh(cache_root, fetch):
        return
    reset_manifest()
    manifest = read_manifest(fetch)
    wanted = {entry["key"] for entry in manifest["files"]}
    stale = sorted(cache_root.rglob("*.bin")) + sorted(cache_root.rglob("*.index.json"))
    # metadata.bin is derived from the parquet, so the digests judge it rather than this prune.
    stale = [path for path in stale if path.name != "metadata.bin"]
    for path in stale:
        if str(path.relative_to(cache_root)) not in wanted:
            path.unlink()


# True when an entry's session range touches [start, end]; open bounds match all.
def _overlaps(entry: dict, start: str | None, end: str | None) -> bool:
    first, last = entry.get("first_session"), entry.get("last_session")
    if first is None or last is None:
        return False
    if start is not None and last < start:
        return False
    if end is not None and first > end:
        return False
    return True


# The catalog, needed by every run whatever the range.
def sync_catalog(fetch=None, cache_root: Path = CACHE_ROOT) -> Path:
    _check_version(fetch, cache_root)
    manifest = read_manifest(fetch)
    entry = next(e for e in manifest["files"] if e["key"] == CATALOG_KEY)
    dest = ensure_local(CATALOG_KEY, cache_root, fetch, entry.get("bytes"))
    (cache_root / "version.txt").write_text(manifest["version"], encoding="utf-8")
    return dest


# The corporate-actions files, one per bar market; tiny, so they always come down whole.
def sync_actions(fetch=None, cache_root: Path = CACHE_ROOT) -> list[Path]:
    _check_version(fetch, cache_root)
    manifest = read_manifest(fetch)
    dests = [
        ensure_local(entry["key"], cache_root, fetch, entry.get("bytes"))
        for entry in manifest["files"]
        if entry["key"].rsplit("/", 1)[-1] == ACTIONS_NAME
    ]
    (cache_root / "version.txt").write_text(manifest["version"], encoding="utf-8")
    return dests


# Only the bar bundles a date range can touch. Open bounds mean the
# whole archive, which is what latest-date and full-universe queries need.
def sync_bars(start: str | None, end: str | None, fetch=None, cache_root: Path = CACHE_ROOT) -> list[Path]:
    _check_version(fetch, cache_root)
    manifest = read_manifest(fetch)
    synced: list[Path] = []
    for entry in manifest["files"]:
        if not entry["key"].startswith(BARS_PREFIX) or not entry["key"].endswith(".bin"):
            continue
        if _overlaps(entry, start, end):
            synced.append(ensure_local(entry["key"], cache_root, fetch, entry.get("bytes")))
    (cache_root / "version.txt").write_text(manifest["version"], encoding="utf-8")
    return synced


# True when the network is off-limits: auto-update is off and nobody explicitly
# asked for a refresh. Sync entry points check this before touching R2.
def offline() -> bool:
    from sltp.market import config as _config

    return not _REFRESHING and not _config.auto_update()


# Refresh every bundle from R2 regardless of the auto-update choice: the user
# asked for it out loud. Returns the published version and what came down.
def refresh_all(fetch=None, cache_root: Path = CACHE_ROOT) -> dict:
    global _VERSION_CHECKED, _REFRESHING
    _VERSION_CHECKED = False
    _REFRESHING = True
    try:
        _check_version(fetch, cache_root)
        synced = sync_bars(None, None, fetch, cache_root)
        sync_catalog(fetch, cache_root)
        sync_actions(fetch, cache_root)
    finally:
        _REFRESHING = False
    manifest = read_manifest(fetch)
    return {
        "version": manifest["version"],
        "files": len(synced),
        "bytes": sum(path.stat().st_size for path in synced if path.is_file()),
    }
