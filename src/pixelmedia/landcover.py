"""Land cover: where the tree canopy, the lawns, the pavement and the open
water are, at 1 m.

Source: U.S. EPA EnviroAtlas, "High-Resolution (1 Meter) Land Cover for 98
counties in West Virginia (2020), Virginia (2021), and Pennsylvania (2022)",
mapped for the EPA by the University of Vermont Spatial Analysis Laboratory
from leaf-on 2022 NAIP imagery, LiDAR and thematic layers, then edited by
hand. Published 2025 as one zip of county GeoTIFFs (3.9 GB); Media's is
`PA_LandCover/dela_42045_landcover_2022.tif` (Delaware County: 32,174 x
29,920 px, uint8, nodata 15, in ESRI:102039, the USGS version of the USA
Contiguous Albers Equal Area Conic projection on NAD83).

Licence: U.S. public domain (LICENSE below quotes the metadata).
Credit: "Land cover: U.S. EPA EnviroAtlas (2022)".

The classes, from the dataset's metadata: Tree Canopy is woody vegetation
over about 3 m; Low Vegetation is plant cover under 3 m (lawns, fields);
Scrub/Shrub is patchy shrubs and young trees; Barren is bare earth (ball
field infields here); Impervious Structures are built objects over about
2 m; Other Impervious is pavement that is not a road (drives, car parks,
courts); Impervious Roads are roads. Canopy and pavement were mapped
separately and overlaid, which gives the three "Tree Canopy over ..."
classes. Water is open water of at least 25 m2.

What it is used for: the canopy classes say where trees stand (the LiDAR
alone cannot tell a crown from a pole or a truck), Low Vegetation is the lawn
mask, and Water is the only open-water layer that is current here. The NHD
waterbodies and the National Wetlands Inventory still draw Broomall's Lake,
which was drained in 2017; inside the inventory's pond polygon for it this
land cover has 60 % low vegetation, 33 % canopy and 2 % water, the channel
of Broomall's Run.

What it is not: a 1 m cell is about three map pixels, and the mapping misses
many small street trees (the source research found only 61 of 114 downtown
street trees with a trunk of 6 in or more within 3 m of a canopy cell). The
canopy is the leaf-on crown of summer 2022; the aerial photo and the LiDAR
are leaf-off. Tree crowns hide most of Ridley Creek, so Water shows only
fragments of it. Swimming pools are not Water here (the one pool
OpenStreetMap has in the extent is Low Vegetation and Other Impervious).

This module has three parts:

1. Getting one file out of a remote zip without downloading the zip. A zip
   archive ends with a directory of its entries (name, size, CRC-32, and
   where each entry starts). HTTP range requests read that directory (one
   request for the last 128 kB), then the entry's 30-byte local header, then
   only the entry's own compressed bytes, which are inflated and checked
   against the directory's CRC-32. Nothing depends on byte offsets written
   down in advance, so a republished zip is handled without a code change.
2. `fetch(cfg)`: the county file into data/raw/cache/landcover/, and the
   area's clip (fetch extent + 100 m, same grid, same codes) to
   data/raw/<area>_landcover.tif, both recorded in the manifest.
3. Reading the clip, and its classes in the pipeline's coordinates:
   `class_mask_local` (a boolean mask on a local-metre grid such as the LiDAR
   grid), `polygons` (lon/lat outlines), `sample`, `class_counts`.

Coordinates. The raster stays in its own projection. Its NAD83 Albers
coordinates enter the working frame (pixelmedia.datum) by a pure projection
change, `datum.to_lonlat` / `datum.from_lonlat` with the raster's own CRS:
no datum operation, the same route the LiDAR and the aerial imagery take.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
import zlib
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import requests

from . import datum, sources
from .projection import local_frame, render_extent_wgs84, render_ground_polygon

URL = "https://enviroatlas.epa.gov/download/EnviroAtlas_PA_WV_VA_98_Counties_HighRes_LandCover_w_metadata.zip"
# Inside the zip's one top folder (find_entry); 42045 is Delaware County's FIPS code
ENTRY = "PA_LandCover/dela_42045_landcover_2022.tif"
LICENSE = (
    "U.S. public domain. Dataset metadata, use limitation: \"None. Please check sources, scale, accuracy, "
    "currency and other available information. Please confirm that you are using the most recent copy of both "
    "data and metadata. Acknowledgement of the EPA would be appreciated.\"; licence: \"EPA Public Domain "
    "License\" (https://edg.epa.gov/EPA_Data_License.html)"
)
CREDIT = "Land cover: U.S. EPA EnviroAtlas (2022)"
VINTAGE = "Pennsylvania mapped from 2022 leaf-on NAIP imagery; dataset published 2025"

# The clip reaches this far past the fetch extent, so a mask cut at the
# extent's edge never runs out of data
CLIP_MARGIN_M = 100.0

# Pixel codes (2 is reserved for the Chesapeake Bay program's tidal wetlands
# and does not occur here; 15 is "no data")
WATER = 1
TREE_CANOPY = 3
SCRUB_SHRUB = 4
LOW_VEGETATION = 5
BARREN = 6
STRUCTURES = 7
OTHER_IMPERVIOUS = 8
ROADS = 9
CANOPY_OVER_STRUCTURES = 10
CANOPY_OVER_OTHER_IMPERVIOUS = 11
CANOPY_OVER_ROADS = 12
NODATA = 15

CLASSES = {
    WATER: "Water",
    TREE_CANOPY: "Tree Canopy",
    SCRUB_SHRUB: "Scrub/Shrub",
    LOW_VEGETATION: "Low Vegetation",
    BARREN: "Barren",
    STRUCTURES: "Impervious Structures",
    OTHER_IMPERVIOUS: "Other Impervious",
    ROADS: "Impervious Roads",
    CANOPY_OVER_STRUCTURES: "Tree Canopy over Impervious Structures",
    CANOPY_OVER_OTHER_IMPERVIOUS: "Tree Canopy over Other Impervious",
    CANOPY_OVER_ROADS: "Tree Canopy over Impervious Roads",
}

# Everything that is tree crown when seen from above. Canopy and pavement
# were mapped separately and overlaid: where a crown hangs over a roof, a
# drive or a street, the cell gets one of the three "over" classes.
CANOPY = (TREE_CANOPY, CANOPY_OVER_STRUCTURES, CANOPY_OVER_OTHER_IMPERVIOUS, CANOPY_OVER_ROADS)

# Colours of the picture quicklook draws. The hues are the usual ones for a
# land-cover map (water blue, canopy dark green, lawn pale green, buildings
# red, pavement grey, roads near black; canopy over pavement in cool hues).
# On a map any two classes can touch, so the lightness and chroma of each
# were searched within its hue until every one of the 55 pairs stays apart
# for red-green colour-blind readers too: OKLab distance x 100 of at least
# 8.8 under simulated protanopia and deuteranopia (Machado et al. 2009), 12.0
# under tritanopia, 16.6 with full colour vision. Changing one colour means
# checking it against the other ten again.
COLORS = {
    WATER: (51, 147, 244),
    TREE_CANOPY: (18, 82, 17),
    SCRUB_SHRUB: (124, 116, 10),
    LOW_VEGETATION: (222, 243, 163),
    BARREN: (244, 165, 100),
    STRUCTURES: (165, 3, 60),
    OTHER_IMPERVIOUS: (152, 147, 149),
    ROADS: (25, 21, 22),
    CANOPY_OVER_STRUCTURES: (87, 17, 101),
    CANOPY_OVER_OTHER_IMPERVIOUS: (112, 211, 207),
    CANOPY_OVER_ROADS: (36, 115, 142),
    NODATA: (255, 0, 255),
}


# --------------------------------------------------------------------------
# 1. One entry out of a remote zip
# --------------------------------------------------------------------------

# One request for this much of the end of the file finds the directory of
# almost any archive: the end record can be followed by a comment of up to
# 65,535 bytes, and the directory itself (19 kB for the EPA zip's 103
# entries) usually fits in the rest
TAIL_BYTES = 1 << 17

_EOCD = struct.Struct("<4sHHHHIIH")  # end of central directory: 22 bytes, then a comment
_LOCATOR = struct.Struct("<4sIQI")  # zip64 locator: 20 bytes, directly before the end record
_EOCD64 = struct.Struct("<4sQHHIIQQQQ")  # zip64 end of central directory: 56 bytes
_CENTRAL = struct.Struct("<4sHHHHHHIIIHHHHHII")  # central directory header: 46 bytes, then name, extra, comment
_LOCAL = struct.Struct("<4sHHHHHIIIHH")  # local file header: 30 bytes, then name, extra, then the data
_FULL32, _FULL16 = 0xFFFFFFFF, 0xFFFF  # "the real value is in the zip64 record"

STORED, DEFLATED = 0, 8


class ZipEntry(NamedTuple):
    """One file of a zip archive, as the archive's central directory lists it."""

    name: str
    raw_name: bytes  # the name as stored; the entry's local header repeats it
    method: int  # STORED or DEFLATED
    flags: int
    crc32: int  # of the uncompressed bytes
    compressed_size: int
    size: int
    header_offset: int  # where the entry's local header starts in the archive


def _find_end_record(tail: bytes) -> int:
    """Position of the end-of-central-directory record in the last bytes of
    an archive. Its signature may also occur by chance inside the comment or
    the directory, so a candidate counts only if its comment length says the
    record ends exactly where the file ends."""
    end = len(tail) - _EOCD.size + 4
    while end >= 4:
        pos = tail.rfind(b"PK\x05\x06", 0, end)
        if pos < 0:
            break
        if pos + _EOCD.size + struct.unpack_from("<H", tail, pos + 20)[0] == len(tail):
            return pos
        end = pos + 3
    raise ValueError("not a zip archive: no end-of-central-directory record at the end of the file")


def _zip64_values(extra: bytes, size: int, compressed: int, offset: int, disk: int):
    """The 64-bit values of a directory entry whose 32-bit fields are full.
    The zip64 extra field (id 1) holds, in this order, only the values whose
    own field is full."""
    pos = 0
    while pos + 4 <= len(extra):
        field, length = struct.unpack_from("<HH", extra, pos)
        body = extra[pos + 4:pos + 4 + length]
        pos += 4 + length
        if field != 1:
            continue
        at = 0
        try:
            if size == _FULL32:
                (size,), at = struct.unpack_from("<Q", body, at), at + 8
            if compressed == _FULL32:
                (compressed,), at = struct.unpack_from("<Q", body, at), at + 8
            if offset == _FULL32:
                (offset,), at = struct.unpack_from("<Q", body, at), at + 8
            if disk == _FULL16:
                (disk,), at = struct.unpack_from("<I", body, at), at + 4
        except struct.error:
            raise ValueError("zip central directory: a zip64 extra field is too short for the values it stands "
                             "for") from None
        return size, compressed, offset, disk
    raise ValueError("zip central directory: an entry needs zip64 values but has no zip64 extra field")


def parse_central_directory(data: bytes, count: int) -> list[ZipEntry]:
    """The entries of a zip archive from the bytes of its central directory."""
    entries, pos = [], 0
    for _ in range(count):
        if data[pos:pos + 4] != b"PK\x01\x02" or pos + _CENTRAL.size > len(data):
            raise ValueError(f"zip central directory: no entry header at byte {pos} (expected {count} entries)")
        (_, _, _, flags, method, _, _, crc, compressed, size, name_len, extra_len, comment_len, disk, _, _,
         offset) = _CENTRAL.unpack_from(data, pos)
        pos += _CENTRAL.size
        raw_name = data[pos:pos + name_len]
        extra = data[pos + name_len:pos + name_len + extra_len]
        if len(raw_name) != name_len or len(extra) != extra_len:
            raise ValueError("zip central directory: cut off in the middle of an entry")
        pos += name_len + extra_len + comment_len
        if _FULL32 in (size, compressed, offset) or disk == _FULL16:
            size, compressed, offset, disk = _zip64_values(extra, size, compressed, offset, disk)
        if disk != 0:
            raise ValueError("multi-disk zip archives are not supported")
        # Bit 11: the name is UTF-8; otherwise the format's original code page
        name = raw_name.decode("utf-8" if flags & 0x800 else "cp437")
        entries.append(ZipEntry(name, raw_name, method, flags, crc, compressed, size, offset))
    return entries


def zip_directory(read: Callable[[int, int], bytes], size: int, tail_bytes: int = TAIL_BYTES) -> list[ZipEntry]:
    """Every entry of a zip archive of `size` bytes, without reading the
    entries themselves.

    `read(start, length)` returns exactly `length` bytes of the archive from
    byte `start`: a slice of a bytes object in the tests, an HTTP range
    request (RemoteFile.read) for a remote archive. The archive is read from
    its end, as the format intends: the end record gives the directory's
    position and size; when the archive is in zip64 format (more than 65,535
    entries, or anything past 4 GiB) those numbers are in the zip64 end
    record instead, which a locator in front of the end record points to.
    Usually everything needed lies in the last `tail_bytes`, so `read` is
    called once. `tail_bytes` has to hold the end record and its comment
    (up to 22 + 65,535 bytes; the default does)."""
    if size < _EOCD.size:
        raise ValueError("not a zip archive: shorter than an end-of-central-directory record")
    tail_start = max(0, size - tail_bytes)
    tail = read(tail_start, size - tail_start)

    def window(start: int, length: int) -> bytes:
        if start < 0 or start + length > size:
            raise ValueError(f"zip directory points outside the file (bytes {start}-{start + length} of {size})")
        if start >= tail_start:
            return tail[start - tail_start:start - tail_start + length]
        return read(start, length)

    pos = _find_end_record(tail)
    _, disk, directory_disk, here, count, directory_size, directory_at, _ = _EOCD.unpack_from(tail, pos)
    end_records_at = tail_start + pos
    locator_at = end_records_at - _LOCATOR.size
    locator = window(locator_at, _LOCATOR.size) if locator_at >= 0 else b""
    if locator[:4] == b"PK\x06\x07":
        _, _, end64_at, _ = _LOCATOR.unpack(locator)
        record = window(end64_at, _EOCD64.size)
        if record[:4] != b"PK\x06\x06":
            raise ValueError("zip64 locator does not point at a zip64 end-of-central-directory record")
        _, _, _, _, disk, directory_disk, here, count, directory_size, directory_at = _EOCD64.unpack(record)
        end_records_at = end64_at
    if disk != 0 or directory_disk != 0 or here != count:
        raise ValueError("multi-disk zip archives are not supported")
    if directory_at + directory_size > end_records_at:
        raise ValueError("zip central directory runs into the end records: the archive is damaged or was "
                         "appended to another file")
    return parse_central_directory(window(directory_at, directory_size), count)


def _names(entry_name: str, name: str) -> bool:
    """Is `entry_name` the path `name`, possibly inside outer folders?"""
    return entry_name == name or entry_name.endswith("/" + name)


def find_entry(entries: list[ZipEntry], name: str) -> ZipEntry:
    """The one entry whose path is `name` or ends with "/" + `name`: the EPA
    zip wraps everything in a top folder named after the zip, and a
    republished archive may name that folder differently. More than one
    match, or none, raises LookupError; for none it lists the names that
    look like the one asked for."""
    found = [e for e in entries if _names(e.name, name)]
    if len(found) == 1:
        return found[0]
    if found:
        raise LookupError(f"{name!r} matches {len(found)} entries of the archive: {[e.name for e in found][:10]}")
    stem = name.rsplit("/", 1)[-1].split("_")[0].lower()
    near = [e.name for e in entries if stem and stem in e.name.lower()][:10]
    raise LookupError(f"{name!r} is not in the archive ({len(entries)} entries). Similar names: {near or 'none'}")


def entry_data_start(entry: ZipEntry, local_header: bytes) -> int:
    """Where the entry's data starts in the archive. `local_header` holds
    the first 30 + len(entry.raw_name) bytes at entry.header_offset.

    The data follows the local header, whose name and extra field have their
    own lengths; the extra field in particular often differs from the
    directory's copy, so the position cannot be computed from the directory
    alone. The name must be the one the directory gave, which also proves
    the offset points at this entry."""
    if len(local_header) < _LOCAL.size or local_header[:4] != b"PK\x03\x04":
        raise ValueError(f"no local file header at byte {entry.header_offset} of the archive")
    _, _, _, method, _, _, _, _, _, name_len, extra_len = _LOCAL.unpack_from(local_header)
    if local_header[_LOCAL.size:_LOCAL.size + name_len] != entry.raw_name or method != entry.method:
        raise ValueError(f"the local file header at byte {entry.header_offset} is not {entry.name!r}'s")
    return entry.header_offset + _LOCAL.size + name_len + extra_len


def _content_range(value):
    """(start, end, total) from "bytes 100-999/1000"; None where the header
    does not say."""
    try:
        unit, _, spec = (value or "").strip().partition(" ")
        if unit.lower() != "bytes":
            return None, None, None
        span, _, total = spec.partition("/")
        total = int(total) if total.strip() not in ("", "*") else None
        if span.strip() == "*":
            return None, None, total
        start, _, end = span.partition("-")
        return int(start), int(end), total
    except ValueError:
        return None, None, None


class _Incomplete(Exception):
    """A response body ended before the bytes asked for had arrived."""


class RemoteFile:
    """A remote file read in pieces with HTTP range requests, for an archive
    too big to download for one of its entries.

    Opening it asks for the last `tail_bytes`; the answer's Content-Range
    gives the file's size, and those bytes are kept, so reading the zip
    directory costs no further request. Every later request carries If-Range
    with the file's ETag (or Last-Modified date): if the file is replaced
    between two requests, the server answers with the whole new file instead
    of a piece of it, which is refused without reading it. The same refusal
    meets a server that ignores Range altogether, so a failure can never
    turn into a download of the whole archive.

    Requests go through sources.get_with_retry (the shared session and its
    backoff). `requests` and `bytes_received` count what was used."""

    def __init__(self, url: str, tail_bytes: int = TAIL_BYTES):
        self.url = url
        self.requests = 0
        self.bytes_received = 0
        self.validator = None
        problem = None
        for attempt in range(3):  # a connection that drops mid-body is asked again, as in read()
            if attempt:
                time.sleep(2 ** (attempt - 1))
            response = self._get(f"bytes=-{tail_bytes}")
            try:
                start, end, total = _content_range(response.headers.get("Content-Range"))
                declared = response.headers.get("Content-Length", "")
                if response.status_code == 206 and None not in (start, end, total):
                    self._tail = self._body(response, end - start + 1)
                    self.size, self._tail_start = total, start
                elif response.status_code == 200 and declared.isdigit() and int(declared) <= tail_bytes:
                    # A file no longer than the tail: the whole of it is the answer
                    self._tail = self._body(response, int(declared))
                    self.size, self._tail_start = len(self._tail), 0
                else:
                    raise RuntimeError(
                        f"{url}: the server does not answer range requests (HTTP {response.status_code}, "
                        f"Content-Range {response.headers.get('Content-Range')!r}); not downloading the whole file")
                self.etag = response.headers.get("ETag")
                self.last_modified = response.headers.get("Last-Modified")
                break
            except (requests.RequestException, _Incomplete) as exc:
                problem = exc
            finally:
                response.close()
        else:
            raise RuntimeError(f"{url}: could not read the end of the file ({problem})")
        # If-Range takes a strong validator: an ETag that is not weak ("W/..."), else the date
        strong = self.etag if self.etag and not self.etag.startswith("W/") else None
        self.validator = strong or self.last_modified

    def _get(self, byte_range: str):
        # identity: the byte positions asked for must be the file's own, not a compressed stream's
        headers = {"Range": byte_range, "Accept-Encoding": "identity"}
        if self.validator:
            headers["If-Range"] = self.validator
        self.requests += 1
        return sources.get_with_retry(self.url, headers=headers, stream=True)

    def _body(self, response, length: int) -> bytes:
        blocks, got = [], 0
        for block in response.iter_content(1 << 16):
            got += len(block)
            self.bytes_received += len(block)
            if got > length:
                raise RuntimeError(f"{self.url}: the server sent more than the {length} bytes asked for")
            blocks.append(block)
        if got != length:
            raise _Incomplete(f"got {got} of {length} bytes")
        return b"".join(blocks)

    def open_range(self, start: int, length: int):
        """The open (streamed, unread) response for bytes start .. start +
        length - 1, after checking that it is that range of the same file.
        The caller reads `iter_content` and closes it."""
        response = self._get(f"bytes={start}-{start + length - 1}")
        got = _content_range(response.headers.get("Content-Range"))
        if response.status_code != 206 or got != (start, start + length - 1, self.size):
            response.close()
            raise RuntimeError(
                f"{self.url}: asked for bytes {start}-{start + length - 1} of {self.size}, the server answered "
                f"HTTP {response.status_code} with Content-Range {response.headers.get('Content-Range')!r}. "
                "The file has changed since it was opened, or the server ignored the range; nothing was read")
        return response

    def read(self, start: int, length: int) -> bytes:
        """Exactly `length` bytes from byte `start`; from the bytes kept at
        opening when they cover the range, else by one range request (asked
        again, up to three times, if the connection drops mid-body)."""
        if length == 0:
            return b""
        if start >= self._tail_start and start + length <= self.size:
            return self._tail[start - self._tail_start:start - self._tail_start + length]
        problem = None
        for attempt in range(3):
            if attempt:
                time.sleep(2 ** (attempt - 1))
            response = self.open_range(start, length)
            try:
                return self._body(response, length)
            except (requests.RequestException, _Incomplete) as exc:
                problem = exc
            finally:
                response.close()
        raise RuntimeError(f"{self.url}: could not read bytes {start}-{start + length - 1} ({problem})")


def download_range(remote: RemoteFile, start: int, length: int, dest, *, tries: int = 5, chunk: int = 1 << 20) -> bool:
    """Download bytes start .. start + length - 1 of a remote file to `dest`.

    Like sources.download for a piece of a file: streamed to `dest` + ".part"
    and renamed when all `length` bytes are there; a ".part" left by an
    interrupted run, or by a connection that dropped mid-body, is continued
    from where it stopped, up to `tries` times. Returns False without a
    request when `dest` is already complete."""
    dest = Path(dest)
    if dest.exists():
        if dest.stat().st_size != length:
            raise RuntimeError(f"{dest} has {dest.stat().st_size:,} bytes, not the {length:,} expected; delete it")
        return False
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    problem = "no attempt made"
    for attempt in range(max(1, int(tries))):
        if attempt:
            time.sleep(2 ** (attempt - 1))
        have = part.stat().st_size if part.exists() else 0
        if have > length:  # not a piece of this range
            part.unlink()
            have = 0
        if have < length:
            response = remote.open_range(start + have, length - have)
            try:
                with open(part, "ab" if have else "wb") as f:
                    for block in response.iter_content(chunk):
                        f.write(block)
                        remote.bytes_received += len(block)
            except requests.RequestException as exc:
                problem = f"connection lost: {exc}"
                continue
            finally:
                response.close()
            have = part.stat().st_size
        if have == length:
            part.replace(dest)
            return True
        problem = f"got {have:,} of {length:,} bytes"
    raise RuntimeError(f"{remote.url}: range download failed after {tries} attempts ({problem})")


def inflate_entry(entry: ZipEntry, packed, dest, *, chunk: int = 1 << 20) -> dict:
    """Write the entry's uncompressed bytes to `dest` from `packed`, the file
    holding its bytes as stored in the archive, and check them against the
    directory: the size and the CRC-32 must both match, or nothing is left
    at `dest` and ValueError is raised.

    Output is produced a few megabytes at a time and stops the moment it
    exceeds the size the directory gives, so a corrupt or hostile stream
    cannot fill the disk. Returns {"bytes", "crc32" (8 hex digits),
    "sha256"} of the file written."""
    if entry.flags & 1:
        raise ValueError(f"{entry.name}: the entry is encrypted")
    if entry.method not in (STORED, DEFLATED):
        raise ValueError(f"{entry.name}: compression method {entry.method} is not supported (stored and deflate are)")
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # -15: a raw deflate stream, as zip stores it (no zlib header or checksum)
    inflater = zlib.decompressobj(-15) if entry.method == DEFLATED else None
    crc, size, digest, problem = 0, 0, hashlib.sha256(), None

    def pieces():
        with open(packed, "rb") as source:
            for block in iter(lambda: source.read(chunk), b""):
                if inflater is None:
                    yield block
                    continue
                if inflater.eof:
                    raise ValueError("bytes left over after the end of the compressed data")
                # At most 4 * chunk bytes of output per call; what the call
                # did not get to is handed back in unconsumed_tail. Once the
                # stream has ended, anything after it is in unused_data (and
                # stays in unconsumed_tail too, so the loop must stop here)
                while block and not inflater.eof:
                    yield inflater.decompress(block, 4 * chunk)
                    block = inflater.unconsumed_tail
        if inflater is not None and not inflater.eof:
            yield inflater.flush()

    try:
        with open(part, "wb") as out:
            for piece in pieces():
                size += len(piece)
                if size > entry.size:
                    raise ValueError(f"inflates to more than the {entry.size:,} bytes the zip directory gives")
                crc = zlib.crc32(piece, crc)
                digest.update(piece)
                out.write(piece)
        if inflater is not None and not inflater.eof:
            problem = "the compressed data is incomplete"
        elif inflater is not None and inflater.unused_data:
            problem = "bytes left over after the end of the compressed data"
        elif size != entry.size:
            problem = f"{size:,} bytes, the zip directory says {entry.size:,}"
        elif crc != entry.crc32:
            problem = f"CRC-32 is {crc:08x}, the zip directory says {entry.crc32:08x}"
    except (ValueError, zlib.error) as exc:
        problem = str(exc)
    if problem:
        part.unlink(missing_ok=True)
        raise ValueError(f"{entry.name}: {problem}")
    part.replace(dest)
    return {"bytes": size, "crc32": f"{crc:08x}", "sha256": digest.hexdigest()}


def file_checks(path, chunk: int = 1 << 20) -> dict:
    """{"bytes", "crc32" (8 hex digits), "sha256"} of a file on disk, in the
    form inflate_entry returns."""
    crc, size, digest = 0, 0, hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            size += len(block)
            crc = zlib.crc32(block, crc)
            digest.update(block)
    return {"bytes": size, "crc32": f"{crc:08x}", "sha256": digest.hexdigest()}


def fetch_zip_entry(url: str, entry_name: str, dest) -> dict:
    """Get one file out of a remote zip archive to `dest`, downloading only
    the archive's directory and that entry's own bytes.

    The entry's name comes from the caller and `dest` is the caller's path:
    nothing in the archive decides where anything is written. A file already
    at `dest` is checked against the directory (size and CRC-32) instead of
    being downloaded again, and refused if it differs. The compressed bytes
    go to `dest` + ".deflate" (resumable), are inflated and verified
    (inflate_entry), and are removed once `dest` is complete; if verification
    fails they are downloaded once more from scratch, since a ".part" left
    by an older run could belong to an earlier version of the archive.

    Returns what the manifest needs to say where the file came from."""
    dest = Path(dest)
    remote = RemoteFile(url)
    entries = zip_directory(remote.read, remote.size)
    entry = find_entry(entries, entry_name)
    info = {
        "url": url,
        "entry": entry.name,
        "zip_bytes": remote.size,
        "zip_last_modified": remote.last_modified,
        "zip_etag": remote.etag,
        "zip_entries": len(entries),
        "local_header_offset": entry.header_offset,
        "compression": {STORED: "stored", DEFLATED: "deflate"}.get(entry.method, str(entry.method)),
        "compressed_bytes": entry.compressed_size,
    }
    expected = {"bytes": entry.size, "crc32": f"{entry.crc32:08x}"}
    if dest.exists():
        found = file_checks(dest)
        if {k: found[k] for k in expected} != expected:
            raise RuntimeError(f"{dest} ({found['bytes']:,} bytes, CRC-32 {found['crc32']}) is not the archive's "
                               f"{entry.name} ({entry.size:,} bytes, CRC-32 {entry.crc32:08x}); delete it to "
                               "download it again")
        return {**info, **found, "http_requests": remote.requests, "http_bytes": remote.bytes_received}
    header = remote.read(entry.header_offset, _LOCAL.size + len(entry.raw_name))
    data_at = entry_data_start(entry, header)
    packed = dest.with_name(dest.name + (".deflate" if entry.method == DEFLATED else ".stored"))
    for last in (False, True):
        download_range(remote, data_at, entry.compressed_size, packed)
        try:
            written = inflate_entry(entry, packed, dest)
            break
        except ValueError:
            packed.unlink(missing_ok=True)
            if last:
                raise
    packed.unlink()
    return {**info, "data_offset": data_at, **written, "http_requests": remote.requests,
            "http_bytes": remote.bytes_received}


# --------------------------------------------------------------------------
# 2. The county file and the area's clip
# --------------------------------------------------------------------------


def path(cfg: dict) -> Path:
    """data/raw/<area>_landcover.tif"""
    return sources.RAW / f"{cfg['name']}_landcover.tif"


def _manifest() -> dict:
    return json.loads(sources.MANIFEST.read_text()) if sources.MANIFEST.exists() else {}


def county_file(url: str = URL, entry_name: str = ENTRY) -> tuple[Path, dict]:
    """The county GeoTIFF in data/raw/cache/landcover/, downloaded out of
    the EPA zip if it is not there (fetch_zip_entry), and its manifest entry.

    A cached file whose SHA-256 is the one the manifest recorded for this
    url and entry is used without any request. A cached file the manifest
    does not know is checked against the zip's directory first."""
    dest = sources.RAW / "cache" / "landcover" / entry_name.rsplit("/", 1)[-1]
    key = f"cache/landcover/{dest.name}"
    known = _manifest().get(key)
    if dest.exists() and known and known.get("url") == url and _names(known.get("entry", ""), entry_name):
        if known.get("sha256") == sources.sha256_file(dest):
            print(f"{key}: in the cache, SHA-256 as recorded")
            return dest, known
    info = fetch_zip_entry(url, entry_name, dest)
    entry = {
        "description": "EPA EnviroAtlas High-Resolution (1 Meter) Land Cover, Pennsylvania 2022: the Delaware "
                       "County GeoTIFF, taken out of the multi-county zip by HTTP range requests (the zip's "
                       "central directory, then this entry's bytes only) and checked against the directory's "
                       "size and CRC-32",
        **info,
        "vintage": VINTAGE,
        "license": LICENSE,
        "credit": CREDIT,
    }
    sources.record(key, entry)
    print(f"{key}: {info['bytes']:,} bytes ({info['compressed_bytes']:,} compressed), CRC-32 {info['crc32']} "
          f"verified, {info['http_requests']} requests")
    return dest, entry


def _metres_per_unit(crs) -> float:
    from pyproj import CRS

    return CRS.from_user_input(crs).axis_info[0].unit_conversion_factor


def _outline(x0: float, y0: float, x1: float, y1: float, points: int = 33):
    """x, y along the outline of a rectangle, `points` to a side: its edges
    are curves once projected, so the corners alone do not bound it."""
    t = np.linspace(0.0, 1.0, points)
    x = np.concatenate([x0 + (x1 - x0) * t, np.full(points, x1), x1 - (x1 - x0) * t, np.full(points, x0)])
    y = np.concatenate([np.full(points, y0), y0 + (y1 - y0) * t, np.full(points, y1), y1 - (y1 - y0) * t])
    return x, y


def clip_window(transform, width: int, height: int, crs, bbox_wgs84, margin_m: float):
    """(col_off, row_off, cols, rows): the pixels of a raster that cover a
    lon/lat box (working frame) and `margin_m` of ground on every side of
    it, cut to the raster.

    The margin is measured on the ground, along east and north: the box's
    bounding rectangle in local metres is grown by `margin_m` on each side,
    its outline is taken to the raster's projection (pure projection), and
    the window is the pixel-aligned rectangle around that. The EPA grid is
    turned 12 degrees against north here, so a margin counted along the
    grid's own axes would fall short at the corners. A local-metre grid over
    the box grown by up to `margin_m` therefore finds a cell everywhere."""
    from .projection import LocalFrame

    frame = LocalFrame(bbox_wgs84)
    e, n = frame.to_local(*_outline(*bbox_wgs84))
    lon, lat = frame.to_wgs84(*_outline(min(e) - margin_m, min(n) - margin_m, max(e) + margin_m, max(n) + margin_m))
    x, y = datum.from_lonlat(lon, lat, crs)
    inverse = ~transform
    cols = inverse.a * x + inverse.b * y + inverse.c
    rows = inverse.d * x + inverse.e * y + inverse.f
    col0, col1 = max(0, int(np.floor(cols.min()))), min(width, int(np.ceil(cols.max())))
    row0, row1 = max(0, int(np.floor(rows.min()))), min(height, int(np.ceil(rows.max())))
    if col1 <= col0 or row1 <= row0:
        raise ValueError(f"the area {list(bbox_wgs84)} lies outside the land-cover raster")
    return col0, row0, col1 - col0, row1 - row0


def clip(src_path, dest, bbox_wgs84, margin_m: float = CLIP_MARGIN_M) -> dict:
    """Cut the part of a land-cover GeoTIFF that covers a lon/lat box plus
    `margin_m` and write it to `dest`: same projection, same pixel grid,
    same codes and nodata value, DEFLATE-compressed. Nothing is resampled.
    Returns the window, bounds and pixel counts for the manifest."""
    import rasterio
    from rasterio.windows import Window

    dest = Path(dest)
    with rasterio.open(src_path) as src:
        if src.count != 1 or src.dtypes[0] != "uint8":
            raise ValueError(f"{src_path}: expected one uint8 band, found {src.count} of {src.dtypes}")
        col0, row0, cols, rows = clip_window(src.transform, src.width, src.height, src.crs, bbox_wgs84, margin_m)
        window = Window(col0, row0, cols, rows)
        data = src.read(1, window=window)
        transform = src.window_transform(window)
        profile = {"driver": "GTiff", "dtype": "uint8", "count": 1, "width": cols, "height": rows, "crs": src.crs,
                   "transform": transform, "nodata": src.nodata, "compress": "deflate", "zlevel": 9, "tiled": True,
                   "blockxsize": 256, "blockysize": 256}
        try:
            colormap = src.colormap(1)
        except ValueError:  # the band has no colour table
            colormap = None
        part = dest.with_name(dest.name + ".part")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(part, "w", **profile) as out:
            out.write(data, 1)
            if colormap:
                out.write_colormap(1, colormap)
        part.replace(dest)
        authority = src.crs.to_authority()
        counts = np.bincount(data.ravel(), minlength=256)
        west, north = transform.c, transform.f
        return {
            "crs": ":".join(authority) if authority else src.crs.to_wkt(),
            "pixel_size": [abs(transform.a), abs(transform.e)],
            "source_size_px": [src.width, src.height],
            "window": {"col_off": col0, "row_off": row0, "width": cols, "height": rows},
            # [west, south, east, north] in the raster's projection
            "bounds": [round(v, 3) for v in (west, north + rows * transform.e, west + cols * transform.a, north)],
            "nodata": None if src.nodata is None else int(src.nodata),
            "class_pixels": {str(code): int(n) for code, n in enumerate(counts) if n},
        }


def fetch(cfg: dict, margin_m: float = CLIP_MARGIN_M) -> Path:
    """data/raw/<area>_landcover.tif: the land cover over the area's fetch
    extent (projection.render_extent_wgs84) plus `margin_m`, in the source's
    own projection and codes. Downloads the county file on first use
    (county_file), records both files in the manifest, and like every raw
    file is written once: an existing file is skipped, or refused if it was
    cut for another extent.

    The ground the frames see must lie inside the county file. If it does
    not (an area on the county line), nothing is kept and RuntimeError says
    so: a mask with a silent hole would lose trees and lawns there."""
    out = path(cfg)
    extent = render_extent_wgs84(cfg)
    if sources.already_fetched(out.name, extent):
        return out
    county, origin = county_file()
    info = clip(county, out, extent, margin_m)
    covered = coverage(read(out), render_ground_polygon(cfg))
    if covered < 0.995:
        out.unlink()
        raise RuntimeError(
            f"{county.name} covers only {100 * covered:.1f}% of the ground the frames of {cfg['name']} see: the "
            "area reaches past this county's file, and its neighbour's would have to be added")
    sources.record(out.name, {
        "description": "Land cover at 1 m (tree canopy, low vegetation, impervious classes, open water): EPA "
                       "EnviroAtlas High-Resolution (1 Meter) Land Cover, Pennsylvania 2022, Delaware County "
                       f"file, clipped to the fetch extent plus {margin_m:g} m on every side; projection, pixel "
                       "grid and class codes unchanged",
        "url": origin["url"],
        "entry": origin["entry"],
        "input": {"file": f"cache/landcover/{county.name}", "bytes": origin["bytes"], "crc32": origin["crc32"],
                  "sha256": origin["sha256"], "compressed_bytes": origin["compressed_bytes"],
                  "zip_bytes": origin["zip_bytes"], "zip_last_modified": origin["zip_last_modified"]},
        "bbox_wgs84": list(extent),
        "margin_m": margin_m,
        **info,
        "coordinates": "the raster's own NAD83 Albers grid; pixelmedia.landcover brings it into the working "
                       "frame with pixelmedia.datum.to_lonlat / from_lonlat (map projection only, no datum "
                       "transformation)",
        "classes": {str(code): name for code, name in CLASSES.items()},
        "ground_polygon_coverage": round(covered, 4),
        "bytes": out.stat().st_size,
        "sha256": sources.sha256_file(out),
        "vintage": VINTAGE,
        "license": LICENSE,
        "credit": CREDIT,
    })
    print(f"{out.name}: {info['window']['width']} x {info['window']['height']} px, {out.stat().st_size:,} bytes")
    return out


# --------------------------------------------------------------------------
# 3. Reading it, and its classes in the pipeline's coordinates
# --------------------------------------------------------------------------


class LandCover(NamedTuple):
    """A land-cover raster in memory."""

    data: np.ndarray  # uint8 class codes, [row, col], row 0 at the top (north) edge of the grid
    transform: object  # affine.Affine: (col, row) pixel corner -> x, y in `crs`
    crs: object  # rasterio CRS of the grid (ESRI:102039 for the EPA file)
    nodata: int | None


def read(src) -> LandCover:
    """The land cover of an area (a config dict: data/raw/<area>_landcover.tif)
    or of a GeoTIFF path, with the transform and CRS that place it."""
    import rasterio

    p = path(src) if isinstance(src, dict) else Path(src)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run scripts/04s_fetch_landcover.py")
    with rasterio.open(p) as ds:
        if ds.count != 1 or ds.dtypes[0] != "uint8":
            raise ValueError(f"{p}: expected one uint8 band, found {ds.count} of {ds.dtypes}")
        nodata = None if ds.nodata is None else int(ds.nodata)
        return LandCover(ds.read(1), ds.transform, ds.crs, nodata)


def sample(lc: LandCover, lon, lat) -> np.ndarray:
    """The class code at each lon/lat (working frame): the value of the cell
    the point falls in, which is nearest-neighbour resampling. Points outside
    the raster get its nodata value (15). The result has the shape of the
    inputs."""
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    x, y = datum.from_lonlat(np.atleast_1d(lon), np.atleast_1d(lat), lc.crs)
    inverse = ~lc.transform
    col = np.floor(inverse.a * x + inverse.b * y + inverse.c).astype(np.int64)
    row = np.floor(inverse.d * x + inverse.e * y + inverse.f).astype(np.int64)
    rows, cols = lc.data.shape
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    out = np.full(col.shape, NODATA if lc.nodata is None else lc.nodata, dtype=lc.data.dtype)
    out[inside] = lc.data[row[inside], col[inside]]
    return out.reshape(np.broadcast(lon, lat).shape)


def grid_shape(bounds_local, res_m: float) -> tuple[int, int]:
    """(rows, cols) of the local grid over (e0, n0, e1, n1): the LiDAR
    grid's rule (lidar.dsm_from_las)."""
    e0, n0, e1, n1 = bounds_local
    return int(np.ceil((n1 - n0) / res_m)), int(np.ceil((e1 - e0) / res_m))


_GRID_CACHE: dict = {}


def class_grid_local(cfg: dict, res_m: float, bounds_local, lc: LandCover | None = None) -> np.ndarray:
    """The land cover resampled (nearest neighbour) onto a grid in the
    area's local metres: uint8 class codes, [row, col], row 0 at the north
    edge. With `bounds_local` = (e0, n0, e1, n1), cell (r, c) spans east
    e0 + c * res_m to e0 + (c + 1) * res_m and north n1 - (r + 1) * res_m to
    n1 - r * res_m, and there are ceil((n1 - n0) / res_m) rows and
    ceil((e1 - e0) / res_m) columns. That is the LiDAR grid's convention
    (pixelmedia.lidar: origin = (e0, n1)), so with the same bounds and
    resolution the two arrays line up cell for cell. Cells outside the
    raster hold its nodata value (15).

    Each cell takes the class at its centre: centre -> lon/lat with the
    area's LocalFrame -> the raster's projection (datum.from_lonlat, a map
    projection only) -> the raster cell it falls in. The transform is done
    for every cell, not interpolated; the full 0.5 m grid of the Media
    extent (26 million cells) takes 6 to 10 s.

    Without `lc` the area's file is read, and the last grid is kept: a
    second call for the same file, bounds and resolution (another class mask
    of the same grid) costs nothing. The array is read-only for that reason;
    copy it to change it."""
    key = None
    if lc is None:
        p = path(cfg)
        stat = p.stat() if p.exists() else None
        key = (str(p), stat and stat.st_mtime_ns, stat and stat.st_size, tuple(cfg.get("projection_origin") or ()),
               tuple(cfg["bbox_wgs84"]), float(res_m), tuple(float(v) for v in bounds_local))
        if key in _GRID_CACHE:
            return _GRID_CACHE[key]
        lc = read(cfg)
    frame = local_frame(cfg)
    e0, _, _, n1 = bounds_local
    rows, cols = grid_shape(bounds_local, res_m)
    out = np.empty((rows, cols), dtype=lc.data.dtype)
    east = e0 + (np.arange(cols) + 0.5) * res_m
    step = max(1, 2_000_000 // max(cols, 1))  # rows per pass: a few tens of MB of coordinates at a time
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        north = n1 - (np.arange(r0, r1) + 0.5) * res_m
        e, n = np.meshgrid(east, north)
        lon, lat = frame.to_wgs84(e.ravel(), n.ravel())
        out[r0:r1] = sample(lc, lon, lat).reshape(r1 - r0, cols)
    if key is not None:
        out.flags.writeable = False
        _GRID_CACHE.clear()
        _GRID_CACHE[key] = out
    return out


def _codes(classes) -> np.ndarray:
    """Class codes as a uint8 array, from one code or several."""
    return np.atleast_1d(np.asarray(classes if isinstance(classes, (int, np.integer)) else list(classes),
                                    dtype=np.uint8))


def class_mask_local(cfg: dict, classes, res_m: float, bounds_local, lc: LandCover | None = None) -> np.ndarray:
    """True where the land cover is one of `classes` (codes; e.g. CANOPY, or
    [LOW_VEGETATION]), on the local-metre grid class_grid_local describes:
    [row, col], row 0 at the north edge, the LiDAR grid's convention. Cells
    outside the raster are False."""
    return np.isin(class_grid_local(cfg, res_m, bounds_local, lc), _codes(classes))


def class_polygons(lc: LandCover, classes, min_area_m2: float = 0.0, *, connectivity: int = 4) -> list:
    """[(polygon, area_m2)]: the outline of every connected patch of cells
    whose class is one of `classes`, as shapely polygons in lon/lat (working
    frame), holes included, with the patch's area.

    Vectorised on the raster's own grid (rasterio.features.shapes), so an
    outline follows the cell edges exactly; its corners are then unprojected
    (datum.to_lonlat). The area is measured on that grid, which for the EPA
    raster is an equal-area projection in metres: it is the true ground
    area, and a multiple of the 1 m2 cell. Patches smaller than
    `min_area_m2` are left out.

    `connectivity` 4 (the default) joins cells that share an edge, and every
    polygon is then a valid simple polygon. 8 also joins cells that touch at
    a corner; such a patch comes back as one polygon whose outline touches
    itself there."""
    import shapely
    from rasterio.features import shapes
    from shapely.geometry import shape

    mask = np.isin(lc.data, _codes(classes))
    unit = _metres_per_unit(lc.crs)

    def unproject(coords):
        lon, lat = datum.to_lonlat(coords[:, 0], coords[:, 1], lc.crs)
        return np.column_stack([lon, lat])

    out = []
    for geometry, _ in shapes(mask.astype(np.uint8), mask=mask, connectivity=connectivity, transform=lc.transform):
        patch = shape(geometry)
        area = patch.area * unit * unit
        if area >= min_area_m2:
            out.append((shapely.transform(patch, unproject), float(area)))
    return out


def polygons(cfg: dict, classes, min_area_m2: float = 0.0) -> list:
    """Shapely polygons in lon/lat (working frame) around every patch of the
    area's land cover whose class is one of `classes` and whose area is at
    least `min_area_m2` (see class_polygons, which also returns the areas)."""
    return [polygon for polygon, _ in class_polygons(read(cfg), classes, min_area_m2)]


def class_counts(lc: LandCover, region=None) -> dict[int, int]:
    """{class code: cells}, over the whole raster or over the cells whose
    centre lies inside `region`, a shapely (multi)polygon in lon/lat
    (working frame). One cell of the EPA raster is 1 m2."""
    data = lc.data
    if region is not None:
        import shapely
        from rasterio.features import geometry_mask

        def project(coords):
            return np.column_stack(datum.from_lonlat(coords[:, 0], coords[:, 1], lc.crs))

        inside = geometry_mask([shapely.transform(region, project)], out_shape=data.shape, transform=lc.transform,
                               invert=True)
        data = data[inside]
    counts = np.bincount(data.ravel(), minlength=256)
    return {int(code): int(n) for code, n in enumerate(counts) if n}


def coverage(lc: LandCover, region) -> float:
    """The share of `region` (a shapely (multi)polygon in lon/lat) that the
    raster covers with classified cells: about 1.0 when the region lies
    inside the data, less when it reaches past the raster's edge or into
    its no-data cells. Counted in cells against the region's area on the
    raster's grid, so it is exact to about the region's outline (a tenth of
    a percent for the ground of a map)."""
    import shapely

    def project(coords):
        return np.column_stack(datum.from_lonlat(coords[:, 0], coords[:, 1], lc.crs))

    cell_area = abs(lc.transform.a * lc.transform.e - lc.transform.b * lc.transform.d)
    wanted = shapely.transform(region, project).area / cell_area
    counts = class_counts(lc, region)
    classified = sum(n for code, n in counts.items() if code != (NODATA if lc.nodata is None else lc.nodata))
    return classified / wanted if wanted else 0.0


def shares(counts: dict[int, int], nodata: int | None = NODATA) -> dict[int, float]:
    """{class code: share of the classified cells} from class_counts."""
    total = sum(n for code, n in counts.items() if code != nodata)
    return {code: n / total for code, n in counts.items() if code != nodata} if total else {}


def quicklook(cfg: dict, res_m: float = 1.0, outlines=(), lc: LandCover | None = None):
    """A north-up picture of the area's land cover for checking by eye: one
    pixel per `res_m` of ground over the fetch extent, coloured by class
    (COLORS), beside a legend that names every class and gives its share
    inside the first outline (of the whole clip without outlines).

    `outlines` is a list of (label, shapely (multi)polygon in lon/lat, RGB
    line colour, line width in px), drawn in order over a dark casing so
    the line shows on light and dark classes alike. Returns a PIL image."""
    import shapely
    from PIL import Image, ImageDraw, ImageFont

    lc = lc or read(cfg)
    frame = local_frame(cfg)
    west, south, east, north = render_extent_wgs84(cfg)
    e, n = frame.to_local([west, east, east, west], [south, south, north, north])
    bounds = (min(e), min(n), max(e), max(n))
    grid = class_grid_local(cfg, res_m, bounds, lc)
    palette = np.empty((256, 3), dtype=np.uint8)
    palette[:] = COLORS[NODATA]
    for code, colour in COLORS.items():
        palette[code] = colour
    rows, cols = grid.shape
    # Text is always in these inks, never in a class colour
    ink, muted, paper = (11, 11, 11), (82, 81, 78), (252, 252, 251)
    panel, pad = 700, 28
    image = Image.new("RGB", (cols + panel, max(rows, 900)), paper)
    image.paste(Image.fromarray(palette[grid]), (0, 0))
    draw = ImageDraw.Draw(image)

    def font(size):
        try:
            return ImageFont.load_default(size)
        except TypeError:  # Pillow before 10.1: one fixed-size default font
            return ImageFont.load_default()

    def cased_line(points, colour, width):
        draw.line(points, fill=ink, width=width + 4, joint="curve")
        draw.line(points, fill=tuple(colour), width=width, joint="curve")

    def to_px(coords):
        le, ln = frame.to_local(coords[:, 0], coords[:, 1])
        return np.column_stack([(np.asarray(le) - bounds[0]) / res_m, (bounds[3] - np.asarray(ln)) / res_m])

    for _, geometry, colour, width in outlines:
        shown = shapely.transform(geometry, to_px)
        for polygon in getattr(shown, "geoms", [shown]):
            for ring in (polygon.exterior, *polygon.interiors):
                cased_line([tuple(p) for p in np.asarray(ring.coords)], colour, width)
    # The lines may run past the map's right edge: clear the legend's panel again
    draw.rectangle([cols, 0, cols + panel, image.height], fill=paper)

    x, right, y = cols + pad, cols + panel - pad, pad
    draw.text((x, y), f"{cfg.get('label', cfg['name'])}: land cover", fill=ink, font=font(30))
    y += 46
    for line in ("U.S. EPA EnviroAtlas, 1 m, Pennsylvania 2022", f"North is up; one pixel is {res_m:g} m"):
        draw.text((x, y), line, fill=muted, font=font(20))
        y += 28
    region = outlines[0] if outlines else None
    part = shares(class_counts(lc, region[1] if region else None), lc.nodata)
    y += 20
    draw.text((x, y), "class", fill=muted, font=font(20))
    draw.text((right, y), f"share inside the {region[0] if region else 'clip'}", fill=muted, font=font(20), anchor="ra")
    y += 36
    for code, name in CLASSES.items():
        draw.rectangle([x, y, x + 34, y + 26], fill=COLORS[code], outline=muted)
        draw.text((x + 48, y), f"{code}  {name}", fill=ink, font=font(21))
        draw.text((right, y), f"{100 * part.get(code, 0.0):.2f} %", fill=ink, font=font(21), anchor="ra")
        y += 38
    y += 8
    draw.text((x + 48, y), "All tree canopy (3, 10, 11, 12)", fill=ink, font=font(21))
    draw.text((right, y), f"{100 * sum(part.get(code, 0.0) for code in CANOPY):.2f} %", fill=ink, font=font(21),
              anchor="ra")
    y += 60
    for label, _, colour, width in outlines:
        cased_line([(x, y + 13), (x + 34, y + 13)], colour, width)
        draw.text((x + 48, y), label, fill=ink, font=font(21))
        y += 38
    return image
