"""Land cover (pixelmedia.landcover) and the "nature" fetch scripts that
build on it or sit beside it: 04s (land cover), 04 (water from land cover),
02 (the empty tree file), 04i (pools) and 04j (parks).

Three parts, as in the module: one entry out of a remote zip (the directory
parser on archives built in memory, zip64 included, the range requests
against a small stand-in server, the CRC check); the county file and the
clip; the classes on a local grid and as polygons, on small synthetic
rasters in the real projection.

No network and no real data."""

import hashlib
import importlib.util
import io
import json
import struct
import zipfile
import zlib

import numpy as np
import pytest
import requests
from pyproj import Transformer
from shapely.geometry import Polygon, shape

from pixelmedia import datum, landcover, privacy, projection, sources, waterpaint
from pixelmedia import water as water_reader
from pixelmedia.projection import REPO_ROOT

ALBERS = "ESRI:102039"
ORIGIN = (-75.3889, 39.9208)  # Media's projection origin
# A small unclipped area around it: one config for every test
CFG = {
    "name": "t",
    "label": "Test area",
    "bbox_wgs84": [-75.3899, 39.9202, -75.3879, 39.9214],
    "projection_origin": list(ORIGIN),
    "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024},
    "max_height_m": 20,
}


def _script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """A real request from this file would be a bug in a test: make it fail loudly."""

    class _Closed:
        headers = {}

        def get(self, *args, **kwargs):
            raise AssertionError("a test tried to reach the network")

        post = get

    monkeypatch.setattr(sources, "session", _Closed())


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """A temporary data/raw; no sleeping; nothing kept from another test."""
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(sources, "MANIFEST", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(landcover.time, "sleep", lambda s: None)
    monkeypatch.setattr(landcover, "_GRID_CACHE", {})
    return tmp_path


def _manifest(raw):
    return json.loads((raw / "MANIFEST.json").read_text())


# =========================================================================
# 1. The zip directory
# =========================================================================

FILES = [
    # 60,000 bytes of 16 values: deflates to about half, like a land-cover raster
    ("top/PA_LandCover/dela_42045_landcover_2022.tif",
     np.random.default_rng(42).integers(0, 16, 60000, dtype=np.uint8).tobytes()),
    ("top/PA_LandCover/ches_42029_landcover_2022.tif", b"chester " * 500),
    ("top/readme ü.txt", b"stored as it is"),
    ("top/empty", b""),
]
ENTRY = "PA_LandCover/dela_42045_landcover_2022.tif"


def _zip(files=FILES, comment=b"", stored=("top/readme ü.txt",)) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files:
            z.writestr(name, data, zipfile.ZIP_STORED if name in stored else zipfile.ZIP_DEFLATED)
        z.comment = comment
    return buf.getvalue()


def _reader(data, calls=None):
    def read(start, length):
        if calls is not None:
            calls.append((start, length))
        assert 0 <= start and start + length <= len(data), "read past the end of the archive"
        return data[start:start + length]

    return read


def _same_as_zipfile(entries, data):
    reference = zipfile.ZipFile(io.BytesIO(data)).infolist()
    assert len(entries) == len(reference)
    for e, r in zip(entries, reference):
        assert (e.name, e.method, e.crc32, e.compressed_size, e.size, e.header_offset) == (
            r.filename, r.compress_type, r.CRC, r.compress_size, r.file_size, r.header_offset)


def test_directory_of_a_plain_zip_matches_zipfile_and_costs_one_read():
    data, calls = _zip(), []
    entries = landcover.zip_directory(_reader(data, calls), len(data))
    _same_as_zipfile(entries, data)
    assert calls == [(0, len(data))]  # the whole (small) file is the tail
    assert {e.method for e in entries} == {landcover.STORED, landcover.DEFLATED}
    assert entries[2].name == "top/readme ü.txt" and entries[2].raw_name == "top/readme ü.txt".encode()


def test_directory_outside_the_tail_is_read_separately():
    data, calls = _zip(), []
    entries = landcover.zip_directory(_reader(data, calls), len(data), tail_bytes=64)
    _same_as_zipfile(entries, data)
    assert calls[0] == (len(data) - 64, 64) and len(calls) == 2  # the tail, then the directory
    directory_at, directory_size = calls[1]
    assert data[directory_at:directory_at + 4] == b"PK\x01\x02"
    assert directory_at + directory_size == len(data) - 22


def test_end_record_is_found_behind_a_comment():
    comment = b"EPA EnviroAtlas, 98 counties"
    data = _zip(comment=comment)
    _same_as_zipfile(landcover.zip_directory(_reader(data), len(data)), data)
    # a tail that holds just the end record and its comment is enough
    _same_as_zipfile(landcover.zip_directory(_reader(data), len(data), tail_bytes=22 + len(comment)), data)
    with pytest.raises(ValueError, match="no end-of-central-directory"):
        landcover.zip_directory(_reader(data), len(data), tail_bytes=22 + len(comment) - 1)


def test_end_record_is_not_confused_with_a_comment_that_imitates_it():
    # The comment holds a complete fake end record ("an empty archive"). Only the real record's
    # comment length reaches exactly to the end of the file. (zipfile itself takes the fake one
    # and lists no entries, so the reference here is the same archive without the comment.)
    fake = b"PK\x05\x06" + bytes(18)
    data, plain = _zip(comment=b"see " + fake + b" and more"), _zip()
    assert data.count(b"PK\x05\x06") == 2 and zipfile.ZipFile(io.BytesIO(data)).infolist() == []
    entries = landcover.zip_directory(_reader(data), len(data))
    assert entries == landcover.zip_directory(_reader(plain), len(plain)) and len(entries) == len(FILES)


def test_zip64_archive_written_by_zipfile(monkeypatch):
    # zipfile switches to zip64 records past these limits; lowering them gives real zip64
    # structures (extra fields, zip64 end record and locator) in a small archive
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1000)
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 3)
    data = _zip()
    monkeypatch.undo()
    # a zip64 end record and its locator sit in front of the plain end record ...
    assert data[-22 - 20:-22 - 16] == b"PK\x06\x07" and data[-22 - 20 - 56:-22 - 20 - 52] == b"PK\x06\x06"
    # ... and the first entry's 32-bit size fields are full: its sizes are in a zip64 extra field
    directory_at = zipfile.ZipFile(io.BytesIO(data)).start_dir
    assert struct.unpack_from("<II", data, directory_at + 20) == (0xFFFFFFFF, 0xFFFFFFFF)
    entries = landcover.zip_directory(_reader(data), len(data))
    _same_as_zipfile(entries, data)
    assert entries[0].size == 60000
    _same_as_zipfile(landcover.zip_directory(_reader(data), len(data), tail_bytes=30), data)


GIB = 1 << 30


def _sparse_zip64():
    """The directory of an archive of more than 12 GiB, built by hand, with
    a reader over its few real bytes: an entry that starts past 4 GiB, whose
    sizes and offset are only in its zip64 extra field."""
    near = (b"small.txt", 0, 0x11111111, 9, 9)
    far_offset, far_packed, far_size = 5 * GIB + 123, 5 * GIB + 7, 6 * GIB + 1
    directory_at = 12 * GIB

    def central(name, method, crc, packed, size, offset, extra=b""):
        return struct.pack("<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 45, 45, 0x800, method, 0, 0, crc, packed, size,
                           len(name), len(extra), 0, 0, 0, 0, offset) + name + extra

    timestamp = struct.pack("<HHB4s", 0x5455, 5, 1, b"\0\0\0\0")  # an unrelated extra field in front
    zip64 = struct.pack("<HHQQQ", 1, 24, far_size, far_packed, far_offset)
    directory = (central(near[0], 0, near[2], near[3], near[4], near[1])
                 + central(b"big/far.bin", 8, 0x22222222, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, timestamp + zip64))
    end64_at = directory_at + len(directory)
    end64 = struct.pack("<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, 2, 2, len(directory), directory_at)
    locator = struct.pack("<4sIQI", b"PK\x06\x07", 0, end64_at, 1)
    end = struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    pieces = {directory_at: directory + end64 + locator + end}
    size = directory_at + len(pieces[directory_at])

    def read(start, length):
        out = bytearray(length)  # everything else is zeros: file data nobody should need
        for at, piece in pieces.items():
            lo, hi = max(start, at), min(start + length, at + len(piece))
            if lo < hi:
                out[lo - start:hi - start] = piece[lo - at:hi - at]
        return bytes(out)

    return read, size, (far_offset, far_packed, far_size)


def test_zip64_values_beyond_4_gib():
    read, size, (far_offset, far_packed, far_size) = _sparse_zip64()
    assert size > 12 * GIB
    small, far = landcover.zip_directory(read, size)
    assert (small.name, small.header_offset, small.size, small.crc32) == ("small.txt", 0, 9, 0x11111111)
    assert far.name == "big/far.bin" and far.method == landcover.DEFLATED and far.crc32 == 0x22222222
    assert (far.header_offset, far.compressed_size, far.size) == (far_offset, far_packed, far_size)
    assert far.header_offset > 0xFFFFFFFF  # nothing was cut to 32 bits
    # ... and the data starts after a local header with its own extra field (20 bytes here)
    local = struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 45, 0, 8, 0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF, 11, 20)
    assert landcover.entry_data_start(far, local + b"big/far.bin") == far_offset + 30 + 11 + 20


def test_zip64_entry_without_its_extra_field_is_an_error():
    header = struct.pack("<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 45, 45, 0, 8, 0, 0, 1, 0xFFFFFFFF, 5, 1, 0, 0, 0, 0, 0,
                         0) + b"a"
    with pytest.raises(ValueError, match="zip64"):
        landcover.parse_central_directory(header, 1)
    short = struct.pack("<HHI", 1, 4, 7)  # a zip64 field too short for a 64-bit size
    header = struct.pack("<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 45, 45, 0, 8, 0, 0, 1, 0xFFFFFFFF, 5, 1, len(short), 0,
                         0, 0, 0, 0) + b"a" + short
    with pytest.raises(ValueError, match="too short"):
        landcover.parse_central_directory(header, 1)


def test_what_is_not_a_readable_zip_is_refused():
    with pytest.raises(ValueError, match="not a zip archive"):
        landcover.zip_directory(_reader(b"short"), 5)
    junk = b"x" * 5000
    with pytest.raises(ValueError, match="no end-of-central-directory"):
        landcover.zip_directory(_reader(junk), len(junk))
    data = _zip()
    with pytest.raises(ValueError, match="no entry header"):
        landcover.parse_central_directory(data[:200], 2)  # the start of the file is not a directory
    end = len(data) - 22
    multi = data[:end + 4] + struct.pack("<H", 1) + data[end + 6:]  # "this is disk 1"
    with pytest.raises(ValueError, match="multi-disk"):
        landcover.zip_directory(_reader(multi), len(multi))
    directory_at = struct.unpack_from("<I", data, end + 16)[0]
    with pytest.raises(ValueError, match="cut off|no entry header"):
        landcover.parse_central_directory(data[directory_at:directory_at + 60], len(FILES))


def test_find_entry_by_path_inside_the_top_folder():
    entries = landcover.zip_directory(_reader(_zip()), len(_zip()))
    assert landcover.find_entry(entries, ENTRY).name == "top/" + ENTRY
    assert landcover.find_entry(entries, "top/" + ENTRY).name == "top/" + ENTRY  # the full path works too
    with pytest.raises(LookupError) as err:
        landcover.find_entry(entries, "PA_LandCover/dela_42045_landcover_2021.tif")
    assert "top/PA_LandCover/dela_42045_landcover_2022.tif" in str(err.value)  # the near miss is named
    with pytest.raises(LookupError, match="not in the archive"):
        landcover.find_entry(entries, "landcover_2022.tif")  # a name is matched whole, not by its ending
    twice = entries + [entries[0]._replace(name="other/" + ENTRY)]
    with pytest.raises(LookupError, match="matches 2 entries"):
        landcover.find_entry(twice, ENTRY)


def test_data_start_comes_from_the_local_header():
    # force_zip64 gives the local header an extra field the directory's copy lacks,
    # so the data does not start where the directory alone would suggest
    buf = io.BytesIO()
    payload = b"payload " * 40
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        with z.open("a/b.bin", "w", force_zip64=True) as f:
            f.write(payload)
    data = buf.getvalue()
    (entry,) = landcover.zip_directory(_reader(data), len(data))
    start = landcover.entry_data_start(entry, data[:30 + len(entry.raw_name)])
    assert start == 30 + len(entry.raw_name) + 20  # 20 bytes of zip64 extra field in the local header
    assert zlib.decompress(data[start:start + entry.compressed_size], -15) == payload
    with pytest.raises(ValueError, match="no local file header"):
        landcover.entry_data_start(entry, data[1:60])
    with pytest.raises(ValueError, match="is not 'a/b.bin'"):
        landcover.entry_data_start(entry._replace(raw_name=b"a/c.bin"), data[:60])


# =========================================================================
# Range requests: a stand-in server for sources.get_with_retry
# =========================================================================


class _Body:
    """A streamed response; with `drop_after` the connection dies once that
    many bytes have arrived."""

    def __init__(self, status, body, headers, drop_after=None):
        self.status_code, self.body, self.headers, self.drop_after = status, body, headers, drop_after
        self.closed, self.read = False, 0

    def iter_content(self, chunk):
        body = self.body if self.drop_after is None else self.body[:self.drop_after]
        for i in range(0, len(body), chunk):
            self.read += len(body[i:i + chunk])
            yield body[i:i + chunk]
        if self.drop_after is not None:
            raise requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead")

    def close(self):
        self.closed = True


class _Server:
    """One file behind HTTP: answers `Range: bytes=a-b` and `bytes=-n` with
    206, honours If-Range, and can be told to misbehave. `drops` maps a
    request's number (0 is the first) to the bytes after which its
    connection dies."""

    def __init__(self, data, etag='"v1"', ranges=True, drops=None, small_as_200=False):
        self.data, self.etag, self.ranges, self.drops = data, etag, ranges, dict(drops or {})
        self.small_as_200 = small_as_200
        self.requests, self.responses = [], []

    def __call__(self, url, params=None, **kw):
        headers = dict(kw.get("headers") or {})
        assert kw.get("stream") is True, "bodies must be streamed, never read blindly"
        number = len(self.requests)
        self.requests.append(headers)
        total = len(self.data)
        base = {"ETag": self.etag, "Last-Modified": "Wed, 09 Jul 2025 14:09:34 GMT", "Content-Type": "application/zip"}
        stale = "If-Range" in headers and headers["If-Range"] != self.etag
        spec = headers["Range"].split("=")[1]
        if spec.startswith("-"):
            a, b = max(0, total - int(spec[1:])), total - 1
            whole = a == 0 and self.small_as_200
        else:
            a, b = (int(v) for v in spec.split("-"))
            b, whole = min(b, total - 1), False
        if not self.ranges or stale or whole:
            response = _Body(200, self.data, {**base, "Content-Length": str(total)})
        else:
            response = _Body(206, self.data[a:b + 1], {**base, "Content-Range": f"bytes {a}-{b}/{total}",
                                                       "Content-Length": str(b - a + 1)}, self.drops.get(number))
        self.responses.append(response)
        return response

    def ranges_asked(self):
        return [h["Range"] for h in self.requests]


@pytest.fixture
def serve(raw, monkeypatch):
    def install(data, **kw):
        server = _Server(data, **kw)
        monkeypatch.setattr(sources, "get_with_retry", server)
        return server

    return install


URL = "https://example.test/landcover.zip"
PAYLOAD = dict(FILES)["top/" + ENTRY]


def _big_zip():
    """The test archive behind more than a tail's worth of other data, so
    the entry is not simply part of the first response."""
    filler = np.random.default_rng(0).integers(0, 256, 3 * landcover.TAIL_BYTES, dtype=np.uint8).tobytes()
    return _zip(FILES + [("top/WV_LandCover/filler.tif", filler)], stored=("top/WV_LandCover/filler.tif",))


def test_remote_file_reads_ranges_and_keeps_the_tail(serve):
    data = _big_zip()
    server = serve(data)
    remote = landcover.RemoteFile(URL)
    assert remote.size == len(data) and remote.etag == '"v1"' and remote.validator == '"v1"'
    assert server.ranges_asked() == [f"bytes=-{landcover.TAIL_BYTES}"]
    assert server.requests[0]["Accept-Encoding"] == "identity" and "If-Range" not in server.requests[0]
    assert remote.read(len(data) - 100, 100) == data[-100:]  # from the kept tail: no request
    assert remote.read(10, 0) == b"" and len(server.requests) == 1
    assert remote.read(5, 40) == data[5:45]
    assert server.ranges_asked()[-1] == "bytes=5-44" and server.requests[-1]["If-Range"] == '"v1"'
    assert remote.requests == 2 and remote.bytes_received == landcover.TAIL_BYTES + 40
    assert all(r.closed for r in server.responses)


def test_remote_file_falls_back_to_the_date_for_a_weak_etag(serve):
    serve(_zip(), etag='W/"weak"')
    remote = landcover.RemoteFile(URL)
    assert remote.validator == "Wed, 09 Jul 2025 14:09:34 GMT"


def test_a_server_without_range_support_is_refused_unread(serve):
    server = serve(_big_zip(), ranges=False)
    with pytest.raises(RuntimeError, match="does not answer range requests"):
        landcover.RemoteFile(URL)
    (response,) = server.responses
    assert response.read == 0 and response.closed  # the 400 kB "whole file" was never downloaded


def test_a_small_file_answered_whole_is_accepted(serve):
    data = _zip()
    serve(data, small_as_200=True)
    remote = landcover.RemoteFile(URL)
    assert remote.size == len(data) and remote.read(0, len(data)) == data


def test_a_file_replaced_between_requests_is_noticed(serve):
    server = serve(_big_zip())
    remote = landcover.RemoteFile(URL)
    server.etag = '"v2"'  # republished: If-Range no longer matches, the server sends the new file whole
    with pytest.raises(RuntimeError, match="has changed since it was opened"):
        remote.read(0, 30)
    assert server.responses[-1].read == 0 and server.responses[-1].closed


def test_fetch_zip_entry_downloads_only_the_directory_and_the_entry(serve, raw):
    data = _big_zip()
    server = serve(data)
    dest = raw / "cache" / "county.tif"
    info = landcover.fetch_zip_entry(URL, ENTRY, dest)
    assert dest.read_bytes() == PAYLOAD
    reference = zipfile.ZipFile(io.BytesIO(data)).getinfo("top/" + ENTRY)
    assert info["entry"] == "top/" + ENTRY and info["url"] == URL
    assert info["bytes"] == len(PAYLOAD) and info["compressed_bytes"] == reference.compress_size
    assert info["crc32"] == f"{zlib.crc32(PAYLOAD):08x}" and info["sha256"] == hashlib.sha256(PAYLOAD).hexdigest()
    assert info["zip_bytes"] == len(data) and info["zip_entries"] == len(FILES) + 1 and info["zip_etag"] == '"v1"'
    assert info["compression"] == "deflate" and info["local_header_offset"] == reference.header_offset
    # three requests: the tail (with the directory), the local header, the entry's bytes
    name_len = len(("top/" + ENTRY).encode())
    start = reference.header_offset + 30 + name_len
    assert info["data_offset"] == start and info["http_requests"] == 3
    assert server.ranges_asked() == [
        f"bytes=-{landcover.TAIL_BYTES}",
        f"bytes={reference.header_offset}-{reference.header_offset + 30 + name_len - 1}",
        f"bytes={start}-{start + reference.compress_size - 1}",
    ]
    assert info["http_bytes"] == landcover.TAIL_BYTES + 30 + name_len + reference.compress_size
    assert info["http_bytes"] < len(data) / 2  # far less than the archive
    assert sorted(p.name for p in dest.parent.iterdir()) == ["county.tif"]  # no .deflate or .part left


def test_fetch_zip_entry_carries_on_after_a_dropped_connection(serve, raw):
    data = _big_zip()
    server = serve(data, drops={2: 1000})  # the entry's bytes: the connection dies after 1,000 of them
    reference = zipfile.ZipFile(io.BytesIO(data)).getinfo("top/" + ENTRY)
    start = reference.header_offset + 30 + len(("top/" + ENTRY).encode())
    end = start + reference.compress_size - 1
    info = landcover.fetch_zip_entry(URL, ENTRY, raw / "county.tif")
    assert (raw / "county.tif").read_bytes() == PAYLOAD and info["http_requests"] == 4
    # continued from byte 1,000 of the entry, not started again
    assert server.ranges_asked()[2:] == [f"bytes={start}-{end}", f"bytes={start + 1000}-{end}"]
    assert info["http_bytes"] == landcover.TAIL_BYTES + (start - reference.header_offset) + reference.compress_size
    assert all(r.closed for r in server.responses)


def test_opening_survives_a_dropped_connection(serve):
    data = _big_zip()
    server = serve(data, drops={0: 5000, 1: 70000})  # the first two answers break off
    remote = landcover.RemoteFile(URL)
    assert remote.size == len(data) and len(server.requests) == 3
    assert remote.read(len(data) - 22, 22) == data[-22:]
    server.drops = {3: 10, 4: 10, 5: 10}
    with pytest.raises(RuntimeError, match="could not read bytes 0-99"):
        remote.read(0, 100)  # three tries, then it stops
    assert len(server.requests) == 6
    serve(data, drops={0: 1, 1: 1, 2: 1})
    with pytest.raises(RuntimeError, match="could not read the end of the file"):
        landcover.RemoteFile(URL)


def test_download_range_resumes_a_part_file(serve, raw):
    data = bytes(range(256)) * 600
    server = serve(data)
    remote = landcover.RemoteFile(URL, tail_bytes=1000)
    dest = raw / "piece.bin"
    (raw / "piece.bin.part").write_bytes(data[5000:9000])  # an earlier run got 4,000 bytes
    assert landcover.download_range(remote, 5000, 20000, dest) is True
    assert dest.read_bytes() == data[5000:25000] and not (raw / "piece.bin.part").exists()
    assert server.ranges_asked()[-1] == "bytes=9000-24999"
    before = len(server.requests)
    assert landcover.download_range(remote, 5000, 20000, dest) is False and len(server.requests) == before
    with pytest.raises(RuntimeError, match="delete it"):
        landcover.download_range(remote, 5000, 123, dest)  # a file of another length is in the way


def test_download_range_gives_up_after_its_tries(serve, raw):
    data = bytes(range(256)) * 600
    server = serve(data, drops={1: 1000, 2: 1000, 3: 1000})  # request 0 opens the file
    remote = landcover.RemoteFile(URL, tail_bytes=1000)
    with pytest.raises(RuntimeError, match="range download failed after 3 attempts"):
        landcover.download_range(remote, 0, 100000, raw / "piece.bin", tries=3)
    assert server.ranges_asked()[1:] == ["bytes=0-99999", "bytes=1000-99999", "bytes=2000-99999"]
    assert not (raw / "piece.bin").exists()
    assert (raw / "piece.bin.part").read_bytes() == data[:3000]  # kept for the next run to continue


def test_a_corrupt_download_fails_the_crc_check_and_leaves_nothing(serve, raw):
    data = bytearray(_big_zip())
    reference = zipfile.ZipFile(io.BytesIO(bytes(data))).getinfo("top/" + ENTRY)
    start = reference.header_offset + 30 + len(("top/" + ENTRY).encode())
    data[start + reference.compress_size // 2] ^= 0x5A  # one damaged byte inside the entry
    server = serve(bytes(data))
    dest = raw / "county.tif"
    with pytest.raises(ValueError, match="top/PA_LandCover/dela_42045"):
        landcover.fetch_zip_entry(URL, ENTRY, dest)
    assert list(raw.iterdir()) == []  # neither the file, nor a .part, nor the compressed bytes
    # the entry's bytes were downloaded twice: the first failure could have been a stale .part
    wanted = f"bytes={start}-{start + reference.compress_size - 1}"
    assert server.ranges_asked().count(wanted) == 2


def test_a_stale_part_file_is_replaced_by_a_fresh_download(serve, raw):
    data = _big_zip()
    server = serve(data)
    reference = zipfile.ZipFile(io.BytesIO(data)).getinfo("top/" + ENTRY)
    dest = raw / "county.tif"
    # an older run left the first bytes of some other version of the entry
    (raw / "county.tif.deflate.part").write_bytes(b"\xff" * (reference.compress_size // 3))
    info = landcover.fetch_zip_entry(URL, ENTRY, dest)
    assert dest.read_bytes() == PAYLOAD and info["crc32"] == f"{zlib.crc32(PAYLOAD):08x}"
    assert len(server.requests) == 4  # tail, header, the rest of the stale part, then the whole entry


def test_a_file_already_there_is_checked_not_downloaded(serve, raw):
    data = _big_zip()
    server = serve(data)
    dest = raw / "county.tif"
    dest.write_bytes(PAYLOAD)
    info = landcover.fetch_zip_entry(URL, ENTRY, dest)
    assert info["sha256"] == hashlib.sha256(PAYLOAD).hexdigest() and len(server.requests) == 1  # the directory only
    dest.write_bytes(PAYLOAD[:-1] + b"?")
    with pytest.raises(RuntimeError, match="is not the archive's"):
        landcover.fetch_zip_entry(URL, ENTRY, dest)
    assert dest.read_bytes() == PAYLOAD[:-1] + b"?"  # refused, not overwritten


# ------------------------------------------------------------------ inflate


def _entry(payload, method=landcover.DEFLATED, **changes):
    packer = zlib.compressobj(9, zlib.DEFLATED, -15)
    packed = packer.compress(payload) + packer.flush() if method == landcover.DEFLATED else payload
    entry = landcover.ZipEntry("x/file.bin", b"x/file.bin", method, 0, zlib.crc32(payload), len(packed),
                               len(payload), 0)
    return entry._replace(**changes), packed


def test_inflate_checks_size_and_crc(tmp_path):
    payload = np.random.default_rng(1).integers(0, 7, 300000, dtype=np.uint8).tobytes()
    entry, packed = _entry(payload)
    src, dest = tmp_path / "in.deflate", tmp_path / "out.bin"
    src.write_bytes(packed)
    info = landcover.inflate_entry(entry, src, dest, chunk=4096)  # many small blocks
    assert dest.read_bytes() == payload
    assert info == {"bytes": len(payload), "crc32": f"{zlib.crc32(payload):08x}",
                    "sha256": hashlib.sha256(payload).hexdigest()}
    assert landcover.file_checks(dest) == info

    for wrong, message in (
        (entry._replace(crc32=entry.crc32 ^ 1), "CRC-32"),
        (entry._replace(size=entry.size + 1), "the zip directory says"),
        (entry._replace(size=entry.size - 1), "inflates to more than"),
    ):
        dest.unlink(missing_ok=True)
        with pytest.raises(ValueError, match=message):
            landcover.inflate_entry(wrong, src, dest, chunk=4096)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["in.deflate"]  # no file, no .part


def test_inflate_refuses_damaged_streams(tmp_path):
    payload = bytes(range(256)) * 400
    entry, packed = _entry(payload)
    src, dest = tmp_path / "in.deflate", tmp_path / "out.bin"
    for damaged, message in (
        (packed[:-10], "incomplete"),
        (packed + b"more", "left over"),
        (packed + b"m" * 9000, "left over"),  # the surplus arrives in a block of its own
        (b"\xff\xff" + packed, "x/file.bin"),  # not a deflate stream at all
    ):
        src.write_bytes(damaged)
        with pytest.raises(ValueError, match=message):
            landcover.inflate_entry(entry, src, dest, chunk=4096)
        assert not dest.exists() and not (tmp_path / "out.bin.part").exists()


def test_inflate_stops_a_stream_that_grows_past_its_declared_size(tmp_path):
    # 50 MB of zeros deflate to 50 kB; the directory claims 1,000 bytes
    bomb = bytes(50_000_000)
    entry, packed = _entry(bomb, size=1000)
    assert len(packed) < 60_000
    (tmp_path / "in").write_bytes(packed)
    with pytest.raises(ValueError, match="inflates to more than the 1,000 bytes"):
        landcover.inflate_entry(entry, tmp_path / "in", tmp_path / "out", chunk=1 << 16)
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.part").exists()


def test_stored_entries_and_unsupported_ones(tmp_path):
    payload = b"exactly as stored" * 100
    entry, packed = _entry(payload, method=landcover.STORED)
    (tmp_path / "in").write_bytes(packed)
    assert landcover.inflate_entry(entry, tmp_path / "in", tmp_path / "out")["bytes"] == len(payload)
    assert (tmp_path / "out").read_bytes() == payload
    with pytest.raises(ValueError, match="encrypted"):
        landcover.inflate_entry(entry._replace(flags=1), tmp_path / "in", tmp_path / "out2")
    with pytest.raises(ValueError, match="method 12"):
        landcover.inflate_entry(entry._replace(method=12), tmp_path / "in", tmp_path / "out2")


# =========================================================================
# 2 and 3. Rasters: a synthetic land cover in the real projection
# =========================================================================


def _centre_xy():
    x, y = datum.from_lonlat(*ORIGIN, ALBERS)
    return round(x), round(y)


def _write(path, data, west, north, nodata=landcover.NODATA):
    """A GeoTIFF like the EPA's: uint8, 1 m cells, ESRI:102039, top-left corner at (west, north)."""
    import rasterio
    from rasterio.transform import Affine

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype="uint8",
                       crs=ALBERS, transform=Affine(1, 0, west, 0, -1, north), nodata=nodata, compress="lzw") as ds:
        ds.write(data, 1)
    return path


def _noise(rows, cols, seed=0):
    """Every cell its own class, so nearest-neighbour sampling is checked cell by cell."""
    codes = np.array(list(landcover.CLASSES), dtype=np.uint8)
    return codes[np.random.default_rng(seed).integers(0, len(codes), (rows, cols))]


@pytest.fixture
def area(raw):
    """The test area's land cover: 300 x 260 m of noise centred on the origin."""
    cx, cy = _centre_xy()
    data = _noise(260, 300)
    _write(landcover.path(CFG), data, cx - 150, cy + 130)
    return data, cx - 150, cy + 130


def test_classes_and_groups():
    assert landcover.CLASSES == {
        1: "Water", 3: "Tree Canopy", 4: "Scrub/Shrub", 5: "Low Vegetation", 6: "Barren",
        7: "Impervious Structures", 8: "Other Impervious", 9: "Impervious Roads",
        10: "Tree Canopy over Impervious Structures", 11: "Tree Canopy over Other Impervious",
        12: "Tree Canopy over Impervious Roads"}
    assert landcover.CANOPY == (3, 10, 11, 12) and landcover.NODATA == 15
    assert (landcover.WATER, landcover.LOW_VEGETATION, landcover.STRUCTURES, landcover.ROADS) == (1, 5, 7, 9)
    assert set(landcover.COLORS) == set(landcover.CLASSES) | {landcover.NODATA}
    assert len(set(landcover.COLORS.values())) == len(landcover.COLORS)  # no two classes share a colour


def test_read_returns_the_raster_with_its_transform(area, raw):
    data, west, north = area
    lc = landcover.read(CFG)
    assert lc.data.dtype == np.uint8 and np.array_equal(lc.data, data)
    assert tuple(lc.transform)[:6] == (1.0, 0.0, west, 0.0, -1.0, north)
    assert lc.crs.to_authority() == ("ESRI", "102039") and lc.nodata == 15
    values, transform, crs, nodata = landcover.read(landcover.path(CFG))  # a path works too, and it unpacks
    assert np.array_equal(values, data) and nodata == 15
    with pytest.raises(FileNotFoundError, match="04s_fetch_landcover"):
        landcover.read({**CFG, "name": "nowhere"})


def test_sample_takes_the_cell_a_point_falls_in(area):
    data, west, north = area
    lc = landcover.read(CFG)
    rows, cols = np.array([0, 5, 100, 259]), np.array([0, 17, 250, 299])
    # anywhere inside a cell, not only its centre
    for dx, dy in ((0.5, 0.5), (0.02, 0.02), (0.98, 0.98)):
        lon, lat = datum.to_lonlat(west + cols + dx, north - rows - dy, ALBERS)
        assert np.array_equal(landcover.sample(lc, lon, lat), data[rows, cols])
    lon, lat = datum.to_lonlat(west + 17.5, north - 5.5, ALBERS)
    one = landcover.sample(lc, lon, lat)  # scalars in, a 0-d array out
    assert one.shape == () and int(one) == data[5, 17]
    # outside the raster on each side: no data
    lon, lat = datum.to_lonlat([west - 0.5, west + 300.5, west + 5, west + 5], [north - 5, north - 5, north + 0.5,
                                                                              north - 260.5], ALBERS)
    assert landcover.sample(lc, lon, lat).tolist() == [15, 15, 15, 15]
    grid = landcover.sample(lc, np.full((2, 3), lon[0]), np.full((2, 3), lat[0]))
    assert grid.shape == (2, 3)


def _expected_grid(data, west, north, res, bounds):
    """The same resampling written out independently: each local cell's
    centre through the area's frame and a plain NAD83 -> Albers projection."""
    frame = projection.local_frame(CFG)
    e0, n0, e1, n1 = bounds
    rows, cols = int(np.ceil((n1 - n0) / res)), int(np.ceil((e1 - e0) / res))
    e, n = np.meshgrid(e0 + (np.arange(cols) + 0.5) * res, n1 - (np.arange(rows) + 0.5) * res)
    lon, lat = frame.to_wgs84(e, n)
    # EPSG:4269 is NAD83 lon/lat, the geographic CRS of ESRI:102039: no datum change on this path
    x, y = Transformer.from_crs("EPSG:4269", ALBERS, always_xy=True).transform(lon, lat)
    col, row = np.floor(x - west).astype(int), np.floor(north - y).astype(int)
    inside = (row >= 0) & (row < data.shape[0]) & (col >= 0) & (col < data.shape[1])
    out = np.full((rows, cols), 15, dtype=np.uint8)
    out[inside] = data[row[inside], col[inside]]
    return out


@pytest.mark.parametrize("res", [0.5, 1.0, 2.0])
def test_class_grid_on_the_local_grid(area, res):
    data, west, north = area
    bounds = (-100.0, -80.0, 90.25, 70.0)  # not a whole number of cells: the grid rounds up, like the LiDAR grid
    grid = landcover.class_grid_local(CFG, res, bounds)
    assert grid.dtype == np.uint8
    assert grid.shape == landcover.grid_shape(bounds, res) == (int(np.ceil(150 / res)), int(np.ceil(190.25 / res)))
    assert np.array_equal(grid, _expected_grid(data, west, north, res, bounds))
    assert not (grid == 15).any()  # all inside the raster


def test_class_mask_is_true_for_the_classes_asked(area):
    data, west, north = area
    bounds = (-60.0, -50.0, 60.0, 50.0)
    expected = _expected_grid(data, west, north, 0.5, bounds)
    canopy = landcover.class_mask_local(CFG, landcover.CANOPY, 0.5, bounds)
    assert canopy.dtype == bool and canopy.shape == (200, 240)
    assert np.array_equal(canopy, np.isin(expected, [3, 10, 11, 12]))
    assert 0.25 < canopy.mean() < 0.5  # 4 of the 11 classes of the noise
    lawn = landcover.class_mask_local(CFG, [landcover.LOW_VEGETATION], 0.5, bounds)
    assert np.array_equal(lawn, expected == 5)
    assert np.array_equal(landcover.class_mask_local(CFG, landcover.WATER, 0.5, bounds), expected == 1)  # one code
    assert not (canopy & lawn).any()


def test_local_grid_puts_row_zero_north_and_a_landmark_where_the_lidar_grid_has_it(raw):
    # One cell of water at a known place in local metres; everything else lawn
    cx, cy = _centre_xy()
    data = np.full((400, 400), landcover.LOW_VEGETATION, dtype=np.uint8)
    east, north_m = 62.3, 105.9  # east and north of the origin: far from any symmetry
    lon, lat = projection.local_frame(CFG).to_wgs84(east, north_m)
    x, y = datum.from_lonlat(lon, lat, ALBERS)
    col, row = int(np.floor(x - (cx - 200))), int(np.floor((cy + 200) - y))
    data[row - 1:row + 2, col - 1:col + 2] = landcover.WATER  # 3 x 3 m around the point
    _write(landcover.path(CFG), data, cx - 200, cy + 200)
    bounds, res = (-120.0, -110.0, 130.0, 140.0), 0.5
    water = landcover.class_mask_local(CFG, [landcover.WATER], res, bounds)
    e0, n0, e1, n1 = bounds
    # lidar.dsm_from_las: col = (e - e0) / res, row = (n1 - n) / res
    r, c = int((n1 - north_m) / res), int((east - e0) / res)
    assert water[r, c]
    rr, cc = np.nonzero(water)
    assert 30 <= len(rr) <= 42  # 9 m2 in 0.25 m2 cells
    assert abs(rr.mean() - r) < 2.5 and abs(cc.mean() - c) < 2.5
    assert r < water.shape[0] / 2 and c > water.shape[1] / 2  # north of centre is the upper half, east the right
    # The Albers grid is turned 12.4 degrees here: a point 100 m due north in local metres lies
    # 21.5 m west of grid north. A resampler that took the raster for north-up would miss by that.
    lon2, lat2 = projection.local_frame(CFG).to_wgs84(0.0, 100.0)
    x0, y0 = datum.from_lonlat(*ORIGIN, ALBERS)
    x2, y2 = datum.from_lonlat(lon2, lat2, ALBERS)
    assert x2 - x0 == pytest.approx(-21.5, abs=0.3) and y2 - y0 == pytest.approx(98.5, abs=0.5)


def test_cells_outside_the_raster_are_no_data_and_false(area):
    data, west, north = area
    bounds = (-400.0, -30.0, 400.0, 30.0)  # far wider than the 300 m raster
    grid = landcover.class_grid_local(CFG, 2.0, bounds)
    assert (grid[:, :20] == 15).all() and (grid[:, -20:] == 15).all() and (grid[:, 180:220] != 15).all()
    everything = landcover.class_mask_local(CFG, list(landcover.CLASSES), 2.0, bounds)
    assert not everything[:, :20].any() and everything[:, 180:220].all()


def test_the_last_grid_is_kept_and_follows_the_file(area, raw):
    data, west, north = area
    bounds = (-50.0, -50.0, 50.0, 50.0)
    first = landcover.class_grid_local(CFG, 1.0, bounds)
    assert landcover.class_grid_local(CFG, 1.0, bounds) is first  # a second mask of the same grid is free
    assert not first.flags.writeable
    with pytest.raises(ValueError):
        first[0, 0] = 1  # shared with the next caller: copy it to change it
    assert landcover.class_grid_local(CFG, 1.0, (-50.0, -50.0, 50.0, 40.0)) is not first
    # a new file under the same name is read again
    cx, cy = _centre_xy()
    _write(landcover.path(CFG), np.full((260, 300), 7, dtype=np.uint8), cx - 150, cy + 130)
    assert (landcover.class_grid_local(CFG, 1.0, bounds) == 7).all()
    # a raster handed in is used as it is, and the result is the caller's own
    lc = landcover.read(CFG)
    own = landcover.class_grid_local(CFG, 1.0, bounds, lc)
    assert own.flags.writeable and (own == 7).all()


# ------------------------------------------------------------------ polygons


def _shapes_raster(raw):
    """Lawn with a few water bodies: a 3 x 4 block, a single cell, two cells
    touching at a corner, and a 5 x 5 ring around a dry cell."""
    cx, cy = _centre_xy()
    data = np.full((60, 80), landcover.LOW_VEGETATION, dtype=np.uint8)
    data[10:13, 20:24] = landcover.WATER  # 12 m2
    data[30, 5] = landcover.WATER  # 1 m2
    data[40, 40] = data[41, 41] = landcover.WATER  # a diagonal pair
    data[20:25, 50:55] = landcover.WATER
    data[22, 52] = landcover.LOW_VEGETATION  # ring: 24 m2 with a hole
    data[5:8, 60:70] = landcover.TREE_CANOPY
    _write(landcover.path(CFG), data, cx - 40, cy + 30)
    return data, cx - 40, cy + 30


def test_polygons_follow_the_cells(raw):
    data, west, north = _shapes_raster(raw)
    lc = landcover.read(CFG)
    patches = landcover.class_polygons(lc, [landcover.WATER])
    assert sorted(area for _, area in patches) == [1.0, 1.0, 1.0, 12.0, 24.0]  # the diagonal pair is two patches
    assert all(p.geom_type == "Polygon" and p.is_valid for p, _ in patches)
    block = next(p for p, area in patches if area == 12.0)
    # its corners are the cell corners, unprojected: columns 20-24, rows 10-13
    lon, lat = datum.to_lonlat([west + 20, west + 24, west + 24, west + 20], [north - 10, north - 10, north - 13,
                                                                           north - 13], ALBERS)
    assert block.equals_exact(Polygon(zip(lon, lat)), 1e-9) or block.equals(Polygon(zip(lon, lat)))
    assert -75.3895 < block.centroid.x < -75.3885 and 39.9205 < block.centroid.y < 39.9212  # lon/lat near the origin
    ring = next(p for p, area in patches if area == 24.0)
    assert len(ring.interiors) == 1  # the dry cell is a hole, and the area leaves it out


def test_polygon_area_filter_and_connectivity(raw):
    _shapes_raster(raw)
    lc = landcover.read(CFG)
    assert sorted(a for _, a in landcover.class_polygons(lc, [landcover.WATER], 12.0)) == [12.0, 24.0]
    assert landcover.class_polygons(lc, [landcover.WATER], 25.0) == []
    eight = landcover.class_polygons(lc, [landcover.WATER], connectivity=8)
    assert sorted(a for _, a in eight) == [1.0, 2.0, 12.0, 24.0]  # corner-touching cells are one patch
    both = landcover.class_polygons(lc, [landcover.WATER, landcover.TREE_CANOPY], 10.0)
    assert sorted(a for _, a in both) == [12.0, 24.0, 30.0]
    assert landcover.class_polygons(lc, [landcover.ROADS]) == []


def test_polygons_for_an_area_are_lon_lat_shapes(raw):
    _shapes_raster(raw)
    found = landcover.polygons(CFG, [landcover.WATER], 10.0)
    assert len(found) == 2 and all(isinstance(p, Polygon) for p in found)
    # true ground area from the lon/lat outline, via the local frame: the 12 m2 and 24 m2 bodies
    frame = projection.local_frame(CFG)

    def ground_area(p):
        rings = [Polygon(zip(*frame.to_local(*np.asarray(r.coords).T))) for r in (p.exterior, *p.interiors)]
        return rings[0].area - sum(r.area for r in rings[1:])

    assert sorted(round(ground_area(p), 2) for p in found) == pytest.approx([12.0, 24.0], abs=0.02)
    assert landcover.polygons(CFG, [landcover.WATER], 100.0) == []


def test_class_counts_whole_and_inside_a_region(raw):
    data, west, north = _shapes_raster(raw)
    lc = landcover.read(CFG)
    counts = landcover.class_counts(lc)
    assert counts == {1: 39, 3: 30, 5: 60 * 80 - 69} and sum(counts.values()) == data.size
    # a region around the 3 x 4 block, half a cell wider on each side: exactly its 12 cells and a rim of lawn
    lon, lat = datum.to_lonlat([west + 19.4, west + 24.6, west + 24.6, west + 19.4],
                               [north - 9.4, north - 9.4, north - 13.6, north - 13.6], ALBERS)
    inside = landcover.class_counts(lc, Polygon(zip(lon, lat)))
    assert inside == {1: 12, 5: 18}  # cells counted by their centres: 6 x 5 cells
    part = landcover.shares(inside)
    assert part == {1: 0.4, 5: 0.6}
    assert landcover.shares({1: 1, 5: 3, 15: 96}) == {1: 0.25, 5: 0.75}  # no-data cells are not part of the whole
    assert landcover.shares({}) == {}


# ------------------------------------------------------------------ the clip


def test_clip_window_covers_the_box_and_the_margin(raw):
    import rasterio

    cx, cy = _centre_xy()
    county = _write(raw / "county.tif", _noise(1500, 1600, seed=3), cx - 800, cy + 750)
    bbox = CFG["bbox_wgs84"]  # about 171 x 133 m
    with rasterio.open(county) as src:
        grid = (src.transform, src.width, src.height, src.crs)
        col0, row0, cols, rows = landcover.clip_window(*grid, bbox, 100.0)
        tight = landcover.clip_window(*grid, bbox, 0.0)
        with pytest.raises(ValueError, match="outside the land-cover raster"):
            landcover.clip_window(*grid, [-74.0, 40.5, -73.99, 40.51], 100.0)
        assert landcover.clip_window(*grid, bbox, 5000.0) == (0, 0, 1600, 1500)  # cut to the raster
    # The Albers grid is turned 12.4 degrees: the box alone needs about 196 x 167 cells
    assert (tight[2], tight[3]) == pytest.approx((196, 167), abs=3)
    # ... and 100 m of ground on every side needs 100 * (cos + sin) = 119 more cells each way,
    # not 100: a margin counted along the grid's axes would be short at the corners
    assert (cols - tight[2], rows - tight[3]) == pytest.approx((238, 238), abs=3)
    # every point of the box grown by 100 m (east and north, on the ground) is inside the window
    frame = projection.local_frame(CFG)
    w, s, e, n = bbox
    ce, cn = frame.to_local([w, e], [s, n])
    ee, nn = np.meshgrid(np.linspace(ce[0] - 100, ce[1] + 100, 60), np.linspace(cn[0] - 100, cn[1] + 100, 60))
    x, y = datum.from_lonlat(*frame.to_wgs84(ee, nn), ALBERS)
    px, py = x - (cx - 800), (cy + 750) - y
    assert px.min() >= col0 and px.max() <= col0 + cols and py.min() >= row0 and py.max() <= row0 + rows
    assert px.min() - col0 < 2 and col0 + cols - px.max() < 2  # and the window is no larger than that needs
    assert py.min() - row0 < 2 and row0 + rows - py.max() < 2


def test_clip_keeps_grid_codes_and_nodata(raw):
    import rasterio

    cx, cy = _centre_xy()
    data = _noise(1500, 1600, seed=3)
    data[700:720, 780:800] = landcover.NODATA
    county = _write(raw / "county.tif", data, cx - 800, cy + 750)
    out = raw / "clip.tif"
    info = landcover.clip(county, out, CFG["bbox_wgs84"], 100.0)
    win = info["window"]
    with rasterio.open(out) as ds:
        got = ds.read(1)
        assert ds.crs.to_authority() == ("ESRI", "102039") and ds.nodata == 15 and ds.dtypes == ("uint8",)
        assert ds.profile["compress"] == "deflate" and ds.res == (1.0, 1.0)
        # same grid: the clip's corner is a cell corner of the county file
        assert (ds.transform.c, ds.transform.f) == (cx - 800 + win["col_off"], cy + 750 - win["row_off"])
    assert got.shape == (win["height"], win["width"])
    assert np.array_equal(got, data[win["row_off"]:win["row_off"] + win["height"],
                                    win["col_off"]:win["col_off"] + win["width"]])  # no cell changed
    assert info["crs"] == "ESRI:102039" and info["pixel_size"] == [1.0, 1.0] and info["nodata"] == 15
    assert info["source_size_px"] == [1600, 1500]
    assert info["bounds"] == [cx - 800 + win["col_off"], cy + 750 - win["row_off"] - win["height"],
                              cx - 800 + win["col_off"] + win["width"], cy + 750 - win["row_off"]]
    assert sum(info["class_pixels"].values()) == got.size and info["class_pixels"]["15"] == 400
    assert not (raw / "clip.tif.part").exists()


def _county(raw, monkeypatch, size=(2400, 2400), seed=5):
    """A stand-in county file and county_file() that returns it without any request."""
    cx, cy = _centre_xy()
    county = _write(raw / "cache" / "landcover" / "county.tif", _noise(*size, seed=seed), cx - size[1] // 2,
                    cy + size[0] // 2)
    origin = {"url": URL, "entry": "top/" + ENTRY, "bytes": county.stat().st_size, "crc32": "0badf00d",
              "sha256": sources.sha256_file(county), "compressed_bytes": 1234, "zip_bytes": 99999,
              "zip_last_modified": "Wed, 09 Jul 2025 14:09:34 GMT"}
    monkeypatch.setattr(landcover, "county_file", lambda: (county, origin))
    return county, origin


def test_fetch_writes_the_clip_and_its_provenance(raw, monkeypatch, capsys):
    import rasterio

    county, origin = _county(raw, monkeypatch)
    out = landcover.fetch(CFG)
    assert out == raw / "t_landcover.tif" == landcover.path(CFG)
    extent = projection.render_extent_wgs84(CFG)
    entry = _manifest(raw)["t_landcover.tif"]
    assert entry["bbox_wgs84"] == pytest.approx(list(extent)) and entry["margin_m"] == 100.0
    assert entry["url"] == URL and entry["entry"] == "top/" + ENTRY
    assert entry["input"] == {"file": "cache/landcover/county.tif", "bytes": origin["bytes"], "crc32": "0badf00d",
                              "sha256": origin["sha256"], "compressed_bytes": 1234, "zip_bytes": 99999,
                              "zip_last_modified": "Wed, 09 Jul 2025 14:09:34 GMT"}
    assert entry["crs"] == "ESRI:102039" and entry["nodata"] == 15 and entry["pixel_size"] == [1.0, 1.0]
    assert entry["bytes"] == out.stat().st_size and entry["sha256"] == sources.sha256_file(out)
    assert entry["license"] == landcover.LICENSE and "public domain" in entry["license"].lower()
    assert entry["credit"] == "Land cover: U.S. EPA EnviroAtlas (2022)"
    assert entry["classes"]["3"] == "Tree Canopy" and len(entry["classes"]) == 11
    assert entry["ground_polygon_coverage"] == pytest.approx(1.0, abs=0.002) and "fetched_at" in entry
    with rasterio.open(out) as ds:
        assert sum(entry["class_pixels"].values()) == ds.width * ds.height
        assert (entry["window"]["width"], entry["window"]["height"]) == (ds.width, ds.height)
    # the clip covers the fetch extent and 100 m around it: a local grid over that finds data everywhere,
    # and 60 m further out it does not
    frame = projection.local_frame(CFG)
    e, n = frame.to_local([extent[0], extent[2]], [extent[1], extent[3]])
    grid = landcover.class_grid_local(CFG, 2.0, (e[0] - 99, n[0] - 99, e[1] + 99, n[1] + 99))
    assert not (grid == 15).any()
    wider = landcover.class_grid_local(CFG, 2.0, (e[0] - 160, n[0] - 160, e[1] + 160, n[1] + 160))
    assert (wider == 15).any()

    # a raw file is written once: the second run skips, another extent is refused
    before = out.stat().st_mtime_ns
    capsys.readouterr()
    assert landcover.fetch(CFG) == out and out.stat().st_mtime_ns == before
    assert "already downloaded" in capsys.readouterr().out
    wider = {**CFG, "bbox_wgs84": [-75.3999, 39.9202, -75.3879, 39.9214]}  # the same name, 850 m more to the west
    assert projection.render_extent_wgs84(wider)[0] < extent[0] - 0.005
    with pytest.raises(SystemExit, match="was fetched for bbox"):
        landcover.fetch(wider)


def test_fetch_refuses_an_area_that_reaches_past_the_county_file(raw, monkeypatch):
    _county(raw, monkeypatch, size=(300, 300))  # far smaller than the ground the frames see
    with pytest.raises(RuntimeError, match=r"covers only \d+\.\d% of the ground"):
        landcover.fetch(CFG)
    assert not landcover.path(CFG).exists() and not (raw / "MANIFEST.json").exists()  # nothing kept


def test_coverage_is_the_share_of_a_region_with_data(raw):
    cx, cy = _centre_xy()
    data = _noise(200, 200)
    data[:, 150:] = landcover.NODATA  # the east quarter has no data
    _write(landcover.path(CFG), data, cx - 100, cy + 100)
    lc = landcover.read(CFG)

    def region(x0, y0, x1, y1):  # a rectangle on the raster's grid, as a lon/lat polygon
        lon, lat = datum.to_lonlat([x0, x1, x1, x0], [y0, y0, y1, y1], ALBERS)
        return Polygon(zip(lon, lat))

    west, north = cx - 100, cy + 100
    assert landcover.coverage(lc, region(west + 10, north - 190, west + 140, north - 10)) == pytest.approx(1.0)
    assert landcover.coverage(lc, region(west + 100, north - 190, west + 200, north - 10)) == pytest.approx(0.5)
    # half of it lies west of the raster altogether
    assert landcover.coverage(lc, region(west - 100, north - 190, west + 100, north - 10)) == pytest.approx(0.5)
    assert landcover.coverage(lc, region(west + 160, north - 190, west + 190, north - 10)) == 0.0


def test_county_file_uses_the_cache_when_the_manifest_knows_it(raw, monkeypatch, capsys):
    calls = []

    def fake_fetch(url, entry_name, dest):
        calls.append((url, entry_name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(PAYLOAD)
        return {"url": url, "entry": "top/" + entry_name, "zip_bytes": 1, "zip_last_modified": None, "zip_etag": None,
                "zip_entries": 4, "local_header_offset": 0, "compression": "deflate", "compressed_bytes": 10,
                "data_offset": 40, **landcover.file_checks(dest), "http_requests": 3, "http_bytes": 100}

    monkeypatch.setattr(landcover, "fetch_zip_entry", fake_fetch)
    path, entry = landcover.county_file()
    assert path == raw / "cache" / "landcover" / "dela_42045_landcover_2022.tif" and path.read_bytes() == PAYLOAD
    assert calls == [(landcover.URL, landcover.ENTRY)]
    recorded = _manifest(raw)["cache/landcover/dela_42045_landcover_2022.tif"]
    assert recorded["sha256"] == hashlib.sha256(PAYLOAD).hexdigest()
    assert recorded["crc32"] == f"{zlib.crc32(PAYLOAD):08x}"
    assert recorded["license"] == landcover.LICENSE and recorded["credit"] == landcover.CREDIT
    assert recorded["entry"].endswith(landcover.ENTRY) and recorded["url"] == landcover.URL
    # again: the file is there and its hash is the recorded one, so nothing is asked of the server
    path2, entry2 = landcover.county_file()
    assert path2 == path and entry2["sha256"] == recorded["sha256"] and len(calls) == 1
    assert "in the cache" in capsys.readouterr().out
    # a cached file that is not the recorded one is not trusted: back to the archive's directory
    path.write_bytes(b"something else")
    landcover.county_file()
    assert len(calls) == 2


def test_quicklook_is_a_coloured_north_up_picture_with_a_legend(raw):
    cx, cy = _centre_xy()
    data = np.full((1400, 1400), landcover.LOW_VEGETATION, dtype=np.uint8)
    data[:700] = landcover.TREE_CANOPY  # the north half is woods (in grid north)
    _write(landcover.path(CFG), data, cx - 700, cy + 700)
    square = Polygon([(-75.3895, 39.9204), (-75.3883, 39.9204), (-75.3883, 39.9212), (-75.3895, 39.9212)])
    image = landcover.quicklook(CFG, res_m=2.0, outlines=[("test square", square, (255, 255, 255), 3)])
    extent = projection.render_extent_wgs84(CFG)
    e, n = projection.local_frame(CFG).to_local([extent[0], extent[2]], [extent[1], extent[3]])
    cols, rows = int(np.ceil((e[1] - e[0]) / 2.0)), int(np.ceil((n[1] - n[0]) / 2.0))
    assert image.mode == "RGB" and image.size == (cols + 700, max(rows, 900))
    pixels = np.asarray(image)
    assert tuple(pixels[5, cols // 2]) == landcover.COLORS[landcover.TREE_CANOPY]  # top of the picture: north
    assert tuple(pixels[rows - 5, cols // 2]) == landcover.COLORS[landcover.LOW_VEGETATION]
    assert tuple(pixels[5, cols + 5]) == (252, 252, 251)  # the legend's panel
    legend = pixels[:, cols:]
    for code in landcover.CLASSES:  # every class has its swatch
        assert (legend == np.array(landcover.COLORS[code], dtype=np.uint8)).all(axis=2).any(), code
    assert (pixels[:rows, :cols] == 255).all(axis=2).any()  # the white outline was drawn on the map


# =========================================================================
# The fetch scripts
# =========================================================================


def _run(script, raw, monkeypatch, cfg=CFG):
    module = _script(script)
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    return module


def test_water_features_from_the_water_class(raw):
    water = _script("04_fetch_water.py")
    data, west, north = _shapes_raster(raw)
    lc = landcover.read(CFG)
    features = water.water_features(lc, min_area_m2=10.0)
    assert [f["properties"] for f in features] == [{"area_m2": 24.0, "source": "epa_landcover_2022"},
                                                   {"area_m2": 12.0, "source": "epa_landcover_2022"}]  # largest first
    assert all(f["type"] == "Feature" and f["geometry"]["type"] == "Polygon" for f in features)
    ring = shape(features[0]["geometry"])
    assert ring.is_valid and len(ring.interiors) == 1
    # coordinates are rounded to 8 decimals (a millimetre)
    flat = [v for r in features[1]["geometry"]["coordinates"] for pt in r for v in pt]
    assert all(v == round(v, 8) for v in flat) and all(-76 < v < -75 or 39 < v < 40 for v in flat)
    assert water.MIN_AREA_M2 == 25.0 and water.water_features(lc) == []  # nothing here reaches 25 m2
    # with a ground polygon, only the bodies that touch it; they are kept whole
    block = shape(features[1]["geometry"])
    corner = Polygon([(block.bounds[0] - 1e-5, block.bounds[1] - 1e-5), (block.centroid.x, block.bounds[1] - 1e-5),
                      (block.centroid.x, block.centroid.y), (block.bounds[0] - 1e-5, block.centroid.y)])
    (kept,) = water.water_features(lc, corner, min_area_m2=10.0)
    assert kept["properties"]["area_m2"] == 12.0 and shape(kept["geometry"]).equals(block)


def test_water_script_writes_the_file_and_says_where_it_came_from(raw, monkeypatch, capsys):
    water = _run("04_fetch_water.py", raw, monkeypatch)
    with pytest.raises(SystemExit, match="04s_fetch_landcover"):
        water.main()  # no land cover yet
    cx, cy = _centre_xy()
    data = np.full((300, 300), landcover.LOW_VEGETATION, dtype=np.uint8)
    data[140:150, 140:160] = landcover.WATER  # a 200 m2 pond at the origin
    data[100:103, 100:103] = landcover.WATER  # 9 m2: under the minimum
    _write(landcover.path(CFG), data, cx - 150, cy + 150)
    water.main()
    collection = json.loads((raw / "t_water.geojson").read_text())
    assert collection["type"] == "FeatureCollection"
    assert [f["properties"] for f in collection["features"]] == [{"area_m2": 200.0, "source": "epa_landcover_2022"}]
    entry = _manifest(raw)["t_water.geojson"]
    assert entry["feature_count"] == 1 and entry["total_area_m2"] == 200.0
    assert entry["derived_from"] == {"file": "t_landcover.tif", "sha256": sources.sha256_file(landcover.path(CFG))}
    assert entry["parameters"]["class"] == 1 and entry["parameters"]["min_area_m2"] == 25.0
    assert "Broomall's Lake" in entry["description"] and "National Wetlands Inventory" in entry["description"]
    assert entry["license"] == landcover.LICENSE and entry["credit"] == landcover.CREDIT
    assert entry["bbox_wgs84"] == pytest.approx(list(projection.render_extent_wgs84(CFG)))
    # pixelmedia.water reads the file as it is: 200 m2 of ground is about 1,650 screen px
    cam = projection.IsoCamera.from_config(CFG)
    on_screen = water_reader.water_screen_geometry(CFG, projection.local_frame(CFG), cam)
    assert on_screen.area == pytest.approx(200 / 0.293 ** 2 * np.sin(np.radians(45)), rel=0.02)
    capsys.readouterr()
    water.main()  # written once
    assert "already downloaded" in capsys.readouterr().out


def test_water_script_accepts_an_area_without_water(raw, monkeypatch):
    water = _run("04_fetch_water.py", raw, monkeypatch)
    cx, cy = _centre_xy()
    _write(landcover.path(CFG), np.full((300, 300), landcover.TREE_CANOPY, dtype=np.uint8), cx - 150, cy + 150)
    water.main()
    assert json.loads((raw / "t_water.geojson").read_text()) == {"type": "FeatureCollection", "features": []}
    assert _manifest(raw)["t_water.geojson"]["feature_count"] == 0
    cam = projection.IsoCamera.from_config(CFG)
    assert water_reader.water_screen_geometry(CFG, projection.local_frame(CFG), cam).is_empty


def test_trees_script_writes_an_empty_file_and_says_why(raw, monkeypatch, capsys):
    trees = _run("02_fetch_trees.py", raw, monkeypatch)
    trees.main()
    assert json.loads((raw / "t_trees.geojson").read_text()) == {"type": "FeatureCollection", "features": []}
    entry = _manifest(raw)["t_trees.geojson"]
    assert entry["feature_count"] == 0 and entry["source"] is None
    assert "No open tree inventory" in entry["description"] and "LiDAR canopy" in entry["description"]
    assert entry["bbox_wgs84"] == pytest.approx(list(projection.render_extent_wgs84(CFG)))
    capsys.readouterr()
    trees.main()
    assert "already downloaded" in capsys.readouterr().out


def _node(i, lon, lat, **tags):
    return {"type": "node", "id": i, "lon": lon, "lat": lat, "tags": tags}


def _way(i, coords, **tags):
    return {"type": "way", "id": i, "tags": tags, "geometry": [{"lon": x, "lat": y} for x, y in coords]}


def _square(x, y, s=0.0002):
    return [(x, y), (x + s, y), (x + s, y + s), (x, y + s), (x, y)]


def test_pool_features_are_points_and_polygons_with_a_short_property_list():
    pools = _script("04i_fetch_pools.py")
    body = {"elements": [
        _way(1, _square(-75.39, 39.92), leisure="swimming_pool", access="private", **{"addr:street": "State Street",
                                                                                     "phone": "555", "name": "Y"}),
        _node(2, -75.391, 39.921, leisure="swimming_pool", location="indoor", operator="Somebody"),
        _way(3, [(-75.39, 39.92), (-75.389, 39.92)], leisure="swimming_pool"),  # an open way: no outline
        _way(4, _square(-75.38, 39.92), leisure="pitch"),  # not a pool
        {"type": "relation", "id": 5, "tags": {"type": "multipolygon", "leisure": "swimming_pool"},
         "members": [{"type": "way", "role": "outer", "geometry": [{"lon": x, "lat": y}
                                                                   for x, y in _square(-75.385, 39.925)]}]},
    ]}
    features = pools.pool_features(body)
    assert [(f["id"], f["geometry"]["type"]) for f in features] == [("way/1", "Polygon"), ("node/2", "Point"),
                                                                    ("relation/5", "Polygon")]
    assert features[0]["properties"] == {"name": "Y", "kind": "swimming_pool", "access": "private", "osm_type": "way",
                                         "osm_id": 1}  # no address, no phone
    assert features[1]["properties"] == {"name": None, "kind": "swimming_pool", "location": "indoor",
                                         "osm_type": "node", "osm_id": 2}  # no operator
    assert pools.pool_features({"elements": []}) == []


def test_pools_script_keeps_the_reply_and_writes_the_geojson(raw, monkeypatch, capsys):
    pools = _run("04i_fetch_pools.py", raw, monkeypatch)
    asked = []

    def fake_overpass(query, bbox, out_name, description, **kw):
        asked.append((query, list(bbox), out_name))
        (raw / out_name).write_text(json.dumps({"elements": [_way(1, _square(-75.389, 39.9205),
                                                                 leisure="swimming_pool")]}))
        return raw / out_name

    monkeypatch.setattr(sources, "fetch_overpass", fake_overpass)
    pools.main()
    (query, bbox, name), = asked
    w, s, e, n = projection.render_extent_wgs84(CFG)
    assert name == "t_pools_overpass.json" and bbox == pytest.approx([w, s, e, n])
    assert query == f'[out:json][timeout:180];nwr["leisure"="swimming_pool"]({s},{w},{n},{e});out geom;'
    collection = json.loads((raw / "t_pools.geojson").read_text())
    assert [f["properties"]["kind"] for f in collection["features"]] == ["swimming_pool"]
    entry = _manifest(raw)["t_pools.geojson"]
    assert entry["feature_count"] == 1 and entry["credit"] == "© OpenStreetMap contributors"
    assert "ODbL" in entry["license"]
    assert entry["derived_from"] == {"file": "t_pools_overpass.json",
                                     "sha256": sources.sha256_file(raw / "t_pools_overpass.json")}
    capsys.readouterr()
    pools.main()
    assert "t_pools.geojson already downloaded" in capsys.readouterr().out


PADUS_ROWS = [
    ("Glen Providence Park", "LP", 32, "Polygon"),
    ("Media Tot Lot", "LREC", 1, "Polygon"),
    ("Municipal Land", "LOTH", 397, "MultiPolygon"),  # a township's parcels lumped together
    ("Municipal Land", "LOTH", 1, "Polygon"),  # a real small lot of the same name stays
    ("Quarry Preserve", "PCON", 120, "Polygon"),  # large, but named: stays
    ("Somewhere", "XYZ", 5, "Polygon"),  # an unknown designation
    ("No Shape", "LP", 5, None),
]


def _padus(rows=PADUS_ROWS):
    out = []
    for i, (name, des, acres, kind) in enumerate(rows):
        ring = [list(p) for p in _square(-75.39 + i * 0.001, 39.92)]
        geometry = None if kind is None else {"type": kind, "coordinates": [ring] if kind == "Polygon" else [[ring]]}
        out.append({"type": "Feature", "id": i, "geometry": geometry,
                    "properties": {"OBJECTID": i, "Unit_Nm": name, "Loc_Nm": name, "Des_Tp": des, "GIS_Acres": acres}})
    return out


def test_padus_parks_get_a_name_and_a_kind_and_lose_the_generic_land():
    parks = _script("04j_fetch_parks.py")
    kept, dropped = parks.padus_parks(_padus())
    assert [(f["properties"]["name"], f["properties"]["kind"]) for f in kept] == [
        ("Glen Providence Park", "park"), ("Media Tot Lot", "recreation_area"), ("Municipal Land", "other"),
        ("Quarry Preserve", "conservation_area"), ("Somewhere", "other")]
    assert [(f["properties"]["Unit_Nm"], f["properties"]["GIS_Acres"]) for f in dropped] == [("Municipal Land", 397),
                                                                                         ("No Shape", 5)]
    first = kept[0]
    assert list(first["properties"])[:2] == ["name", "kind"]  # in front of the fields as received
    assert first["properties"]["Unit_Nm"] == "Glen Providence Park" and first["properties"]["Des_Tp"] == "LP"
    assert first["geometry"]["type"] == "Polygon" and first["id"] == 0
    assert all(f["geometry"]["type"] in ("Polygon", "MultiPolygon") for f in kept)
    # the name falls back to the local name, and may be missing
    odd = [{"type": "Feature", "geometry": _padus()[0]["geometry"],
            "properties": {"Unit_Nm": " ", "Loc_Nm": "Local Name", "Des_Tp": "LP"}},
           {"type": "Feature", "geometry": _padus()[0]["geometry"], "properties": {"Des_Tp": "LP", "GIS_Acres": None}}]
    kept, _ = parks.padus_parks(odd)
    assert [f["properties"]["name"] for f in kept] == ["Local Name", None]
    # the fields asked of the server name no owner, manager or easement holder
    assert privacy.forbidden(parks.PADUS_FIELDS) == []
    assert not {"Own_Name", "Loc_Own", "Mang_Name", "Loc_Mang", "EsmtHldr", "Own_Type", "Comments"} & set(
        parks.PADUS_FIELDS)


def test_osm_parks_are_polygons_with_a_name_and_a_kind():
    parks = _script("04j_fetch_parks.py")
    assert parks.osm_kind({"leisure": "park"}) == "park" and parks.osm_kind({"leisure": "golf_course"}) == "golf_course"
    assert parks.osm_kind({"landuse": "cemetery"}) == "cemetery" == parks.osm_kind({"amenity": "grave_yard"})
    assert parks.osm_kind({"leisure": "swimming_pool"}) is None and parks.osm_kind({"natural": "wood"}) is None
    body = {"elements": [
        _way(1, _square(-75.39, 39.92), leisure="park", name="Glen Providence Park",
             **{"addr:street": "State Street", "website": "https://example.test", "operator": "A Township"}),
        _way(2, _square(-75.38, 39.92), leisure="pitch", sport="baseball", surface="sand", lit="yes"),
        _node(3, -75.385, 39.92, leisure="playground"),  # a node has no outline
        _way(4, _square(-75.37, 39.92), landuse="cemetery", name="Sandy Bank Burial Ground", religion="christian"),
        _way(5, _square(-75.36, 39.92), leisure="garden", access="private"),
        _way(6, _square(-75.35, 39.92), natural="wood"),  # asked for by nobody
        {"type": "relation", "id": 7, "tags": {"type": "multipolygon", "leisure": "golf_course", "name": "Links"},
         "members": [{"type": "way", "role": "outer", "geometry": [{"lon": x, "lat": y}
                                                                   for x, y in _square(-75.34, 39.92)]}]},
        _way(8, [(-75.33, 39.92), (-75.329, 39.92), (-75.329, 39.921)], leisure="park"),  # an open way
    ]}
    features = parks.osm_parks(body)
    assert [(f["id"], f["properties"]["kind"], f["properties"]["name"]) for f in features] == [
        ("way/1", "park", "Glen Providence Park"), ("way/2", "pitch", None),
        ("way/4", "cemetery", "Sandy Bank Burial Ground"), ("way/5", "garden", None),
        ("relation/7", "golf_course", "Links")]
    assert features[0]["properties"] == {"name": "Glen Providence Park", "kind": "park", "osm_type": "way", "osm_id": 1}
    assert features[1]["properties"] == {"name": None, "kind": "pitch", "sport": "baseball", "surface": "sand",
                                         "osm_type": "way", "osm_id": 2}
    assert features[3]["properties"]["access"] == "private"
    assert all(f["geometry"]["type"] in ("Polygon", "MultiPolygon") for f in features)


def test_parks_script_writes_four_files(raw, monkeypatch, capsys):
    parks = _run("04j_fetch_parks.py", raw, monkeypatch)
    calls = {}

    def fake_features(cfg, service, layer, suffix, description, **kw):
        calls["padus"] = (service, layer, suffix, kw)
        path = raw / f"{cfg['name']}_{suffix}.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "features": _padus()}))
        return path

    def fake_overpass(query, bbox, out_name, description, **kw):
        calls["osm"] = (query, out_name)
        (raw / out_name).write_text(json.dumps({"elements": [
            _way(1, _square(-75.389, 39.9205), leisure="park", name="A Park"),
            _way(2, _square(-75.388, 39.9205), leisure="pitch", sport="tennis"),
            _node(3, -75.3885, 39.9206, leisure="park", name="A Node")]}))
        return raw / out_name

    monkeypatch.setattr(sources, "fetch_area_features", fake_features)
    monkeypatch.setattr(sources, "fetch_overpass", fake_overpass)
    parks.main()

    service, layer, suffix, kw = calls["padus"]
    assert (service, layer, suffix) == ("Manager_Name_PADUS", 0, "parks_padus")
    assert kw["base_url"] == "https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services"
    assert kw["out_fields"] == parks.PADUS_FIELDS and kw["order_by"] == "OBJECTID"
    assert "public domain" in kw["license"] and "PAD-US 4.1" in kw["credit"]
    kept = json.loads((raw / "t_parks.geojson").read_text())["features"]
    assert [f["properties"]["name"] for f in kept] == ["Glen Providence Park", "Media Tot Lot", "Municipal Land",
                                                       "Quarry Preserve", "Somewhere"]
    entry = _manifest(raw)["t_parks.geojson"]
    assert entry["feature_count"] == 5
    assert entry["dropped"] == [{"OBJECTID": 2, "Unit_Nm": "Municipal Land", "Des_Tp": "LOTH", "GIS_Acres": 397},
                                {"OBJECTID": 6, "Unit_Nm": "No Shape", "Des_Tp": "LP", "GIS_Acres": 5}]
    assert entry["derived_from"] == {"file": "t_parks_padus.geojson",
                                     "sha256": sources.sha256_file(raw / "t_parks_padus.geojson")}
    assert "public domain" in entry["license"] and "PAD-US 4.1" in entry["credit"]

    query, out_name = calls["osm"]
    assert out_name == "t_parks_overpass.json" and query.endswith(";out geom;")  # relations need their members
    assert 'nwr["leisure"~"^(park|pitch|playground|garden|golf_course)$"]' in query
    assert 'nwr["landuse"="cemetery"]' in query and 'nwr["amenity"="grave_yard"]' in query
    osm_features = json.loads((raw / "t_parks_osm.geojson").read_text())["features"]
    assert [(f["properties"]["kind"], f["properties"]["name"]) for f in osm_features] == [("park", "A Park"),
                                                                                         ("pitch", None)]
    entry = _manifest(raw)["t_parks_osm.geojson"]
    assert entry["feature_count"] == 2 and entry["feature_count_by_kind"] == {"park": 1, "pitch": 1}
    assert entry["credit"] == "© OpenStreetMap contributors" and "ODbL" in entry["license"]
    # pixelmedia.waterpaint reads park polygons like water polygons: both files must load there
    cam = projection.IsoCamera.from_config(CFG)
    frame = projection.local_frame(CFG)
    for suffix in ("parks", "parks_osm"):
        assert waterpaint.water_geometry(CFG, frame, cam, 0.0, 0.0, suffix).area > 0
    capsys.readouterr()
    parks.main()
    said = capsys.readouterr().out
    assert "t_parks.geojson already downloaded" in said and "t_parks_osm.geojson already downloaded" in said


def test_landcover_script_reports_shares_and_writes_the_picture(raw, monkeypatch, capsys, tmp_path):
    script = _run("04s_fetch_landcover.py", raw, monkeypatch)
    _county(raw, monkeypatch)
    monkeypatch.setattr(script, "area_dir", lambda cfg, *parts: tmp_path.joinpath("output", cfg["name"], *parts))
    monkeypatch.setattr(script, "CITY_LIMITS", tmp_path / "no_city_limits.geojson")  # an area without a boundary file
    script.main()
    said = capsys.readouterr().out
    assert "t_landcover.tif" in said and "all tree canopy (3, 10, 11, 12)" in said
    assert " 3 Tree Canopy" in said and "frames' ground" in said and "borough" not in said
    picture = tmp_path / "output" / "t" / "audit" / "landcover.png"
    from PIL import Image

    with Image.open(picture) as image:
        assert image.format == "PNG" and image.width > 700
    # the 11 classes of the noise are about equal: each line of the table shows about 9 %
    shares = [float(line.split()[-1].rstrip("%")) for line in said.splitlines() if line[:2].strip().isdigit()]
    assert len(shares) == 11 and all(8.0 < s < 10.2 for s in shares)
