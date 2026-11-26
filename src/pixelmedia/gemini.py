"""One Gemini 3 Pro Image redraw call, shared by 07_redraw.py and
13_build_trainset.py so frames and training targets are made identically.

Cost: $0.134 per 1K output image at standard pricing (Gemini API pricing
page, checked Oct. 20, 2026).

Terms note: the Gemini API terms bar using the service "to develop models
that compete with the Services". Training a Philadelphia-only style LoRA on
these outputs was approved by Stephen for internal use on Oct. 20, 2026, with
legal review required before anything is published (see README).

What a call sends is in request(): the picture's bytes, the prompt, and the
settings of the answer. No frame name, no coordinates, no file path. The
picture's file is a PNG, which can carry text beside its pixels;
png_extra_chunks names what a file holds beyond a picture, so that a caller
can refuse to send it.

Failures that fail every later call the same way (no quota, a model name
the service does not know, a key it refuses) are told apart by
failure_kind, and what_to_do has one plain line for each.
"""

from __future__ import annotations

import io
import os
import re
import struct

from PIL import Image

MODEL = "gemini-3-pro-image"
PRICE_PER_IMAGE = 0.134
PRICE_CHECKED = "Oct. 20, 2026"
# What is asked of the answer: one square image of the 1K size
ASPECT_RATIO = "1:1"
IMAGE_SIZE = "1K"

KEY_NAME = "GEMINI_API_KEY"
KEY_PAGE = "https://aistudio.google.com/apikey"

NO_KEY = (f"{KEY_NAME} is not set. Copy .env.example to .env in the repository, put the key after {KEY_NAME}= "
          f"(a key is made at {KEY_PAGE}, in a project with billing switched on: a free key has a quota of 0 for "
          "this model) and run the same command again. Nothing was sent.")


def env_file():
    """The file the key is read from: .env in the repository."""
    from .projection import REPO_ROOT

    return REPO_ROOT / ".env"


def make_client():
    from dotenv import load_dotenv

    load_dotenv(env_file())
    key = (os.environ.get(KEY_NAME) or "").strip()
    if not key:
        raise SystemExit(NO_KEY)
    from google import genai

    return genai.Client(api_key=key)


def request(png_bytes: bytes, prompt: str) -> dict:
    """Everything one call hands to the service, as the keyword arguments of
    client.models.generate_content: the model's name, the picture and the
    prompt (contents: exactly those two, in that order), and the settings of
    the answer (an image, ASPECT_RATIO, IMAGE_SIZE). Nothing else goes: the
    picture is its bytes under the type image/png, without a name."""
    from google.genai import types

    return {
        "model": MODEL,
        "contents": [types.Part.from_bytes(data=png_bytes, mime_type="image/png"), prompt],
        "config": types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=ASPECT_RATIO, image_size=IMAGE_SIZE),
        ),
    }


def redraw(client, png_bytes: bytes, prompt: str, size: int) -> tuple[Image.Image, list[int] | None]:
    """Send one render with the prompt; return the redraw at size x size and
    the size Gemini actually returned (None if it already matched)."""
    resp = client.models.generate_content(**request(png_bytes, prompt))
    # An answer that was held back has a candidate without content, or content without parts
    content = resp.candidates[0].content if resp.candidates else None
    parts = (content.parts if content is not None else None) or []
    img_part = next((p for p in parts if p.inline_data and p.inline_data.data), None)
    if img_part is None:
        reason = getattr(resp.candidates[0], "finish_reason", None) if resp.candidates else None
        raise RuntimeError(f"no image in response{f' (finish reason {reason})' if reason else ''}: "
                           f"{getattr(resp, 'text', resp)}")
    img = Image.open(io.BytesIO(img_part.inline_data.data)).convert("RGB")
    returned = None
    if img.size != (size, size):
        # Gemini returns ~1K; resample onto the frame grid so it lines up with the render
        returned = list(img.size)
        img = img.resize((size, size), Image.LANCZOS)
    return img, returned


def is_quota_error(exc: Exception) -> bool:
    # A quota error fails every later call too, so callers stop instead of
    # burning through their list.
    return "RESOURCE_EXHAUSTED" in str(exc)


# --- failures that end a run ------------------------------------------------

QUOTA = "quota"
UNKNOWN_MODEL = "model"
KEY_REFUSED = "key"


def failure_kind(exc: Exception) -> str | None:
    """Which failure of a call fails every later call the same way, so that
    a run stops at the first instead of working through its list: QUOTA
    (429 RESOURCE_EXHAUSTED: on a free key this model's quota is 0),
    UNKNOWN_MODEL (404 NOT_FOUND: the service has no model of the name in
    MODEL, or not for this kind of call), KEY_REFUSED (the key is not valid
    or may not use the service). None for anything else (a timeout, an
    answer without an image): the next frame may well succeed.

    Read off the error's text and, where it has one, its HTTP code (the
    client's errors carry .code)."""
    text, code = str(exc), getattr(exc, "code", None)
    if is_quota_error(exc) or code == 429:
        return QUOTA
    if (code in (401, 403) or "API_KEY_INVALID" in text or "API key not valid" in text
            or "UNAUTHENTICATED" in text or "PERMISSION_DENIED" in text):
        return KEY_REFUSED
    if code == 404 or "NOT_FOUND" in text:
        return UNKNOWN_MODEL
    return None


def what_to_do(kind: str) -> str:
    """One plain line for a run that stopped on failure_kind's `kind`: what
    happened and what to do about it."""
    if kind == QUOTA:
        return (f"Stopped: the service says this key's quota for {MODEL} is used up (429 RESOURCE_EXHAUSTED). On a "
                "free key the quota for this model is 0: switch on billing for the key's project at "
                "https://aistudio.google.com/ . On a paid key it is a rate limit: wait some minutes. Then run the "
                "same command again; frames that have a redraw are skipped.")
    if kind == UNKNOWN_MODEL:
        return (f"Stopped: the service does not know the model {MODEL!r} (404 NOT_FOUND). The name was checked on "
                f"{PRICE_CHECKED}: look up the image model's name and price as they are now "
                "(https://ai.google.dev/gemini-api/docs/models and /pricing), set MODEL and PRICE_PER_IMAGE in "
                "src/pixelmedia/gemini.py and run the same command again.")
    if kind == KEY_REFUSED:
        return (f"Stopped: the service refused the key ({KEY_NAME} in .env). Check that the whole key was pasted "
                f"and that its project may use the Gemini API, or make a new one at {KEY_PAGE}, and run the same "
                "command again.")
    raise ValueError(f"no such failure: {kind!r}")


# --- nothing of the key in a log --------------------------------------------

KEY_REMOVED = "[key removed]"
KEY_PART_MIN = 6  # a run of this many characters of the key is a part of it
# What a Google API key looks like, and where a key is carried in a URL or a header
_KEY_SHAPES = re.compile(
    r"AIza[0-9A-Za-z_\-]{8,}"
    r"|((?:[?&]key|api[_-]?key|x-goog-api-key)['\"]?\s*[=:]\s*['\"]?)[^\s&'\",}]+",
    re.IGNORECASE)


def redact(text: str) -> str:
    """`text` without the API key and without any part of it: the key the
    environment holds under KEY_NAME and every run of KEY_PART_MIN or more
    of its characters, longest first, and anything of the shape of a
    Google key or of a key handed over in a URL or a header. For an error's
    text before it is written to a log or printed: the client sends the key
    in a header and its errors do not quote it, but a log must not depend
    on that."""
    # the shapes first: a value taken out whole leaves one mark, not a mark and the rest of the value
    text = _KEY_SHAPES.sub(lambda m: (m.group(1) or "") + KEY_REMOVED, str(text))
    key = (os.environ.get(KEY_NAME) or "").strip()
    if key:
        for n in range(len(key), min(KEY_PART_MIN, len(key)) - 1, -1):
            for i in range(len(key) - n + 1):
                if key[i:i + n] in text:
                    text = text.replace(key[i:i + n], KEY_REMOVED)
    return text


# --- what a picture file holds beside its pixels ----------------------------

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Chunks that are the picture: its header, palette, data and end, and how its values are to be read
_PNG_PICTURE_CHUNKS = {"IHDR", "PLTE", "IDAT", "IEND", "tRNS", "gAMA", "cHRM", "sRGB", "sBIT", "bKGD", "pHYs"}


def png_size(data: bytes) -> tuple[int, int]:
    """(width, height) of a PNG, from its header. ValueError if the bytes
    are not a PNG."""
    if data[:8] != _PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ValueError("not a PNG file")
    return struct.unpack(">II", data[16:24])


def png_extra_chunks(data: bytes) -> list[str]:
    """The kinds of chunk a PNG holds beyond a picture, in file order and
    each once: text (tEXt, zTXt, iTXt), camera data (eXIf), a time (tIME),
    a colour profile with its name (iCCP), anything private. [] for a file
    that is pixels and nothing else, which is what the renderer writes.
    ValueError if the bytes are not a PNG or end inside a chunk."""
    if data[:8] != _PNG_SIGNATURE:
        raise ValueError("not a PNG file")
    extra, at = [], 8
    while at < len(data):
        if at + 8 > len(data):
            raise ValueError("the PNG ends inside a chunk")
        length, kind = struct.unpack(">I4s", data[at:at + 8])
        kind = kind.decode("latin-1")
        if kind not in _PNG_PICTURE_CHUNKS and kind not in extra:
            extra.append(kind)
        at += 12 + length
        if at > len(data):
            raise ValueError("the PNG ends inside a chunk")
        if kind == "IEND":
            break
    if at < len(data):
        # bytes after the end of the picture: nothing a viewer shows, and nothing to send
        extra.append("bytes after IEND")
    return extra
