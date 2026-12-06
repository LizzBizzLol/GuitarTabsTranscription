"""Resolve public SynthTab Box downloads without saving short-lived tokens."""
from __future__ import annotations

import http.cookiejar
import io
import json
import re
import urllib.parse
import urllib.request


def resolve_public_box(page):
    parsed = urllib.parse.urlparse(page)
    match = re.fullmatch(r"/v/([^/]+)(?:/file/(\d+))?", parsed.path)
    if parsed.scheme != "https" or parsed.hostname != "rochester.app.box.com" or not match:
        raise ValueError("Expected an official Rochester public Box file page")
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    with opener.open(page, timeout=30) as response:
        html = response.read().decode("utf-8")
    decoder = json.JSONDecoder()
    def assignment(name):
        marker = re.search(r"Box\." + name + r"\s*=\s*", html)
        if marker is None:
            raise ValueError(f"Box page is missing {name}")
        return decoder.raw_decode(html, marker.end())[0]
    metadata = assignment("prefetchedData")["preview_metadata"]
    if (match[2] is not None and metadata["id"] != match[2]) or not metadata.get("is_download_available"):
        raise ValueError("Box file identity/availability mismatch")
    # A vanity name is not the canonical shared-name accepted by downloads.
    root_page = f"https://rochester.app.box.com/v/{match[1]}"
    with opener.open(root_page, timeout=30) as response:
        html = response.read().decode("utf-8")
    shared = assignment("postStreamData")["/app-api/enduserapp/shared-item"]["sharedName"]
    if not re.fullmatch(r"[a-zA-Z0-9]+", shared):
        raise ValueError("Invalid canonical Box shared name")
    url = "https://rochester.app.box.com/index.php?" + urllib.parse.urlencode({
        "rm": "box_download_shared_file", "shared_name": shared, "file_id": "f_" + metadata["id"]})
    return metadata, url, {}


class RemoteZipReader(io.RawIOBase):
    """Bounded HTTP range reads for zipfile's directory inspection, not extraction."""
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if position < 0:
            raise ValueError("Negative ZIP seek")
        self.position = position
        return position

    def read(self, size=-1):
        count = min(self.size - self.position, size if size >= 0 else self.size)
        if count <= 0:
            return b""
        if count > 16 * 2**20:
            raise ValueError("ZIP directory inspection would download too much")
        stop = self.position + count - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{stop}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {self.position}-{stop}/{self.size}":
                raise ValueError("Box did not honor the requested ZIP range")
            data = response.read(count + 1)
        if len(data) != count:
            raise ValueError("Truncated ZIP range")
        self.position += count
        return data
