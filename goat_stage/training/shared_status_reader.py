"""Read atomic status snapshots without blocking Windows/DrvFS replacement."""
import ctypes
import json
import os
from pathlib import Path
import time


def read_bytes_shared(path):
    if os.name != 'nt':
        return Path(path).read_bytes()
    import msvcrt
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    # FILE_SHARE_DELETE permits the producer's atomic rename while reading.
    handle = create(str(Path(path).resolve()), 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle(handle)
        raise
    with os.fdopen(fd, 'rb') as stream:
        return stream.read()


def read_json_shared(path):
    for attempt in range(20):
        try:
            payload = read_bytes_shared(path)
            break
        except (PermissionError, FileNotFoundError):
            if attempt == 19:
                raise
            time.sleep(.025 * (attempt + 1))
    # Invalid content is a real error, not a reason to return stale status.
    return json.loads(payload.decode('utf-8'))
