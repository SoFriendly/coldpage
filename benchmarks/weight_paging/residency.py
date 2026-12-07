"""Report which pages of a file are resident in RAM (the OS page cache), using mincore().

A model loaded with mmap keeps its weights as file-backed pages, so the resident pages of the GGUF
file are the weights currently held in RAM. Used as a library (resident_ranges) or a CLI:

    python residency.py model.gguf [more.gguf ...]
"""

from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
import sys

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
PAGE = os.sysconf("SC_PAGE_SIZE")


def residency_vector(path: str) -> bytes:
    """One byte per page of the file; bit 0 set when that page is resident."""
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap failed")
        try:
            vec = ctypes.create_string_buffer((size + PAGE - 1) // PAGE)
            if _libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            return bytes(b & 1 for b in vec.raw)
        finally:
            _libc.munmap(addr, size)
    finally:
        os.close(fd)


def resident_bytes(vec: bytes, start: int, length: int) -> int:
    """Resident bytes within [start, start+length) of the file (page granularity)."""
    if length <= 0:
        return 0
    first, last = start // PAGE, (start + length - 1) // PAGE
    return sum(vec[first : last + 1]) * PAGE


def main(paths: list[str]) -> None:
    for path in paths:
        vec = residency_vector(path)
        res = sum(vec) * PAGE
        size = os.path.getsize(path)
        print(f"{path}: {res / 1e9:.2f} / {size / 1e9:.2f} GB resident ({100 * res / max(1, size):.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1:])
