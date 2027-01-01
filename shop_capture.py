"""Window-bounded RGB captures for the frequent shop observations on Windows."""
import atexit
import ctypes as ct
from ctypes import wintypes as wt
from contextlib import contextmanager, ExitStack
import struct
import threading

import cv2
import numpy as np

_gdi = ct.WinDLL('gdi32', use_last_error=True)
_user = ct.WinDLL('user32', use_last_error=True)


def _bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


_GetDC = _bind(_user, 'GetDC', wt.HDC, wt.HWND)
_ReleaseDC = _bind(_user, 'ReleaseDC', ct.c_int, wt.HWND, wt.HDC)
_MemoryDC = _bind(_gdi, 'CreateCompatibleDC', wt.HDC, wt.HDC)
_DeleteDC = _bind(_gdi, 'DeleteDC', wt.BOOL, wt.HDC)
_Bitmap = _bind(_gdi, 'CreateDIBSection', wt.HANDLE, wt.HDC, ct.c_void_p, wt.UINT,
                ct.POINTER(ct.c_void_p), wt.HANDLE, wt.DWORD)
_Select = _bind(_gdi, 'SelectObject', wt.HANDLE, wt.HDC, wt.HANDLE)
_Delete = _bind(_gdi, 'DeleteObject', wt.BOOL, wt.HANDLE)
_Copy = _bind(_gdi, 'BitBlt', wt.BOOL, wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
              wt.HDC, ct.c_int, ct.c_int, wt.DWORD)
_Flush = _bind(_gdi, 'GdiFlush', wt.BOOL)


@contextmanager
def surface(source, width, height):
    """Top-down 32-bit DIB. The view is valid only during this context."""
    dc = _MemoryDC(source)
    if not dc:
        raise ct.WinError(ct.get_last_error())
    # Hold references until the owning thread releases its last cached DIB.
    # During interpreter shutdown module globals may already be cleared.
    select,delete,delete_dc=_Select,_Delete,_DeleteDC
    bitmap = previous = None
    try:
        header = struct.pack('<IiiHHIIiiII', 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
        bits = ct.c_void_p()
        bitmap = _Bitmap(dc, header, 0, ct.byref(bits), None, 0)
        if not bitmap or not bits.value:
            raise ct.WinError(ct.get_last_error())
        previous = _Select(dc, bitmap)
        if not previous:
            raise ct.WinError(ct.get_last_error())
        array = (ct.c_ubyte*(height*width*4)).from_address(bits.value)
        yield dc, np.ctypeslib.as_array(array).reshape(height, width, 4)
    finally:
        if previous:
            select(dc, previous)
        if bitmap:
            delete(bitmap)
        delete_dc(dc)


def _region(rect):
    x, y, width, height = map(int, rect)
    if width <= 0 or height <= 0 or width*height > 33554432:
        raise ValueError('游戏截图区域无效。')
    return x, y, width, height


def _copy(source, x, y, dc, pixels):
    height, width = pixels.shape[:2]
    if not _Copy(dc, 0, 0, width, height, source, x, y, 0x00CC0020) or not _Flush():
        raise ct.WinError(ct.get_last_error())
    # Always own fresh RGB storage. Frames used for stability and OCR must
    # survive the following BitBlt, resizing, or disposal of the scratch DIB.
    return cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGB)


def copy_rect(source, rect):
    x, y, width, height = _region(rect)
    with surface(source, width, height) as (dc, pixels):
        return _copy(source, x, y, dc, pixels)


_local = threading.local()
_MAX_BUFFER_PIXELS = 12 * 1024 * 1024  # 48 MiB across the two 32-bit DIBs


def release_captures():
    """Close scratch DIBs on their owning thread. Never cache a screen DC."""
    buffers = getattr(_local, 'buffers', None)
    if buffers:
        while buffers:
            stack, _ = buffers.popitem()[1]
            stack.close()


# Engine.run cleans up on the worker. UI-only captures stay on the main thread.
atexit.register(release_captures)


def _capture_rect(source, rect):
    x, y, width, height = _region(rect)
    key = width, height
    if not hasattr(_local, 'buffers'):
        _local.buffers = {}
    buffers = _local.buffers
    try:
        if key not in buffers:
            # At most the full client and one shop rectangle. Evict on size
            # changes and bound memory even for unusually large displays.
            while buffers and (len(buffers) >= 2 or
                               width*height + sum(w*h for w,h in buffers) > _MAX_BUFFER_PIXELS):
                stack, _ = buffers.pop(next(iter(buffers)))
                stack.close()
            if width*height > _MAX_BUFFER_PIXELS:
                return copy_rect(source, rect)
            stack = ExitStack()
            pair = stack.enter_context(surface(source, width, height))
            buffers[key] = stack, pair
        return _copy(source, x, y, *buffers[key][1])
    except Exception:
        # The caller may switch to a fallback backend on any GDI error.
        release_captures()
        raise


def capture(rect):
    source = _GetDC(None)
    if not source:
        error = ct.get_last_error()
        release_captures()
        raise ct.WinError(error)
    try:
        return _capture_rect(source, rect)
    finally:
        _ReleaseDC(None, source)
