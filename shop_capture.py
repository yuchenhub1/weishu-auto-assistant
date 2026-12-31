"""Window-bounded RGB captures for the frequent shop observations on Windows."""
import ctypes as ct
from ctypes import wintypes as wt
from contextlib import contextmanager
import struct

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
            _Select(dc, previous)
        if bitmap:
            _Delete(bitmap)
        _DeleteDC(dc)


def copy_rect(source, rect):
    x, y, width, height = map(int, rect)
    if width <= 0 or height <= 0 or width*height > 33554432:
        raise ValueError('游戏截图区域无效。')
    with surface(source, width, height) as (dc, pixels):
        if not _Copy(dc, 0, 0, width, height, source, x, y, 0x00CC0020) or not _Flush():
            raise ct.WinError(ct.get_last_error())
        # cvtColor owns the returned RGB memory, independent of the GDI surface.
        return cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGB)


def capture(rect):
    source = _GetDC(None)
    if not source:
        raise ct.WinError(ct.get_last_error())
    try:
        return copy_rect(source, rect)
    finally:
        _ReleaseDC(None, source)
