"""Capture the native Notebook window to a PNG the agent can read."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path

from PIL import Image

_REPO = Path(__file__).resolve().parents[2]
CAPTURE_PATH = _REPO / "native-ui" / "data" / "captures" / "latest.png"
_TITLE = "Notebook - Native UI"

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

user32.EnumWindows.argtypes = [ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM), wintypes.LPARAM]
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, ctypes.c_wchar_p, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowDC.argtypes = [wintypes.HWND]
user32.GetWindowDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.c_uint]
user32.PrintWindow.restype = wintypes.BOOL

gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.GetDIBits.argtypes = [
    wintypes.HDC,
    wintypes.HBITMAP,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint,
]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]


def _find_window() -> int:
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if buf.value.startswith(_TITLE):
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    if not found:
        raise RuntimeError(f"No visible window titled {_TITLE!r}")
    return found[0]


# Same sizes as native-ui HeaderWindow, SidebarWindow, and ChatWindow::update_layout.
_HEADER_H = 60
_SIDEBAR_W = 288
_CHAT_MAX_W = 800
_GUTTER = 18
_INPUT_H = 40
_POOL_W = 40
_MODEL_W = 32
_SEND_W = 80
_TAB_W = 420
_TAB_H = 46
_RULE = 8


def _box(x: float, y: float, w: float, h: float) -> tuple[int, int, int, int]:
    return (int(x), int(y), int(w), int(h))


def layout_boxes(width: int, height: int) -> dict[str, tuple[int, int, int, int]]:
    """Named regions in window pixels. Chat column matches App::resize."""
    available = width - _SIDEBAR_W
    chat_w = min(_CHAT_MAX_W, available)
    chat_x = _SIDEBAR_W + (available - chat_w) / 2
    chat_h = height - _HEADER_H
    composer_h = _INPUT_H + _GUTTER * 2
    composer_y = _HEADER_H + chat_h - composer_h
    input_area_w = chat_w - _GUTTER * 2
    input_w = input_area_w - _POOL_W - _MODEL_W - _SEND_W - _GUTTER * 3
    row_x = chat_x + _GUTTER
    row_y = composer_y + _GUTTER
    send_x = row_x + _POOL_W + _GUTTER + input_w + _GUTTER + _MODEL_W + _GUTTER
    input_x = row_x + _POOL_W + _GUTTER
    tab_x = (width - _TAB_W) / 2
    tab_y = _HEADER_H - _RULE - _TAB_H
    return {
        "header": _box(0, 0, width, _HEADER_H),
        "tabs": _box(tab_x, tab_y, _TAB_W, _TAB_H),
        "sidebar": _box(0, _HEADER_H, _SIDEBAR_W, chat_h),
        "content": _box(_SIDEBAR_W, _HEADER_H, available, chat_h),
        "chat": _box(chat_x, _HEADER_H, chat_w, chat_h),
        "transcript": _box(chat_x, _HEADER_H, chat_w, chat_h - composer_h),
        "composer": _box(chat_x, composer_y, chat_w, composer_h),
        "input": _box(input_x, row_y, input_w, _INPUT_H),
        "send": _box(send_x, row_y, _SEND_W, _INPUT_H),
    }


def capture_ui(element: str = "") -> dict:
    hwnd = _find_window()
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Notebook window has no size ({width}x{height})")

    window_dc = user32.GetWindowDC(hwnd)
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    gdi32.SelectObject(memory_dc, bitmap)
    # PW_RENDERFULLCONTENT so a GPU swapchain is included.
    if not user32.PrintWindow(hwnd, memory_dc, 2):
        raise RuntimeError("PrintWindow failed")

    info = _BITMAPINFO()
    info.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    info.bmiHeader.biWidth = width
    info.bmiHeader.biHeight = -height
    info.bmiHeader.biPlanes = 1
    info.bmiHeader.biBitCount = 32
    info.bmiHeader.biCompression = 0
    buf = ctypes.create_string_buffer(width * height * 4)
    rows = gdi32.GetDIBits(memory_dc, bitmap, 0, height, buf, ctypes.byref(info), 0)
    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(memory_dc)
    user32.ReleaseDC(hwnd, window_dc)
    if rows == 0:
        raise RuntimeError("GetDIBits failed")

    image = Image.frombuffer("RGBA", (width, height), buf, "raw", "BGRA", 0, 1).convert("RGB")
    boxes = layout_boxes(width, height)
    name = element.strip()
    if name:
        if name not in boxes:
            known = ", ".join(sorted(boxes))
            raise RuntimeError(f"Unknown element {name!r}. Known elements: {known}")
        x, y, w, h = boxes[name]
        image = image.crop((x, y, x + w, y + h))
    CAPTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    image.save(CAPTURE_PATH, format="PNG")
    return {
        "path": str(CAPTURE_PATH),
        "width": image.width,
        "height": image.height,
        "element": name,
        "elements": sorted(boxes),
    }
