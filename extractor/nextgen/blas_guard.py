"""Temporarily limit loaded BLAS runtimes during small CPU matrix operations."""
from contextlib import ExitStack, contextmanager
import logging
import os
from threading import Lock


_LOG = logging.getLogger(__name__)
_lock = Lock()
_users = 0
_limits = None


def _blas_library(path):
    name = os.path.basename(path).lower()
    return "openblas" in name or "mkl_rt" in name or name.startswith("libblas.")


def _loaded_libraries(stack):
    import ctypes

    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32")
        enum_modules = kernel.K32EnumProcessModules
        enum_modules.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                 ctypes.POINTER(wintypes.DWORD))
        enum_modules.restype = wintypes.BOOL
        module_name = kernel.GetModuleFileNameW
        module_name.argtypes = (wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD)
        module_name.restype = wintypes.DWORD
        process = ctypes.c_void_p(-1)  # Current process pseudo-handle.
        size = wintypes.DWORD()
        modules = (ctypes.c_void_p * 256)()
        while enum_modules(process, ctypes.cast(modules, ctypes.c_void_p),
                           ctypes.sizeof(modules), ctypes.byref(size)):
            count = size.value // ctypes.sizeof(ctypes.c_void_p)
            if count <= len(modules):
                name = ctypes.create_unicode_buffer(32768)
                for handle in modules[:count]:
                    if module_name(handle, name, len(name)) and _blas_library(name.value):
                        yield ctypes.CDLL(name.value, handle=handle)
                return
            modules = (ctypes.c_void_p * count)()
    elif hasattr(os, "RTLD_NOLOAD") and os.path.isfile("/proc/self/maps"):
        from _ctypes import dlclose

        with open("/proc/self/maps", encoding="utf-8", errors="surrogateescape") as maps:
            paths = {line.split(None, 5)[-1].rstrip() for line in maps}
        for path in paths:
            if os.path.isabs(path) and _blas_library(path):
                lib = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
                stack.callback(dlclose, lib._handle)
                yield lib
    else:
        yield ctypes.CDLL(None)


def _limit_library(lib, stack):
    import ctypes

    for pattern in ("openblas_{}_num_threads", "openblas_{}_num_threads64_",
                    "scipy_openblas_{}_num_threads", "scipy_openblas_{}_num_threads64_"):
        get_threads = getattr(lib, pattern.format("get"), None)
        set_threads = getattr(lib, pattern.format("set"), None)
        if get_threads and set_threads:
            break
    else:
        get_threads = getattr(lib, "MKL_Get_Max_Threads", None) or getattr(lib, "mkl_get_max_threads", None)
        set_threads = getattr(lib, "MKL_Set_Num_Threads", None) or getattr(lib, "mkl_set_num_threads", None)
        if not (get_threads and set_threads):
            return
    get_threads.argtypes, get_threads.restype = [], ctypes.c_int
    set_threads.argtypes, set_threads.restype = [ctypes.c_int], None
    previous = get_threads()
    if previous > 1:
        stack.callback(set_threads, previous)
        set_threads(1)


def _install_limits():
    stack = ExitStack()
    try:
        from threadpoolctl import ThreadpoolController
        # threadpoolctl 3.1 restores every library in the controller, including OpenMP.
        controller = ThreadpoolController()
        if hasattr(controller, "select"):
            blas = controller.select(user_api="blas")
            if blas.lib_controllers:
                stack.enter_context(blas.limit(limits=1))
                return stack
    except Exception:
        # Frozen distributions may omit threadpoolctl or its loader support.
        _LOG.debug("BLAS controller unavailable, checking loaded libraries", exc_info=True)
    try:
        for lib in _loaded_libraries(stack):
            _limit_library(lib, stack)
    except Exception:
        _LOG.debug("Cannot inspect loaded BLAS libraries", exc_info=True)
    return stack


@contextmanager
def single_thread_blas():
    """Share process-wide limits across overlapping callers without serializing their work."""
    global _limits, _users
    with _lock:
        if not _users:
            _limits = _install_limits()
        _users += 1
    try:
        yield
    finally:
        with _lock:
            _users -= 1
            if not _users:
                try:
                    _limits.close()
                except Exception:
                    _LOG.warning("Could not restore BLAS thread limits", exc_info=True)
                finally:
                    _limits = None
