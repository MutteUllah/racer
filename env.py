"""The racing environment.

Prefers the compiled C library in src/ (fastest). If it is missing or cannot be
loaded -- a Windows machine with no C toolchain, or a .so built for another
platform -- it transparently falls back to the pure-NumPy port in env_py.py,
which behaves identically and needs nothing but NumPy.

Set WM_PURE_PYTHON=1 to force the NumPy version.
"""
import ctypes, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
OBS_SHAPE = (64, 64, 3)

# Candidate library names, most likely first for this platform.
if sys.platform == "win32":      _NAMES = ["libenv.dll", "env.dll", "libenv.so"]
elif sys.platform == "darwin":   _NAMES = ["libenv.dylib", "libenv.so"]
else:                            _NAMES = ["libenv.so", "libenv.dylib"]

_LIB = None
if not os.environ.get("WM_PURE_PYTHON"):
    for _n in _NAMES:
        _p = os.path.join(_HERE, "src", _n)
        if not os.path.exists(_p):
            continue
        try:
            _LIB = ctypes.CDLL(_p)
            break
        except OSError:
            continue   # e.g. a Linux .so on Windows -> WinError 193

if _LIB is None:
    # ---- NumPy fallback -------------------------------------------------
    from env_py import RaceEnv, collect, set_wavy, TW as TRACK_W      # noqa: F401
    if not os.environ.get("WM_PURE_PYTHON") and not os.environ.get("WM_QUIET"):
        print("[worldcar] using the NumPy environment (no compiled library in src/). "
              "Same results, slightly slower; see the README to build the C version. "
              "WM_QUIET=1 hides this.", file=sys.stderr)
else:
    # ---- compiled C library ---------------------------------------------
    _LIB.env_new.restype = ctypes.c_void_p
    _LIB.env_free.argtypes = [ctypes.c_void_p]
    _LIB.env_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    _LIB.env_step.argtypes = [ctypes.c_void_p, ctypes.c_double,
                              ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    _LIB.env_step.restype = ctypes.c_int
    _LIB.env_render.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    _LIB.env_offset.argtypes = [ctypes.c_void_p]; _LIB.env_offset.restype = ctypes.c_double
    _LIB.env_direction.argtypes = [ctypes.c_void_p]; _LIB.env_direction.restype = ctypes.c_int
    _LIB.env_track_width.restype = ctypes.c_double
    _LIB.env_set_wavy.argtypes = [ctypes.c_int]
    _LIB.env_collect.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_double, ctypes.c_double,
                                 ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
                                 ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
                                 ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)]

    TRACK_W = _LIB.env_track_width()

    def set_wavy(on=True):
        """Switch to the track family whose curvature changes sign."""
        _LIB.env_set_wavy(1 if on else 0)

    class RaceEnv:
        """Fixed forward speed, 1-D steering action in [-1, 1], 64x64x3 egocentric view."""

        def __init__(self, max_T=250):
            self._e = _LIB.env_new()
            self.max_T = max_T
            self._buf = np.zeros(64 * 64 * 3, dtype=np.uint8)

        def reset(self, seed=0):
            _LIB.env_reset(self._e, ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF))
            return self.render()

        def step(self, a):
            r = ctypes.c_double(0.0)
            done = _LIB.env_step(self._e, ctypes.c_double(float(a)), ctypes.byref(r), self.max_T)
            return self.render(), r.value, bool(done)

        def render(self):
            _LIB.env_render(self._e, self._buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            return self._buf.reshape(OBS_SHAPE).copy()

        @property
        def offset(self):
            return _LIB.env_offset(self._e) / TRACK_W

        @property
        def direction(self):
            return _LIB.env_direction(self._e)

        def __del__(self):
            try: _LIB.env_free(self._e)
            except Exception: pass

    def collect(seed0, n_ep, max_T, noise=0.22, bias=0.55):
        """Run n_ep episodes under the exploratory policy, entirely inside C."""
        F = np.zeros((n_ep, max_T, 64, 64, 3), dtype=np.uint8)
        A = np.zeros((n_ep, max_T), dtype=np.float32)
        R = np.zeros((n_ep, max_T), dtype=np.float32)
        D = np.zeros((n_ep, max_T), dtype=np.uint8)
        O = np.zeros((n_ep, max_T), dtype=np.float32)
        L = np.zeros(n_ep, dtype=np.int32)
        _LIB.env_collect(ctypes.c_uint64(seed0), n_ep, max_T,
                         ctypes.c_double(noise), ctypes.c_double(bias),
                         F.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                         A.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         R.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         D.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                         L.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                         O.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return F, A, R, D, L, O
