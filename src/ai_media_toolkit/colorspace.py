"""Colour space transforms for camera log footage, like DaVinci Resolve's Color Space Transform.

Log footage (S-Log3, LogC, V-Log, Canon Log 3, Apple Log, D-Log, ...) looks flat and grey because it squeezes
the camera's whole range into the file. This turns it into normal Rec.709 video: undo the log curve, convert
the camera's colour gamut to Rec.709, gently roll off the highlights instead of clipping them, and apply the
display gamma. The maths is baked into a 3D LUT, so it runs as fast as any LUT and can be exported as a .cube
for other apps.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .core import MediaError

# ------------------------------------------------------------------ log curves (code value 0-1 -> scene linear)


def _slog3(x: np.ndarray) -> np.ndarray:
    cv = x * 1023.0
    return np.where(cv >= 171.2102946929, (10.0 ** ((cv - 420.0) / 261.5)) * (0.18 + 0.01) - 0.01,
                    (cv - 95.0) * 0.01125000 / (171.2102946929 - 95.0))


def _logc3(x: np.ndarray) -> np.ndarray:  # ARRI LogC3, EI 800
    cut, a, b, c, d, e, f = 0.010591, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809
    return np.where(x > e * cut + f, (10.0 ** ((x - d) / c) - b) / a, (x - f) / e)


def _logc4(x: np.ndarray) -> np.ndarray:  # ARRI LogC4
    a = (2.0 ** 18 - 16) / 117.45
    b = (1023.0 - 95.0) / 1023.0
    c = 95.0 / 1023.0
    s = (7 * np.log(2) * 2 ** (7 - 14 * c / b)) / (a * b)
    t = (2 ** (14 * (-c / b) + 6) - 64) / a
    return np.where(x >= 0, (2.0 ** (14 * (x - c) / b + 6) - 64) / a, x * s + t)


def _vlog(x: np.ndarray) -> np.ndarray:
    b, c, d = 0.00873, 0.241514, 0.598206
    return np.where(x < 0.181, (x - 0.125) / 5.6, 10.0 ** ((x - d) / c) - b)


def _clog3(x: np.ndarray) -> np.ndarray:
    lin = np.where(x < 0.097465473, -(10.0 ** ((0.12783901 - x) / 0.36726845) - 1) / 14.98325,
                   np.where(x <= 0.15277891, (x - 0.12512219) / 1.9754798,
                            (10.0 ** ((x - 0.12240537) / 0.36726845) - 1) / 14.98325))
    return lin * 0.9


def _clog2(x: np.ndarray) -> np.ndarray:
    lin = np.where(x < 0.092864125, -(10.0 ** ((0.092864125 - x) / 0.24136077) - 1) / 87.09937546,
                   (10.0 ** ((x - 0.092864125) / 0.24136077) - 1) / 87.09937546)
    return lin * 0.9


def _apple_log(x: np.ndarray) -> np.ndarray:
    r0, rt, c, b, g, beta = -0.05641088, 0.01, 47.28711236, 0.00964052, 0.08550479, 0.69336945
    pt = c * (rt - r0) ** 2
    return np.where(x >= pt, 2.0 ** ((x - beta) / g) - b, np.where(x >= 0, np.sqrt(np.maximum(x, 0) / c) + r0, r0))


def _dlog(x: np.ndarray) -> np.ndarray:  # DJI D-Log
    return np.where(x <= 0.14, (x - 0.0929) / 6.025, (10.0 ** (3.89616 * x - 2.27752) - 0.0108) / 0.9892)


def _flog(x: np.ndarray) -> np.ndarray:  # Fujifilm F-Log
    a, b, c, d, e, f = 0.555556, 0.009468, 0.344676, 0.790453, 8.735631, 0.092864
    return np.where(x >= 0.100537775223865, (10.0 ** ((x - d) / c)) / a - b / a, (x - f) / e)


def _nlog(x: np.ndarray) -> np.ndarray:  # Nikon N-Log
    cv = x * 1023.0
    return np.where(cv < 452, ((cv / 650.0) ** 3) - 0.0075, np.exp((cv - 619.0) / 150.0))


def _hlg(x: np.ndarray) -> np.ndarray:  # HLG signal -> scene linear (0-1, then scaled up a little)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    return np.where(x <= 0.5, (x ** 2) / 3.0, (np.exp((x - c) / a) + b) / 12.0) * 2.0


def _acescct(x: np.ndarray) -> np.ndarray:  # ACEScct (Resolve's ACES grading space) -> ACES AP1 linear
    return np.where(x <= 0.155251141552511, (x - 0.0729055341958355) / 10.5402377416545, 2.0 ** (x * 17.52 - 9.72))


def _acescc(x: np.ndarray) -> np.ndarray:  # ACEScc -> ACES AP1 linear
    lo = (9.72 - 15) / 17.52
    v = 2.0 ** (np.minimum(x, 2.0) * 17.52 - 9.72)
    return np.where(x < lo, (v - 2.0 ** -16) * 2.0, v)


def acescct_encode(lin: np.ndarray) -> np.ndarray:
    lin = np.asarray(lin, np.float64)
    return np.where(lin <= 0.0078125, 10.5402377416545 * lin + 0.0729055341958355,
                    (np.log2(np.maximum(lin, 1e-10)) + 9.72) / 17.52)


def acescc_encode(lin: np.ndarray) -> np.ndarray:
    lin = np.asarray(lin, np.float64)
    return np.where(lin <= 0, (-16 + 9.72) / 17.52,
                    np.where(lin < 2.0 ** -15, (np.log2(2.0 ** -16 + np.maximum(lin, 0) * 0.5) + 9.72) / 17.52,
                             (np.log2(np.maximum(lin, 1e-10)) + 9.72) / 17.52))


# ------------------------------------------------------------------ gamuts (CIE xy primaries, D65 unless noted)

PRIMARIES = {
    "rec709": ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
    "rec2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
    "p3": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
    "sgamut3": ((0.730, 0.280), (0.140, 0.855), (0.100, -0.050)),
    "sgamut3cine": ((0.766, 0.275), (0.225, 0.800), (0.089, -0.087)),
    "awg3": ((0.6840, 0.3130), (0.2210, 0.8480), (0.0861, -0.1020)),
    "awg4": ((0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308)),
    "vgamut": ((0.730, 0.280), (0.165, 0.840), (0.100, -0.030)),
    "cinema_gamut": ((0.740, 0.270), (0.170, 1.140), (0.080, -0.100)),
    "dgamut": ((0.71, 0.31), (0.21, 0.88), (0.09, -0.08)),
    "fgamut": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
    "ngamut": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
    "ap0": ((0.7347, 0.2653), (0.0, 1.0), (0.0001, -0.0770)),  # ACES2065-1
    "ap1": ((0.713, 0.293), (0.165, 0.830), (0.128, 0.044)),  # ACEScg, ACEScct, ACEScc
}
D65 = (0.3127, 0.3290)
ACES_WHITE = (0.32168, 0.33767)
WHITES = {"ap0": ACES_WHITE, "ap1": ACES_WHITE}
_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])

# name -> (curve, gamut, description)
PROFILES: dict[str, tuple[Callable[[np.ndarray], np.ndarray], str, str]] = {
    "slog3": (_slog3, "sgamut3cine", "Sony S-Log3 / S-Gamut3.Cine (FX3, FX30, A7S III, A7 IV, FX6)"),
    "slog3_sgamut3": (_slog3, "sgamut3", "Sony S-Log3 / S-Gamut3"),
    "logc3": (_logc3, "awg3", "ARRI LogC3 / Wide Gamut 3 (Alexa Mini, Amira)"),
    "logc4": (_logc4, "awg4", "ARRI LogC4 / Wide Gamut 4 (Alexa 35)"),
    "vlog": (_vlog, "vgamut", "Panasonic V-Log / V-Gamut (GH5, GH6, S5)"),
    "clog3": (_clog3, "cinema_gamut", "Canon Log 3 / Cinema Gamut (R5, R6, C70)"),
    "clog2": (_clog2, "cinema_gamut", "Canon Log 2 / Cinema Gamut"),
    "apple_log": (_apple_log, "rec2020", "Apple Log (iPhone 15 Pro and later)"),
    "dlog": (_dlog, "dgamut", "DJI D-Log / D-Gamut (drones, Osmo, Ronin)"),
    "flog": (_flog, "fgamut", "Fujifilm F-Log"),
    "nlog": (_nlog, "ngamut", "Nikon N-Log"),
    "hlg": (_hlg, "rec2020", "HLG (Rec.2100) footage"),
    "acescct": (_acescct, "ap1", "ACEScct (ACES grading space, as from Resolve in ACES mode)"),
    "acescc": (_acescc, "ap1", "ACEScc (older ACES grading space)"),
}
ALIASES = {"s-log3": "slog3", "slog": "slog3", "sony": "slog3", "logc": "logc3", "arri": "logc3", "v-log": "vlog",
           "panasonic": "vlog", "canon": "clog3", "c-log3": "clog3", "clog": "clog3", "iphone": "apple_log",
           "applelog": "apple_log", "d-log": "dlog", "dji": "dlog", "f-log": "flog", "fuji": "flog",
           "n-log": "nlog", "nikon": "nlog", "aces_cct": "acescct", "aces": "acescct", "aces_cc": "acescc"}


def _rgb_to_xyz(prim: tuple, white: tuple = D65) -> np.ndarray:
    xy = np.array(prim, np.float64)
    xyz = np.stack([xy[:, 0] / xy[:, 1], np.ones(3), (1 - xy[:, 0] - xy[:, 1]) / xy[:, 1]], axis=0)
    wx, wy = white
    w = np.array([wx / wy, 1.0, (1 - wx - wy) / wy])
    s = np.linalg.solve(xyz, w)
    return xyz * s[None, :]


def _xyz_of(white: tuple) -> np.ndarray:
    return np.array([white[0] / white[1], 1.0, (1 - white[0] - white[1]) / white[1]])


def _adapt(src_white: tuple, dst_white: tuple) -> np.ndarray:
    """Bradford chromatic adaptation between two white points (ACES white to D65 and back)."""
    if src_white == dst_white:
        return np.eye(3)
    a, b = _BRADFORD @ _xyz_of(src_white), _BRADFORD @ _xyz_of(dst_white)
    return np.linalg.inv(_BRADFORD) @ np.diag(b / a) @ _BRADFORD


def gamut_matrix(src: str, dst: str = "rec709") -> np.ndarray:
    ws, wd = WHITES.get(src, D65), WHITES.get(dst, D65)
    return np.linalg.inv(_rgb_to_xyz(PRIMARIES[dst], wd)) @ _adapt(ws, wd) @ _rgb_to_xyz(PRIMARIES[src], ws)


# ACES output transform for SDR Rec.709 (Stephen Hill's fit of the ACES 1.x RRT + Rec.709 ODT),
# working on linear Rec.709 in and linear display light out.
_ACES_IN = np.array([[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]])
_ACES_OUT = np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]])


def aces_odt(lin709: np.ndarray) -> np.ndarray:
    v = np.maximum(lin709, 0) @ _ACES_IN.T
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)
    return np.clip(v @ _ACES_OUT.T, 0, 1)


def aces_odt_inverse(disp709: np.ndarray) -> np.ndarray:
    """Display Rec.709 light back to scene light, so Rec.709 footage can join an ACES project (Resolve's
    inverse output transform)."""
    y = np.clip(np.asarray(disp709, np.float64), 0, 1) @ np.linalg.inv(_ACES_OUT).T
    y = np.clip(y, 0, 1.0)
    a = 1 - 0.983729 * y
    b = 0.0245786 - 0.432951 * y
    c = -(0.000090537 + 0.238081 * y)
    v = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    return v @ np.linalg.inv(_ACES_IN).T


def resolve_profile(name: str) -> str:
    key = name.lower().strip().replace(" ", "_")
    key = ALIASES.get(key, ALIASES.get(key.replace("_", "-"), key))
    if key not in PROFILES:
        raise MediaError(f"Unknown log profile {name!r}. Options: " +
                         "; ".join(f"{k} ({v[2]})" for k, v in PROFILES.items()))
    return key


def _tonemap(lin: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return np.clip(lin, 0, 1)
    if mode == "soft":  # filmic curve (Narkowicz ACES fit), mid grey lands near 0.42 after gamma
        x = np.maximum(lin, 0) * 0.85
        return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    if mode == "aces":  # the ACES 1.x look (RRT + Rec.709 output transform), as in Resolve's ACES mode
        return aces_odt(lin)
    if mode == "luminance":  # keeps hues: compress brightness only
        y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        y = np.maximum(y, 1e-6)
        ym = y / (1 + y / 4.0) * 1.25
        return np.clip(lin * (ym / y)[..., None], 0, 1)
    raise MediaError("tone_map is soft (filmic roll-off), aces (the ACES look), luminance (keeps hues) or none.")


def _rec709_oetf(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    return np.where(v < 0.018, 4.5 * v, 1.099 * v ** 0.45 - 0.099)


def log_to_rec709_lut(profile: str, *, size: int = 33, exposure: float = 0.0, tone_map: str = "soft",
                      saturation: float = 1.0) -> np.ndarray:
    """A [b][g][r] LUT (as written to .cube) that turns log footage into Rec.709."""
    from .lut_tools import identity_grid

    key = resolve_profile(profile)
    curve, gamut, _ = PROFILES[key]
    grid = identity_grid(size).astype(np.float64)
    lin = curve(grid)
    lin = lin @ gamut_matrix(gamut).T
    lin = lin * (2.0 ** exposure)
    if saturation != 1.0:
        y = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])[..., None]
        lin = y + (lin - y) * saturation
    disp = _tonemap(lin, tone_map)
    return _rec709_oetf(disp).astype(np.float32)


# ------------------------------------------------------------------ ops (image_edit, video_edit, video_grade, lut_create)

import functools  # noqa: E402

from PIL import Image  # noqa: E402
from pydantic import field_validator  # noqa: E402

from . import image_ops as I  # noqa: E402


class ColorSpace(I.Op):
    """Convert camera log footage or photos to normal Rec.709 (like Resolve's Color Space Transform).
    profile: slog3, slog3_sgamut3, logc3, logc4, vlog, clog3, clog2, apple_log, dlog, flog, nlog, hlg, acescct,
    acescc (camera brand names work too: sony, arri, panasonic, canon, iphone, dji, fuji, nikon). exposure in
    stops, tone_map soft (filmic highlight roll-off, default), aces (the ACES 1.x output look), luminance
    (keeps hues) or none (hard clip),
    saturation multiplier, strength 0-1."""
    profile: str
    exposure: float = 0.0
    tone_map: str = "soft"
    saturation: float = 1.0
    strength: float = 1.0

    @field_validator("profile")
    @classmethod
    def _p(cls, v: str) -> str:
        return resolve_profile(v)

    @field_validator("tone_map")
    @classmethod
    def _t(cls, v: str) -> str:
        if v not in ("soft", "aces", "luminance", "none"):
            raise ValueError("tone_map is soft, aces, luminance or none")
        return v

    @field_validator("exposure")
    @classmethod
    def _e(cls, v: float) -> float:
        if not -6 <= v <= 6:
            raise ValueError("exposure is in stops, -6 to 6")
        return v

    @field_validator("saturation")
    @classmethod
    def _s(cls, v: float) -> float:
        if not 0 <= v <= 3:
            raise ValueError("saturation is 0 to 3 (1 = unchanged)")
        return v


@functools.lru_cache(maxsize=16)
def cached_lut(profile: str, exposure: float, tone_map: str, saturation: float, size: int = 33) -> np.ndarray:
    return log_to_rec709_lut(profile, size=size, exposure=exposure, tone_map=tone_map, saturation=saturation)


def _lut_for(p: ColorSpace) -> np.ndarray:
    from .lut_tools import blend_with_identity

    lut = cached_lut(p.profile, round(p.exposure, 3), p.tone_map, round(p.saturation, 3))
    return blend_with_identity(lut, p.strength) if p.strength < 1 else lut


def color_space(im: Image.Image, p: ColorSpace) -> Image.Image:
    im = I.to_rgba(im)
    rgb, alpha = I._split_alpha(im)
    return I._join_alpha(I.apply_lut_array(rgb, _lut_for(p)), alpha)


def _video_color_space(g, p: ColorSpace, resolve, tmp) -> None:
    from . import video_ops as V
    from .lut_tools import write_cube

    path = write_cube(_lut_for(p), tmp(".cube"), title=f"{p.profile} to Rec.709")
    g.vf(f"lut3d=file='{V._esc_path(path)}'")


# ------------------------------------------------------------------ ACES

ACES_IO = ("rec709", "srgb", "acescct", "acescc")


def _srgb_eotf(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _rec709_eotf_inv_oetf(v: np.ndarray) -> np.ndarray:  # undo the Rec.709 camera curve
    return np.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))


def _srgb_oetf(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def aces_lut(src: str, dst: str, *, size: int = 33, exposure: float = 0.0) -> np.ndarray:
    """A [b][g][r] LUT for an ACES transform from src (a camera log, acescct/acescc, rec709 or srgb) to dst."""
    from .lut_tools import identity_grid

    grid = identity_grid(size).astype(np.float64)
    if src in ("rec709", "srgb"):
        disp = _rec709_eotf_inv_oetf(grid) if src == "rec709" else _srgb_eotf(grid)
        lin709 = aces_odt_inverse(disp)
    else:
        curve, gamut, _ = PROFILES[resolve_profile(src)]
        lin709 = curve(grid) @ gamut_matrix(gamut, "rec709").T
    lin709 = lin709 * (2.0 ** exposure)
    if dst in ("rec709", "srgb"):
        disp = aces_odt(lin709)
        out = _rec709_oetf(disp) if dst == "rec709" else _srgb_oetf(disp)
    else:
        ap1 = lin709 @ gamut_matrix("rec709", "ap1").T
        out = acescct_encode(ap1) if dst == "acescct" else acescc_encode(ap1)
    return np.clip(out, 0, 1).astype(np.float32)


class AcesTransform(I.Op):
    """ACES colour management, like DaVinci Resolve's ACES mode or an ACES Transform node.
    input: a camera log (slog3, logc3, logc4, vlog, clog3, apple_log, dlog, flog, nlog, hlg, ...), acescct,
    acescc, rec709 or srgb (normal video or photos, brought in through the inverse output transform so they sit
    with log shots). output: rec709 or srgb (the ACES 1.x output look: filmic contrast, highlights roll off),
    or acescct / acescc (to grade in the ACES log space, then finish with input acescct, output rec709).
    exposure in stops, strength 0-1. Matching shots from different cameras: send each through its own input
    to acescct, grade, then all through acescct to rec709."""
    input: str = "rec709"
    output: str = "rec709"
    exposure: float = 0.0
    strength: float = 1.0

    @field_validator("input")
    @classmethod
    def _i(cls, v: str) -> str:
        k = v.lower().strip().replace("-", "").replace(" ", "_")
        k = {"709": "rec709", "rec.709": "rec709", "bt709": "rec709", "s_rgb": "srgb"}.get(k, k)
        return k if k in ("rec709", "srgb") else resolve_profile(v)

    @field_validator("output")
    @classmethod
    def _o(cls, v: str) -> str:
        k = v.lower().strip().replace("-", "").replace(" ", "_")
        k = {"709": "rec709", "rec.709": "rec709", "bt709": "rec709", "aces_cct": "acescct", "aces_cc": "acescc"}.get(k, k)
        if k not in ACES_IO:
            raise ValueError(f"output is one of {', '.join(ACES_IO)}")
        return k

    @field_validator("exposure")
    @classmethod
    def _e(cls, v: float) -> float:
        if not -6 <= v <= 6:
            raise ValueError("exposure is in stops, -6 to 6")
        return v


@functools.lru_cache(maxsize=16)
def _cached_aces(src: str, dst: str, exposure: float) -> np.ndarray:
    return aces_lut(src, dst, exposure=exposure)


def _aces_for(p: AcesTransform) -> np.ndarray:
    from .lut_tools import blend_with_identity

    lut = _cached_aces(p.input, p.output, round(p.exposure, 3))
    return blend_with_identity(lut, p.strength) if p.strength < 1 else lut


def aces_transform(im: Image.Image, p: AcesTransform) -> Image.Image:
    im = I.to_rgba(im)
    rgb, alpha = I._split_alpha(im)
    return I._join_alpha(I.apply_lut_array(rgb, _aces_for(p)), alpha)


def _video_aces(g, p: AcesTransform, resolve, tmp) -> None:
    from . import video_ops as V
    from .lut_tools import write_cube

    path = write_cube(_aces_for(p), tmp(".cube"), title=f"ACES {p.input} to {p.output}")
    g.vf(f"lut3d=file='{V._esc_path(path)}'")


def _register() -> None:
    from . import video_ops as V

    I._reg("color_space", ColorSpace, color_space)
    V.VIDEO_OPS["color_space"] = ColorSpace
    V.EXTRA_HANDLERS[ColorSpace] = _video_color_space
    I._reg("aces_transform", AcesTransform, aces_transform)
    V.VIDEO_OPS["aces_transform"] = AcesTransform
    V.EXTRA_HANDLERS[AcesTransform] = _video_aces


_register()
