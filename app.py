# app.py
# ------------------------------------------------------------
# Palette Randomizer + Hue Family Remapper (Streamlit)
#
# Goal:
# - Upload an image
# - Remap colors "consistently" across the whole image:
#   * Global hue rotation
#   * Shuffle hue families (e.g., all blues -> greens, reds -> purples, etc.)
#   * Optional: build a palette from the image (k colors) and remap each cluster to another cluster
# - Keep shading/brightness consistent so it looks natural
#
# Install:
#   pip install streamlit pillow numpy
#
# Run:
#   streamlit run app.py
# ------------------------------------------------------------

import io
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import streamlit as st
from PIL import Image, ImageOps


# ----------------------------
# Basic helpers
# ----------------------------
def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def resize_keep_aspect(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    s = max_side / max(w, h)
    return img.resize((int(round(w * s)), int(round(h * s))), Image.LANCZOS)


def pil_to_np_rgb(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"), dtype=np.uint8)


def np_rgb_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


# ----------------------------
# Color conversions (vectorized)
# ----------------------------
def rgb_u8_to_float(rgb_u8: np.ndarray) -> np.ndarray:
    return rgb_u8.astype(np.float32) / 255.0


def float_to_rgb_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def srgb_to_lin(c: np.ndarray) -> np.ndarray:
    a = 0.055
    return np.where(c <= 0.04045, c / 12.92, ((c + a) / (1 + a)) ** 2.4)


def lin_to_srgb(c: np.ndarray) -> np.ndarray:
    a = 0.055
    return np.where(c <= 0.0031308, 12.92 * c, (1 + a) * (c ** (1 / 2.4)) - a)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """
    rgb: (...,3) in [0,1]
    returns hsv: (...,3) with h in [0,1), s in [0,1], v in [0,1]
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    h = np.zeros_like(mx)
    s = np.zeros_like(mx)
    v = mx

    # saturation
    s = np.where(mx == 0, 0, diff / (mx + 1e-8))

    # hue
    mask = diff > 1e-8
    # where max == r
    idx = (mx == r) & mask
    h[idx] = ((g[idx] - b[idx]) / (diff[idx] + 1e-8)) % 6.0
    # where max == g
    idx = (mx == g) & mask
    h[idx] = ((b[idx] - r[idx]) / (diff[idx] + 1e-8)) + 2.0
    # where max == b
    idx = (mx == b) & mask
    h[idx] = ((r[idx] - g[idx]) / (diff[idx] + 1e-8)) + 4.0

    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """
    hsv: (...,3) with h in [0,1), s,v in [0,1]
    returns rgb: (...,3) in [0,1]
    """
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    h6 = (h % 1.0) * 6.0
    i = np.floor(h6).astype(np.int32)
    f = h6 - i

    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    i_mod = i % 6
    r = np.zeros_like(v)
    g = np.zeros_like(v)
    b = np.zeros_like(v)

    m0 = i_mod == 0
    r[m0], g[m0], b[m0] = v[m0], t[m0], p[m0]
    m1 = i_mod == 1
    r[m1], g[m1], b[m1] = q[m1], v[m1], p[m1]
    m2 = i_mod == 2
    r[m2], g[m2], b[m2] = p[m2], v[m2], t[m2]
    m3 = i_mod == 3
    r[m3], g[m3], b[m3] = p[m3], q[m3], v[m3]
    m4 = i_mod == 4
    r[m4], g[m4], b[m4] = t[m4], p[m4], v[m4]
    m5 = i_mod == 5
    r[m5], g[m5], b[m5] = v[m5], p[m5], q[m5]

    return np.stack([r, g, b], axis=-1)


# ----------------------------
# Hue-family mapping
# ----------------------------
FAMILIES = [
    ("Red", 0.00),
    ("Orange", 0.0833),
    ("Yellow", 0.1667),
    ("Green", 0.3333),
    ("Cyan", 0.5000),
    ("Blue", 0.6667),
    ("Purple", 0.7778),
    ("Magenta", 0.9167),
]


def family_centers() -> np.ndarray:
    return np.array([c for _, c in FAMILIES], dtype=np.float32)


def family_names() -> List[str]:
    return [n for n, _ in FAMILIES]


def assign_family(h: np.ndarray) -> np.ndarray:
    """
    h: (...,) hue in [0,1)
    returns family index in [0..7] by nearest center on circle
    """
    centers = family_centers()[None, ...]  # (1,8)
    # circular distance
    d = np.abs(h[..., None] - centers)
    d = np.minimum(d, 1.0 - d)
    return np.argmin(d, axis=-1).astype(np.int32)


def make_family_permutation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    perm = np.arange(len(FAMILIES), dtype=np.int32)
    rng.shuffle(perm)
    return perm


def remap_hue_by_family(hsv: np.ndarray, perm: np.ndarray, preserve_within_family: bool, strength: float) -> np.ndarray:
    """
    perm: maps old_family -> new_family
    preserve_within_family:
      - True: keep relative offset from family center (shades stay consistent)
      - False: snap to new family center (strong categorical look)
    strength: 0..1 blend between original hue and target hue
    """
    h = hsv[..., 0]
    fam = assign_family(h)
    old_centers = family_centers()
    new_centers = old_centers[perm]

    old_c = old_centers[fam]
    new_c = new_centers[fam]

    if preserve_within_family:
        # compute signed offset on circle from old center
        # choose direction with smallest magnitude
        d = h - old_c
        d = (d + 0.5) % 1.0 - 0.5  # wrap to [-0.5,0.5)
        target = (new_c + d) % 1.0
    else:
        target = new_c

    t = clamp01(strength)
    # circular interpolate from h to target
    # map to angle for interpolation
    a0 = h * 2.0 * math.pi
    a1 = target * 2.0 * math.pi
    # shortest arc
    da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    a = a0 + t * da
    h2 = (a / (2.0 * math.pi)) % 1.0

    out = hsv.copy()
    out[..., 0] = h2
    return out


def global_hue_rotate(hsv: np.ndarray, degrees: float) -> np.ndarray:
    out = hsv.copy()
    out[..., 0] = (out[..., 0] + (degrees / 360.0)) % 1.0
    return out


def apply_sat_val_controls(hsv: np.ndarray, sat_mult: float, val_mult: float, sat_add: float, val_add: float) -> np.ndarray:
    out = hsv.copy()
    out[..., 1] = np.clip(out[..., 1] * float(sat_mult) + float(sat_add), 0.0, 1.0)
    out[..., 2] = np.clip(out[..., 2] * float(val_mult) + float(val_add), 0.0, 1.0)
    return out


# ----------------------------
# Palette clustering + remap
# ----------------------------
def kmeans_pp_init(features: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    N, D = features.shape
    centers = np.empty((k, D), dtype=np.float32)
    centers[0] = features[rng.integers(0, N)]
    d2 = np.full((N,), np.inf, dtype=np.float32)
    for i in range(1, k):
        diff = features - centers[i - 1][None, :]
        d2 = np.minimum(d2, np.sum(diff * diff, axis=1))
        probs = d2 / (np.sum(d2) + 1e-8)
        centers[i] = features[rng.choice(N, p=probs)]
    return centers


def run_kmeans(features: np.ndarray, k: int, iters: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    centers = kmeans_pp_init(features, k, rng)
    N = features.shape[0]
    labels = np.zeros((N,), dtype=np.int32)

    for _ in range(iters):
        # assign in one shot (N,k) might be too big; chunk
        chunk = 200000
        c2 = np.sum(centers * centers, axis=1, keepdims=True).T  # (1,k)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            X = features[s:e]
            x2 = np.sum(X * X, axis=1, keepdims=True)
            xc = X @ centers.T
            d2 = x2 - 2.0 * xc + c2
            labels[s:e] = np.argmin(d2, axis=1).astype(np.int32)

        # update
        new_centers = np.zeros_like(centers)
        for i in range(k):
            m = labels == i
            if np.any(m):
                new_centers[i] = features[m].mean(axis=0)
            else:
                new_centers[i] = features[rng.integers(0, N)]
        centers = new_centers

    return labels, centers


def palette_remap(rgb_u8: np.ndarray, k: int, iters: int, seed: int, mode: str) -> np.ndarray:
    """
    mode:
      - "Shuffle clusters": cluster centers are permuted; each pixel's cluster -> new cluster
      - "Random new palette": cluster centers replaced by random colors (keeps shading-ish per cluster)
    """
    H, W, _ = rgb_u8.shape
    rgb = rgb_u8.astype(np.float32) / 255.0
    lin = srgb_to_lin(rgb.reshape(-1, 3))

    labels, centers = run_kmeans(lin, k=k, iters=iters, seed=seed)  # centers in linear
    rng = np.random.default_rng(int(seed) + 999)

    if mode == "Shuffle clusters":
        perm = np.arange(k, dtype=np.int32)
        rng.shuffle(perm)
        new_centers = centers[perm]
    else:
        # random palette in sRGB -> linear
        pal = rng.uniform(0.0, 1.0, size=(k, 3)).astype(np.float32)
        new_centers = srgb_to_lin(pal)

    out_lin = new_centers[labels].reshape(H, W, 3)
    out = lin_to_srgb(np.clip(out_lin, 0.0, 1.0))
    return float_to_rgb_u8(out)


# ----------------------------
# Main pipeline
# ----------------------------
@dataclass
class Params:
    max_side: int

    method: str
    seed: int

    # Hue-family shuffle settings
    family_strength: float
    preserve_within_family: bool

    # Global hue rotate
    hue_rotate_deg: float

    # General sat/val controls
    sat_mult: float
    val_mult: float
    sat_add: float
    val_add: float

    # Optional "protect neutrals"
    protect_neutrals: bool
    neutral_sat_thresh: float

    # Cluster palette mode
    cluster_k: int
    cluster_iters: int
    cluster_mode: str


@st.cache_data(show_spinner=False)
def process_image(image_bytes: bytes, p: Params) -> bytes:
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = resize_keep_aspect(img, p.max_side)

    rgb_u8 = pil_to_np_rgb(img)
    H, W, _ = rgb_u8.shape

    if p.method.startswith("Cluster"):
        out_u8 = palette_remap(
            rgb_u8,
            k=int(p.cluster_k),
            iters=int(p.cluster_iters),
            seed=int(p.seed),
            mode=p.cluster_mode,
        )
        out = Image.fromarray(out_u8, mode="RGB")
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()

    # Hue-space methods
    rgb = rgb_u8.astype(np.float32) / 255.0
    hsv = rgb_to_hsv(rgb)

    # optional: protect neutrals (low saturation pixels keep original hue)
    if p.protect_neutrals:
        neutral_mask = hsv[..., 1] < float(p.neutral_sat_thresh)
    else:
        neutral_mask = None

    if p.method == "Hue-family shuffle (Blue->Green style)":
        perm = make_family_permutation(p.seed)
        hsv2 = remap_hue_by_family(
            hsv,
            perm=perm,
            preserve_within_family=bool(p.preserve_within_family),
            strength=float(p.family_strength),
        )
    elif p.method == "Global hue rotation":
        hsv2 = global_hue_rotate(hsv, degrees=float(p.hue_rotate_deg))
    else:
        # combined
        perm = make_family_permutation(p.seed)
        hsv2 = remap_hue_by_family(
            hsv,
            perm=perm,
            preserve_within_family=bool(p.preserve_within_family),
            strength=float(p.family_strength),
        )
        hsv2 = global_hue_rotate(hsv2, degrees=float(p.hue_rotate_deg))

    hsv2 = apply_sat_val_controls(
        hsv2,
        sat_mult=float(p.sat_mult),
        val_mult=float(p.val_mult),
        sat_add=float(p.sat_add),
        val_add=float(p.val_add),
    )

    if neutral_mask is not None:
        hsv2[..., 0][neutral_mask] = hsv[..., 0][neutral_mask]
        hsv2[..., 1][neutral_mask] = hsv[..., 1][neutral_mask]
        hsv2[..., 2][neutral_mask] = hsv[..., 2][neutral_mask]

    out_rgb = hsv_to_rgb(hsv2)
    out_u8 = float_to_rgb_u8(out_rgb)

    out = Image.fromarray(out_u8, mode="RGB")
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Palette Randomizer / Color Remapper", page_icon="🎨", layout="wide")

st.title("🎨 Palette Randomizer / Color Remapper")
st.caption(
    "Consistently remap colors across an image—e.g., shift all blues to greens—while preserving shading."
)

left, right = st.columns([1, 1], gap="large")

with left:
    up = st.file_uploader("Upload an image (PNG/JPG/WebP)", type=["png", "jpg", "jpeg", "webp"])

    st.subheader("Output size")
    max_side = st.slider("Max output size (largest side, px)", 256, 22000, 1200, 32) # set max to 10x size

    st.subheader("Remap method")
    method = st.radio(
        "Choose a method",
        [
            "Hue-family shuffle (Blue->Green style)",
            "Global hue rotation",
            "Family shuffle + hue rotation (combined)",
            "Cluster palette remap (k-means)",
        ],
        index=0,
    )

    seed = st.number_input("Random seed", min_value=0, max_value=10_000_000, value=42, step=1)

    st.subheader("Protect neutrals (optional)")
    protect_neutrals = st.checkbox("Keep grays/whites/blacks mostly unchanged", value=True)
    neutral_sat_thresh = st.slider("Neutral saturation threshold", 0.0, 0.4, 0.10, 0.01)

    # Method-specific controls
    family_strength = 1.0
    preserve_within_family = True
    hue_rotate_deg = 0.0

    if method in ["Hue-family shuffle (Blue->Green style)", "Family shuffle + hue rotation (combined)"]:
        st.subheader("Hue-family shuffle settings")
        family_strength = st.slider("Remap strength", 0.0, 1.0, 1.0, 0.01)
        preserve_within_family = st.checkbox(
            "Preserve within-family shade (recommended)",
            value=True,
            help="Keeps 'light blue' becoming 'light green' rather than snapping all blues to the same green.",
        )

        # show the permutation
        perm = make_family_permutation(seed)
        src_names = family_names()
        dst_names = [src_names[i] for i in perm]
        with st.expander("See the current random mapping (by family)", expanded=False):
            for i, name in enumerate(src_names):
                st.write(f"- {name} → {dst_names[i]}")

    if method in ["Global hue rotation", "Family shuffle + hue rotation (combined)"]:
        st.subheader("Global hue rotation")
        hue_rotate_deg = st.slider("Rotate hue (degrees)", -180.0, 180.0, 35.0, 1.0)

    if method == "Cluster palette remap (k-means)":
        st.subheader("Cluster palette remap settings")
        cluster_k = st.slider("Palette size (k)", 4, 48, 12, 1)
        cluster_iters = st.slider("K-means iterations", 2, 20, 8, 1)
        cluster_mode = st.radio("Cluster remap mode", ["Shuffle clusters", "Random new palette"], horizontal=True)
    else:
        cluster_k = 12
        cluster_iters = 8
        cluster_mode = "Shuffle clusters"

    st.subheader("Global saturation / brightness")
    sat_mult = st.slider("Saturation multiplier", 0.3, 2.5, 1.05, 0.01)
    val_mult = st.slider("Brightness multiplier", 0.3, 2.5, 1.00, 0.01)
    sat_add = st.slider("Saturation add", -0.4, 0.4, 0.00, 0.01)
    val_add = st.slider("Brightness add", -0.4, 0.4, 0.00, 0.01)

with right:
    if up is None:
        st.info("Upload an image to preview palette randomization.")
    else:
        image_bytes = up.getvalue()
        src = Image.open(io.BytesIO(image_bytes))
        src = ImageOps.exif_transpose(src).convert("RGB")

        st.subheader("Original")
        st.image(src, use_container_width=True)

        params = Params(
            max_side=int(max_side),
            method=method,
            seed=int(seed),
            family_strength=float(family_strength),
            preserve_within_family=bool(preserve_within_family),
            hue_rotate_deg=float(hue_rotate_deg),
            sat_mult=float(sat_mult),
            val_mult=float(val_mult),
            sat_add=float(sat_add),
            val_add=float(val_add),
            protect_neutrals=bool(protect_neutrals),
            neutral_sat_thresh=float(neutral_sat_thresh),
            cluster_k=int(cluster_k),
            cluster_iters=int(cluster_iters),
            cluster_mode=str(cluster_mode),
        )

        with st.spinner("Applying color remap…"):
            out_png = process_image(image_bytes, params)

        st.subheader("Remapped output")
        st.image(out_png, use_container_width=True)

        st.download_button(
            "Download PNG",
            data=out_png,
            file_name="palette_randomized.png",
            mime="image/png",
            use_container_width=True,
        )

st.markdown("---")
st.markdown(
    "### How the remapping stays consistent\n"
    "- **Hue-family shuffle** groups pixels into broad hue families (red/orange/yellow/green/cyan/blue/purple/magenta) and then "
    "randomly permutes those families. With **Preserve within-family shade** on, the program keeps the pixel’s relative offset "
    "within its original family so *light blue → light green* instead of collapsing all blues into one green.\n"
    "- **Global hue rotation** shifts everything around the color wheel by the same amount.\n"
    "- **Cluster palette remap** learns an image palette (k colors) and remaps each cluster to another cluster or a random palette.\n"
)
