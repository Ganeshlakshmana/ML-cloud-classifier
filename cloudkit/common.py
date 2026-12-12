"""Shared helpers: crash-proof image loading, dataset discovery, fisheye mask,
worst-case augmentations, day-grouped splits.

Rule #1 of this kit: nothing in here raises on a bad image. Loaders return
(image, status) and callers decide what to do.
"""
from __future__ import annotations

import io
import os
import random
import re
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageFilter, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True   # half-downloaded JPEGs still load
Image.MAX_IMAGE_PIXELS = None            # huge panoramas don't trip the bomb check
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif",
            ".ppm", ".pgm", ".jfif", ".npy"}
ID_COL_GUESSES = ["id", "image_id", "image", "filename", "file_name", "file", "img",
                  "path", "name", "image_name", "img_name"]
LABEL_COL_GUESSES = ["label", "class", "cloud_type", "cloudtype", "target", "category",
                     "y", "type", "cloud", "class_name"]


# --------------------------------------------------------------------------- loading
def _array_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, np.uint8)
    arr[~finite] = 0
    lo, hi = np.percentile(arr[finite], [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def array_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.squeeze(np.asarray(arr))
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))          # CHW -> HWC
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    arr = _array_to_uint8(arr)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    return Image.fromarray(arr, "RGB")


def to_rgb(im: Image.Image) -> Image.Image:
    """Any PIL mode (16-bit, float, palette, alpha, CMYK, 1-bit) -> 8-bit RGB."""
    if im.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N", "F"):
        return array_to_pil(np.array(im))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (0, 0, 0))
        bg.paste(im, mask=im.split()[-1])
        return bg
    if im.mode != "RGB":
        return im.convert("RGB")
    im.load()
    return im


def load_image(path: str | os.PathLike) -> tuple[Image.Image | None, str]:
    """Return (RGB image, 'ok') or (None, 'error: ...'). Never raises."""
    path = str(path)
    try:
        if not os.path.exists(path):
            return None, "error: file not found"
        if os.path.getsize(path) == 0:
            return None, "error: empty file (0 bytes)"
        if path.lower().endswith(".npy"):
            return array_to_pil(np.load(path, allow_pickle=False)), "ok"
        with Image.open(path) as im:
            try:
                im.seek(0)                       # multi-frame TIFF/GIF -> first frame
            except Exception:
                pass
            try:
                im = ImageOps.exif_transpose(im)  # phone photos with rotation tags
            except Exception:
                pass
            img = to_rgb(im).copy()
        if img.size[0] < 2 or img.size[1] < 2:
            return None, f"error: degenerate size {img.size}"
        return img, "ok"
    except Exception as e:  # noqa: BLE001 - we really do want to catch everything
        return None, f"error: {type(e).__name__}: {str(e)[:120]}"


def list_images(folder: str | os.PathLike, include_all: bool = False) -> list[Path]:
    """All image files under folder (recursive, case-insensitive extension).
    include_all=True also returns files with unknown extensions (for test sets,
    where every file must get a prediction)."""
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__MACOSX"]
        for f in files:
            if f.startswith(".") or f.lower() in {"thumbs.db", "desktop.ini"}:
                continue
            p = Path(root) / f
            if include_all or p.suffix.lower() in IMG_EXTS:
                if p.suffix.lower() in {".csv", ".txt", ".json", ".md", ".py", ".zip"} and include_all:
                    continue
                out.append(p)
    return sorted(out)


# --------------------------------------------------------------------------- datasets
def guess_col(columns, guesses, exclude=()):
    low = {c.lower().strip(): c for c in columns}
    for g in guesses:
        if g in low and low[g] not in exclude:
            return low[g]
    return None


class FileIndex:
    """Resolve an ID from a CSV to a file, whether the CSV gives 'a.jpg', 'a',
    'sub/a.jpg' or a different extension/case than the disk."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.files = list_images(folder, include_all=True)
        self.by_rel, self.by_name, self.by_stem = {}, {}, {}
        for p in self.files:
            rel = str(p.relative_to(self.folder)).replace("\\", "/")
            self.by_rel[rel.lower()] = p
            self.by_name.setdefault(p.name.lower(), p)
            self.by_stem.setdefault(p.stem.lower(), p)

    def find(self, key) -> Path | None:
        k = str(key).strip().replace("\\", "/").lower()
        if k in self.by_rel:
            return self.by_rel[k]
        base = k.rsplit("/", 1)[-1]
        if base in self.by_name:
            return self.by_name[base]
        stem = base.rsplit(".", 1)[0] if "." in base else base
        return self.by_stem.get(stem) or self.by_stem.get(base)


def discover_labeled(data: str, csv: str | None = None, img_dir: str | None = None,
                     id_col: str | None = None, label_col: str | None = None):
    """Return (paths, labels, extra_df_or_None).
    Mode A: data/<class_name>/*.jpg   Mode B: --csv labels.csv --img-dir images/"""
    import pandas as pd
    if csv:
        df = pd.read_csv(csv)
        id_col = id_col or guess_col(df.columns, ID_COL_GUESSES) or df.columns[0]
        label_col = label_col or guess_col(df.columns, LABEL_COL_GUESSES, exclude=(id_col,)) \
            or [c for c in df.columns if c != id_col][0]
        idx = FileIndex(img_dir or data or os.path.dirname(csv))
        paths, labels, keep, missing = [], [], [], 0
        for i, row in df.iterrows():
            p = idx.find(row[id_col])
            if p is None or pd.isna(row[label_col]):
                missing += 1
                continue
            paths.append(p); labels.append(str(row[label_col]).strip()); keep.append(i)
        if missing:
            print(f"[warn] {missing} CSV rows had no matching file or an empty label - skipped")
        print(f"[info] CSV mode: id column='{id_col}', label column='{label_col}'")
        return paths, labels, df.loc[keep].reset_index(drop=True)
    root = Path(data)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not classes:
        raise SystemExit(f"No class sub-folders in {data}. Use --csv/--img-dir for CSV labels.")
    paths, labels = [], []
    for c in classes:
        for p in list_images(root / c):
            paths.append(p); labels.append(c)
    print(f"[info] folder mode: {len(classes)} classes from sub-folder names")
    return paths, labels, None


# --------------------------------------------------------------------------- grouping
DATE_PATTERNS = [
    re.compile(r"(20\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])"),  # 20231201
    re.compile(r"(0[1-9]|[12]\d|3[01])[-_.](0[1-9]|1[0-2])[-_.](20\d{2})"),      # 01-12-2023
]


def date_from_name(name: str) -> str | None:
    for i, pat in enumerate(DATE_PATTERNS):
        m = pat.search(name)
        if m:
            g = m.groups()
            return f"{g[0]}{g[1]}{g[2]}" if i == 0 else f"{g[2]}{g[1]}{g[0]}"
    return None


def make_groups(paths, df=None, n_blocks=20):
    """Group images so near-identical neighbouring frames never straddle the
    train/val split. Priority: date column in CSV > date in filename >
    contiguous blocks of sorted filenames. Returns (groups, how)."""
    if df is not None and "group" in df.columns:
        return df["group"].astype(str).tolist(), "group column (pseudo-days)"
    if df is not None:
        for c in df.columns:
            if any(k in c.lower() for k in ("date", "time", "timestamp", "day")):
                try:
                    import pandas as pd
                    d = pd.to_datetime(df[c], errors="coerce")
                    if d.notna().mean() > 0.9 and d.dt.date.nunique() >= 3:
                        return d.dt.strftime("%Y%m%d").fillna("unknown").tolist(), f"date column '{c}'"
                except Exception:
                    pass
    dates = [date_from_name(str(p)) for p in paths]
    if sum(d is not None for d in dates) > 0.9 * len(paths) and len(set(dates)) >= 3:
        return [d or "unknown" for d in dates], "date found in filenames"
    order = sorted(range(len(paths)), key=lambda i: str(paths[i]))
    groups = [0] * len(paths)
    for rank, i in enumerate(order):
        groups[i] = rank * n_blocks // max(len(paths), 1)
    return groups, f"no dates found -> {n_blocks} contiguous filename blocks (assumes names sort by time)"


# --------------------------------------------------------------------------- geometry
def square_crop(img: Image.Image) -> Image.Image:
    """Center-crop to a square (a 4:3 frame around a fisheye circle -> the circle)."""
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


_MASK_CACHE: dict = {}


def circle_mask(img: Image.Image, ratio: float = 0.98) -> Image.Image:
    """Black out everything outside the central circle (fisheye border, horizon
    clutter). ratio<1 trims the distorted, tree-filled rim."""
    key = (img.size, ratio)
    if key not in _MASK_CACHE:
        w, h = img.size
        r = ratio * min(w, h) / 2
        m = Image.new("L", img.size, 0)
        ImageDraw.Draw(m).ellipse((w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r), fill=255)
        _MASK_CACHE[key] = m
    out = Image.new("RGB", img.size, (0, 0, 0))
    out.paste(img, mask=_MASK_CACHE[key])
    return out


# --------------------------------------------------------------------------- worst-case augmentations
class SunGlare:
    """Bright radial blob + optional lens streak: what the sun does to a sky camera."""
    def __init__(self, p=0.25): self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        w, h = img.size
        a = np.asarray(img).astype(np.float32)
        cx, cy = random.uniform(0.2, 0.8) * w, random.uniform(0.2, 0.8) * h
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        size = random.uniform(0.05, 0.25) * min(w, h)
        glow = np.exp(-(r / size) ** 2) * random.uniform(150, 255)
        if random.random() < 0.5:                       # streak through the sun
            ang = random.uniform(0, np.pi)
            d = np.abs((xx - cx) * np.sin(ang) - (yy - cy) * np.cos(ang))
            glow += np.exp(-(d / (0.01 * min(w, h))) ** 2) * random.uniform(40, 120)
        a = np.clip(a + glow[..., None], 0, 255).astype(np.uint8)
        return Image.fromarray(a)


class LensDirt:
    """Raindrops / dust / bird mess: a few blurry semi-transparent spots."""
    def __init__(self, p=0.2): self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        w, h = img.size
        layer = img.copy()
        d = ImageDraw.Draw(layer)
        for _ in range(random.randint(1, 8)):
            r = random.uniform(0.01, 0.06) * min(w, h)
            x, y = random.uniform(0, w), random.uniform(0, h)
            shade = random.randint(30, 200)
            d.ellipse((x - r, y - r, x + r, y + r), fill=(shade, shade, shade))
        layer = layer.filter(ImageFilter.GaussianBlur(radius=max(1, min(w, h) / 150)))
        return Image.blend(img, layer, random.uniform(0.3, 0.7))


class ExposureShift:
    """Night/dusk (very dark), overexposed noon, wrong white balance."""
    def __init__(self, p=0.3): self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        a = np.asarray(img).astype(np.float32) / 255.0
        choice = random.random()
        if choice < 0.4:      # dark / twilight
            a = a ** random.uniform(1.5, 3.0) * random.uniform(0.2, 0.7)
        elif choice < 0.75:   # overexposed
            a = np.clip(a ** random.uniform(0.3, 0.7) * random.uniform(1.0, 1.4), 0, 1)
        else:                 # colour cast (white balance / dawn)
            a = np.clip(a * np.array([random.uniform(0.7, 1.3) for _ in range(3)]), 0, 1)
        return Image.fromarray((a * 255).astype(np.uint8))


class JPEGArtifacts:
    def __init__(self, p=0.2, q=(10, 60)): self.p, self.q = p, q
    def __call__(self, img):
        if random.random() > self.p: return img
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(*self.q))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class LowRes:
    """Image arrives tiny and gets upscaled."""
    def __init__(self, p=0.15): self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        w, h = img.size
        f = random.uniform(0.1, 0.4)
        return img.resize((max(8, int(w * f)), max(8, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)


class Blur:
    def __init__(self, p=0.15): self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 3.0) * min(img.size) / 224))


class GaussianNoise:
    """Applied on the tensor (0-1 range, before normalisation)."""
    def __init__(self, p=0.2): self.p = p
    def __call__(self, t):
        import torch
        if random.random() > self.p: return t
        return (t + torch.randn_like(t) * random.uniform(0.01, 0.08)).clamp(0, 1)


class ReMask:
    """Picklable (macOS DataLoader workers use spawn, so no lambdas)."""
    def __init__(self, ratio): self.ratio = ratio
    def __call__(self, img): return circle_mask(img, self.ratio)


class Preprocess:
    """Deterministic geometry used at train AND test time (must match!)."""
    def __init__(self, size, mask=True, mask_ratio=0.98, crop=True):
        self.size, self.mask, self.mask_ratio, self.crop = size, mask, mask_ratio, crop
    def __call__(self, img):
        if self.crop:
            img = square_crop(img)
        img = img.resize((self.size, self.size), Image.BILINEAR)
        if self.mask:
            img = circle_mask(img, self.mask_ratio)
        return img


def build_transforms(size, mean, std, mask=True, mask_ratio=0.98, crop=True, train=True, robust=True,
                     clean=None, aug=None, zoom=None):
    """clean: obstruction-mask png -> SkyClean right after geometry. aug: None/'robust'/'none'/'sky'
    ('sky' = geometry + brightness/contrast only: keeps the colour (red/blue ratio) cues)."""
    import torch
    from torchvision.transforms import v2 as T
    pre = Preprocess(size, mask, mask_ratio, crop)
    pres = [pre]
    if clean:
        from skyprep import SkyClean
        pres.append(SkyClean(clean))
    if zoom:
        from skyprep import ZenithZoom
        pres.append(ZenithZoom(zoom))
        if mask:
            pres.append(ReMask(mask_ratio))
    if aug is not None:
        robust = aug == "robust"
    to_tensor = [T.PILToTensor(), T.ToDtype(torch.float32, scale=True)]
    norm = T.Normalize(mean, std)
    if not train:
        return T.Compose([*pres, *to_tensor, norm])
    ops = [*pres,
           T.RandomRotation(180, fill=0),               # zenith sky has no "up"
           T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
    if robust:
        ops += [ExposureShift(0.3), SunGlare(0.25), LensDirt(0.2), Blur(0.15),
                LowRes(0.15), JPEGArtifacts(0.2), T.RandomGrayscale(0.05)]
    if aug == "sky":
        ops += [LensDirt(0.15), Blur(0.1), T.ColorJitter(0.15, 0.15, 0, 0)]
    else:
        ops += [T.ColorJitter(0.2, 0.2, 0.15, 0.02)]
    if mask:   # augmentations may paint outside the circle -> re-mask
        ops += [ReMask(mask_ratio)]
    ops += to_tensor
    if robust:
        ops += [GaussianNoise(0.2)]
    ops += [norm]
    return T.Compose(ops)


def create_model(name, num_classes, img_size, pretrained=True, **kw):
    """timm model; transformers (ViT/Swin/DINOv2) get img_size so 224 px works
    even when their default is 518. CNNs don't take img_size -> retry without."""
    import timm
    if name.startswith("swin_") and img_size != 224 and img_size % 32 == 0 and "window_size" not in kw:
        # Swin's last stage is img/32 px wide: use that as the window (288 -> 9) so every stage tiles exactly
        # instead of padding; timm interpolates the pretrained relative-position tables to the new window.
        kw["window_size"] = img_size // 32
    try:
        return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, img_size=img_size, **kw)
    except TypeError:
        return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **kw)


def pick_device(prefer=None):
    import torch
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed=42):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
