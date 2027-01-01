"""Opens every slide format in our lists (SVS, TIFF, Zeiss CZI, Philips iSyntax, DICOM with JPEG or JPEG 2000) and finds the tissue. This is the code that
made the 270-tile sample, so the full cut picks from the same grid and the same tissue mask."""
import os, re, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, openslide, requests
from PIL import Image

TILE, MPP = 224, 0.5                        # what H-optimus-0 was trained on
Image_ok = lambda s: re.sub(r"[^A-Za-z0-9._-]", "_", s)


def get_parts(url, dest, parts=4, piece=1 << 26):
    """Big files over a few connections at once, because the BioImage Archive can be slow on one. Returns None if not possible."""
    for k in range(5):
        try:
            h = requests.head(url, timeout=60, allow_redirects=True)
            break
        except requests.RequestException:    # one dropped connection must not lose the slide
            if k == 4:
                raise
            time.sleep(5 * 2 ** k)
    size = int(h.headers.get("Content-Length") or 0)
    if h.status_code != 200 or size < 4 * piece or h.headers.get("Accept-Ranges") != "bytes":
        return None
    with open(dest, "wb") as f:
        f.truncate(size)

    def one(a, tries=6):
        b = min(a + piece, size) - 1
        for k in range(tries):
            try:
                r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if r.status_code != 206 or len(r.content) != b - a + 1:
                    raise IOError(f"bad piece at {a}: {r.status_code}")
                with open(dest, "r+b") as f:
                    f.seek(a); f.write(r.content)
                return
            except Exception:
                if k == tries - 1:
                    raise
                time.sleep(5 * 2 ** k)
    with ThreadPoolExecutor(parts) as ex:
        list(ex.map(one, range(0, size, piece)))
    return size


def get(url, dest, tries=4):
    n = get_parts(url, dest)
    if n:
        return n
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    n = sum(f.write(c) for c in r.iter_content(1 << 22))
                want = r.headers.get("Content-Length")
                if want and not r.headers.get("Content-Encoding") and int(want) != n:
                    raise IOError(f"short download {n} of {want}")
                return n
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * 2 ** k)


class DicomSlide:
    """Same calls as OpenSlide, for the JPEG 2000 slides OpenSlide refuses (many in TCGA, ALCHEMIST and NLST)."""
    def __init__(self, folder):
        from wsidicom import WsiDicom
        self.w = WsiDicom.open(folder)
        self.dimensions = (self.w.size.width, self.w.size.height)
        self.properties = {"openslide.mpp-x": str(self.w.levels[0].mpp.width)}
        self.levels = list(self.w.levels)
        self.level_downsamples = [self.dimensions[0] / l.size.width for l in self.levels]

    def get_thumbnail(self, size):
        return self.w.read_thumbnail(size)

    def get_best_level_for_downsample(self, d):
        return max(i for i, v in enumerate(self.level_downsamples) if v <= max(d, 1.0))

    def read_region(self, xy, level, size):
        l, d = self.levels[level], self.level_downsamples[level]
        x, y = (min(int(v / d), full - n) for v, full, n in zip(xy, (l.size.width, l.size.height), size))
        return self.w.read_region((max(x, 0), max(y, 0)), l.level, size)

    def close(self):
        self.w.close()

    __enter__ = lambda self: self
    __exit__ = lambda self, *a: self.close()


class PyramidSlide:
    """Same calls as OpenSlide, for formats read through another library. Subclasses give dimensions, mpp and crop()."""
    def _setup(self, w, h, mpp, downsamples):
        self.dimensions, self.level_downsamples = (w, h), downsamples
        self.properties = {"openslide.mpp-x": str(mpp)} if mpp else {}

    get_best_level_for_downsample = DicomSlide.get_best_level_for_downsample
    __enter__ = lambda self: self
    __exit__ = lambda self, *a: self.close()

    def read_region(self, xy, level, size):
        return Image.fromarray(self.crop(*xy, level, *size))


class CziSlide(PyramidSlide):
    """Zeiss slides OpenSlide refuses. Reads the pyramid by zoom, with white where the scanner saved nothing."""
    def __init__(self, path):
        from pylibCZIrw import czi
        self.ctx = czi.open_czi(str(path), cache_options=czi.CacheOptions(type=czi.CacheType.Standard, max_memory_usage=1 << 30)); self.d = self.ctx.__enter__()
        if self.d.pixel_types.get(0) != "Bgr24":
            self.close(); raise ValueError(f"not a plain colour slide: {self.d.pixel_types}")
        b = self.d.total_bounding_rectangle_no_pyramid
        self.x0, self.y0 = b.x, b.y
        items = self.d.metadata["ImageDocument"]["Metadata"].get("Scaling", {}).get("Items", {}).get("Distance", [])
        mpp = next((float(i["Value"]) * 1e6 for i in items if i.get("@Id") == "X" and i.get("Value")), None)
        self._setup(b.w, b.h, mpp, [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])

    def _read(self, x, y, w, h, zoom):
        a = self.d.read(roi=(int(x) + self.x0, int(y) + self.y0, int(w), int(h)), plane={"C": 0}, zoom=zoom, background_pixel=(1.0, 1.0, 1.0))
        return a[..., ::-1].astype(np.uint8)

    def crop(self, x, y, level, w, h):
        d = self.level_downsamples[level]
        return cv2.resize(self._read(x, y, w * d, h * d, 1 / d), (w, h), interpolation=cv2.INTER_AREA)

    def get_thumbnail(self, size):
        w, h = self.dimensions
        return Image.fromarray(cv2.resize(self._read(0, 0, w, h, min(1.0, size[0] / w)), size, interpolation=cv2.INTER_AREA))

    def close(self):
        self.ctx.__exit__(None, None, None)


class ISyntaxSlide(PyramidSlide):
    """Philips slides. Not yet tried on a real file."""
    def __init__(self, path):
        from isyntax import ISyntax
        self.s = ISyntax.open(str(path))
        self._setup(*self.s.dimensions, self.s.mpp_x, [float(d) for d in self.s.level_downsamples])

    def crop(self, x, y, level, w, h):
        d = self.level_downsamples[level]            # this reader wants positions in the level's own pixels
        a = np.asarray(self.s.read_region(int(x / d), int(y / d), w, h, level))
        return np.asarray(on_white(Image.fromarray(a, "RGBA")))

    def get_thumbnail(self, size):
        level = self.get_best_level_for_downsample(self.dimensions[0] / size[0])
        d = self.level_downsamples[level]
        a = self.crop(0, 0, level, int(self.dimensions[0] / d), int(self.dimensions[1] / d))
        return Image.fromarray(cv2.resize(a, size, interpolation=cv2.INTER_AREA))

    def close(self):
        self.s.close()


def open_slide(path):
    if os.path.isdir(path):
        return DicomSlide(path)
    if str(path).lower().endswith(".isyntax"):
        return ISyntaxSlide(path)
    try:
        return openslide.OpenSlide(str(path))
    except openslide.OpenSlideError:
        if str(path).lower().endswith(".czi"):
            return CziSlide(path)
        raise


def on_white(im):
    """Empty areas come back transparent. Paint them white like glass, not black."""
    if im.mode != "RGBA":
        return im.convert("RGB")
    return Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")


def fetch(url, folder):
    """Returns (path to open, bytes)."""
    if not url.startswith("s3://"):
        name = Image_ok(os.path.basename(urllib.parse.urlparse(url).path)) or "slide"
        return folder / name, get(url, folder / name)
    bucket, prefix = url[5:].rstrip("*").split("/", 1)
    base = f"https://{bucket}.s3.amazonaws.com/"
    keys, token = [], None
    while True:
        q = {"list-type": 2, "prefix": prefix, **({"continuation-token": token} if token else {})}
        x = requests.get(base, params=q, timeout=60); x.raise_for_status()
        keys += re.findall(r"<Key>(.*?)</Key>", x.text)
        m = re.search(r"<NextContinuationToken>(.*?)<", x.text)
        if not m:
            break
        token = m.group(1)
    if not keys:
        raise IOError("nothing at this address")
    paths = [folder / f"{i}.dcm" for i in range(len(keys))]
    with ThreadPoolExecutor(8) as ex:
        n = sum(ex.map(lambda kp: get(base + urllib.parse.quote(kp[0]), kp[1]), zip(keys, paths)))
    for p in paths:                          # any level of the pyramid opens the whole slide
        try:
            openslide.OpenSlide(str(p)).close()
            return p, n
        except openslide.OpenSlideError:
            continue
    DicomSlide(folder).close()
    return folder, n


def tissue_tiles(s, min_tissue):
    """Level-0 corners of tiles that hold enough tissue. Refuses slides whose scale is missing or too coarse."""
    try:
        mpp = float(s.properties["openslide.mpp-x"])
    except (KeyError, ValueError):
        raise ValueError("no scale on slide")
    if not 0.05 < mpp <= MPP * 1.1:
        raise ValueError(f"scale {mpp:.3f} is outside 0.05 to {MPP * 1.1:.2f} microns per pixel")
    step = round(TILE * MPP / mpp)           # tile width in level-0 pixels
    w, h = s.dimensions
    thumb = s.get_thumbnail((max(1, w * 8 // step), max(1, h * 8 // step))).convert("RGB")
    a = np.asarray(thumb)
    sat = cv2.medianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2HSV)[..., 1], 5)
    cut, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (sat > max(cut * 0.7, 12)) & (a.max(-1) > 40)     # drops white glass and black borders
    ky, kx = a.shape[0] / h, a.shape[1] / w
    out = []
    for y in range(0, h - step + 1, step):
        for x in range(0, w - step + 1, step):
            m = mask[int(y * ky):max(int(y * ky) + 1, int((y + step) * ky)), int(x * kx):max(int(x * kx) + 1, int((x + step) * kx))]
            if m.size and m.mean() >= min_tissue:
                out.append((x, y))
    if not out:
        raise ValueError("no tissue found")
    return np.array(out, dtype=np.int32), step, mpp


def clean(im):                                                   # drops glass, black borders, pen and badly blurred tiles
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV); seen = ((hsv[..., 1] > 20) & (hsv[..., 2] > 40)).mean(); pen = (((hsv[..., 0] > 35) & (hsv[..., 0] < 110) & (hsv[..., 1] > 80)) | (im.max(-1) < 40)).mean()
    return seen > .25 and pen < .25 and cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() > 15
