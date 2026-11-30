"""Vector font engine + canvas + PNG writer, pure Python stdlib only.

Reads real TrueType fonts (DejaVu Serif Bold / DejaVu Sans / DejaVu Sans
Bold, shipped in fonts/) and rasterises glyphs with 4x supersampling, so
text has smooth anti-aliased edges instead of the blocky bitmap look.

Deterministic: no randomness, no time, no dict-order dependence in any
output path. All arithmetic is fixed; floats are rounded the same way on
every run, and the PNG encoder writes identical bytes for identical input.
"""

import math
import os
import struct
import zlib

# ---------------------------------------------------------------- TTF parsing

def _u16(b, o):
    return struct.unpack_from(">H", b, o)[0]


def _i16(b, o):
    return struct.unpack_from(">h", b, o)[0]


def _u32(b, o):
    return struct.unpack_from(">I", b, o)[0]


def _i32(b, o):
    return struct.unpack_from(">i", b, o)[0]


def _f2dot14(b, o):
    return _i16(b, o) / 16384.0


class TTF:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        d = self.data
        n = _u16(d, 4)
        self.tables = {}
        for i in range(n):
            o = 12 + i * 16
            tag = d[o:o + 4].decode("latin-1")
            self.tables[tag] = (_u32(d, o + 8), _u32(d, o + 12))
        head = self._table("head")
        self.units_per_em = _u16(head, 18)
        self.index_to_loc_format = _i16(head, 50)
        maxp = self._table("maxp")
        self.num_glyphs = _u16(maxp, 4)
        hhea = self._table("hhea")
        self.num_hmetrics = _u16(hhea, 34)
        self.ascent = _i16(hhea, 4)
        self.descent = _i16(hhea, 6)
        self._cmap = self._parse_cmap()
        self._loca = self._table("loca")
        self._glyf = self._table("glyf")
        self._hmtx = self._table("hmtx")
        self._glyph_cache = {}
        self._advance_cache = {}

    def _table(self, tag):
        off, _length = self.tables[tag]
        return self.data[off:]

    def _parse_cmap(self):
        c = self._table("cmap")
        n = _u16(c, 2)
        best4 = None
        best12 = None
        for i in range(n):
            o = 4 + i * 8
            plat = _u16(c, o)
            enc = _u16(c, o + 2)
            sub = _u32(c, o + 4)
            fmt = _u16(c, sub)
            if fmt == 12 and (plat, enc) in ((3, 10), (0, 4)):
                best12 = sub
            elif fmt == 4 and (plat, enc) in ((3, 1), (0, 3), (0, 1)):
                if best4 is None:
                    best4 = sub
        mapping = {}
        if best12 is not None:
            n_groups = _u32(c, best12 + 12)
            for i in range(n_groups):
                o = best12 + 16 + i * 12
                start = _u32(c, o)
                end = _u32(c, o + 4)
                gid = _u32(c, o + 8)
                for cp in range(start, end + 1):
                    mapping[cp] = gid + (cp - start)
            return mapping
        o = best4
        seg_count = _u16(c, o + 6) // 2
        end_base = o + 14
        start_base = end_base + 2 * seg_count + 2
        delta_base = start_base + 2 * seg_count
        range_base = delta_base + 2 * seg_count
        for i in range(seg_count):
            end = _u16(c, end_base + 2 * i)
            start = _u16(c, start_base + 2 * i)
            delta = _i16(c, delta_base + 2 * i)
            roff = _u16(c, range_base + 2 * i)
            if start == 0xFFFF and end == 0xFFFF:
                continue
            for cp in range(start, end + 1):
                if roff == 0:
                    mapping[cp] = (cp + delta) % 65536
                else:
                    addr = range_base + 2 * i + roff + 2 * (cp - start)
                    mapping[cp] = _u16(c, addr)
        return mapping

    def glyph_index(self, cp):
        return self._cmap.get(cp, 0)

    def advance(self, gid):
        if gid in self._advance_cache:
            return self._advance_cache[gid]
        if gid < self.num_hmetrics:
            adv = _u16(self._hmtx, gid * 4)
        else:
            adv = _u16(self._hmtx, (self.num_hmetrics - 1) * 4)
        self._advance_cache[gid] = adv
        return adv

    def _glyph_offset(self, gid):
        if self.index_to_loc_format == 0:
            return _u16(self._loca, gid * 2) * 2
        return _u32(self._loca, gid * 4)

    def outlines(self, gid, depth=0):
        """Return list of contours; each contour is a list of (x, y, on_curve)
        in font units. Empty list for blank glyphs."""
        if gid in self._glyph_cache:
            return self._glyph_cache[gid]
        if gid >= self.num_glyphs or depth > 3:
            return []
        off0 = self._glyph_offset(gid)
        off1 = self._glyph_offset(gid + 1)
        if off1 <= off0:
            self._glyph_cache[gid] = []
            return []
        g = self._glyf[off0:off1]
        n_contours = _i16(g, 0)
        if n_contours >= 0:
            result = self._simple_outlines(g)
        else:
            result = self._composite_outlines(g, depth)
        self._glyph_cache[gid] = result
        return result

    def _simple_outlines(self, g):
        n = _i16(g, 0)
        end_pts = [_u16(g, 10 + 2 * i) for i in range(n)]
        n_points = (end_pts[-1] + 1) if n else 0
        ins_len = _u16(g, 10 + 2 * n)
        p = 10 + 2 * n + 2 + ins_len
        flags = []
        while len(flags) < n_points:
            f = g[p]
            p += 1
            flags.append(f)
            if f & 0x08:
                rep = g[p]
                p += 1
                flags.extend([f] * rep)
        xs = []
        x = 0
        for f in flags:
            if f & 0x02:
                dx = g[p]
                p += 1
                if not (f & 0x10):
                    dx = -dx
            elif f & 0x10:
                dx = 0
            else:
                dx = _i16(g, p)
                p += 2
            x += dx
            xs.append(x)
        ys = []
        y = 0
        for f in flags:
            if f & 0x04:
                dy = g[p]
                p += 1
                if not (f & 0x20):
                    dy = -dy
            elif f & 0x20:
                dy = 0
            else:
                dy = _i16(g, p)
                p += 2
            y += dy
            ys.append(y)
        pts = [(xs[i], ys[i], bool(flags[i] & 0x01)) for i in range(n_points)]
        contours = []
        start = 0
        for end in end_pts:
            contours.append(pts[start:end + 1])
            start = end + 1
        return contours

    def _composite_outlines(self, g, depth):
        p = 10
        contours = []
        while True:
            flags = _u16(g, p)
            comp_gid = _u16(g, p + 2)
            p += 4
            if flags & 0x0001:
                arg1 = _i16(g, p)
                arg2 = _i16(g, p + 2)
                p += 4
            else:
                arg1 = g[p]
                arg2 = g[p + 1]
                p += 2
            a = b = c = d = 0.0
            if flags & 0x0008:
                # WE_HAVE_A_SCALE: one F2DOT14, uniform scale.
                s = _f2dot14(g, p)
                a = d = s
                p += 2
            elif flags & 0x0040:
                # WE_HAVE_AN_X_AND_Y_SCALE: two F2DOT14.
                a = _f2dot14(g, p)
                d = _f2dot14(g, p + 2)
                p += 4
            elif flags & 0x0080:
                # WE_HAVE_A_TWO_BY_TWO: four F2DOT14.
                a = _f2dot14(g, p)
                b = _f2dot14(g, p + 2)
                c = _f2dot14(g, p + 4)
                d = _f2dot14(g, p + 6)
                p += 8
            else:
                a, d = 1.0, 1.0
            if flags & 0x0002:
                dx, dy = float(arg1), float(arg2)
            else:
                dx, dy = 0.0, 0.0
            sub = self.outlines(comp_gid, depth + 1)
            for contour in sub:
                out = []
                for (x, y, on) in contour:
                    nx = a * x + c * y + dx
                    ny = b * x + d * y + dy
                    out.append((nx, ny, on))
                contours.append(out)
            if not (flags & 0x0020):
                break
        return contours


# ------------------------------------------------------- outline -> segments

def _flatten_contour(contour, scale):
    """Quadratic outlines -> list of (x0, y0, x1, y1) line segments, scaled."""
    pts = [(x * scale, y * scale, on) for (x, y, on) in contour]
    if not pts:
        return []
    # Find a start on-curve point; if the first point is off-curve, start at
    # the midpoint between the last and first points (or the last point).
    if pts[0][2]:
        start = (pts[0][0], pts[0][1])
        seq = pts[1:] + pts[:1]
    else:
        if pts[-1][2]:
            start = (pts[-1][0], pts[-1][1])
            seq = pts[:]
        else:
            start = ((pts[-1][0] + pts[0][0]) / 2.0,
                     (pts[-1][1] + pts[0][1]) / 2.0)
            seq = pts[:]
    segs = []
    cur = start
    i = 0
    n = len(seq)
    while i < n:
        x, y, on = seq[i]
        if on:
            segs.append((cur[0], cur[1], x, y))
            cur = (x, y)
            i += 1
        else:
            if i + 1 < n and seq[i + 1][2]:
                nx, ny = seq[i + 1][0], seq[i + 1][1]
                i += 2
            elif i + 1 < n:
                nx = (x + seq[i + 1][0]) / 2.0
                ny = (y + seq[i + 1][1]) / 2.0
                i += 1
            else:
                nx, ny = start
                i += 1
            # Quadratic Bezier cur -> (x,y) -> (nx,ny); subdivide.
            steps = 8
            px, py = cur
            for s in range(1, steps + 1):
                t = s / steps
                mt = 1.0 - t
                bx = mt * mt * cur[0] + 2 * mt * t * x + t * t * nx
                by = mt * mt * cur[1] + 2 * mt * t * y + t * t * ny
                segs.append((px, py, bx, by))
                px, py = bx, by
            cur = (nx, ny)
    if cur != start:
        segs.append((cur[0], cur[1], start[0], start[1]))
    return segs


# ------------------------------------------------------------- rasterising

SS = 4  # supersampling factor


def _fill_mask(segments, width, height):
    """Non-zero winding fill of closed polygons into a bytearray mask
    (0..255) of size width x height, at supersampled resolution."""
    mask = bytearray(width * height)
    # Build per-row edge lists.
    rows = [[] for _ in range(height)]
    for (x0, y0, x1, y1) in segments:
        if y0 == y1:
            continue
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
            direction = -1
        else:
            direction = 1
        y_start = max(0, int(y0))
        y_end = min(height, int(y1) + 1)
        for yy in range(y_start, y_end):
            yc = yy + 0.5
            if yc < y0 or yc >= y1:
                continue
            t = (yc - y0) / (y1 - y0)
            xc = x0 + t * (x1 - x0)
            rows[yy].append((xc, direction))
    for yy in range(height):
        crossings = rows[yy]
        if not crossings:
            continue
        crossings.sort()
        winding = 0
        prev = None
        base = yy * width
        for (xc, d) in crossings:
            if prev is not None and winding != 0:
                x_start = max(0, int(prev))
                x_end = min(width, int(xc) + 1)
                for xx in range(x_start, x_end):
                    mask[base + xx] = 255
            winding += d
            prev = xc
    return mask


class GlyphMask:
    __slots__ = ("mask", "w", "h", "ox", "oy", "advance")

    def __init__(self, mask, w, h, ox, oy, advance):
        self.mask = mask
        self.w = w
        self.h = h
        self.ox = ox
        self.oy = oy
        self.advance = advance


class Font:
    def __init__(self, path):
        self.ttf = TTF(path)
        self._mask_cache = {}

    def line_height(self, size):
        t = self.ttf
        return (t.ascent - t.descent) * size / t.units_per_em

    def text_width(self, text, size, tracking=0):
        t = self.ttf
        scale = size / t.units_per_em
        w = 0.0
        for ch in text:
            w += t.advance(t.glyph_index(ord(ch))) * scale
        if len(text) > 1:
            w += tracking * (len(text) - 1)
        return w

    def glyph(self, ch, size, qx=0, qy=0):
        """Rasterise one glyph. qx/qy are the pen's sub-pixel offset in
        SS units (0..SS-1): the pen sits qx/SS px right of a whole
        final pixel. The offset is baked into the rasterisation, so
        the mask stays aligned to whole final pixels: text keeps the
        sharp 4x-supersampled edges of integer placement, while
        placement itself is accurate to 1/SS px, so identical letters
        no longer jump a whole pixel up/down or apart.
        """
        key = (ch, size, qx, qy)
        hit = self._mask_cache.get(key)
        if hit is not None:
            return hit
        t = self.ttf
        scale = size / t.units_per_em
        gid = t.glyph_index(ord(ch))
        adv = t.advance(gid) * scale
        contours = t.outlines(gid)
        if not contours:
            gm = GlyphMask(bytearray(), 0, 0, 0, 0, adv)
            self._mask_cache[key] = gm
            return gm
        segs = []
        min_x = 1e9
        min_y = 1e9
        max_x = -1e9
        max_y = -1e9
        for contour in contours:
            cs = _flatten_contour(contour, scale * SS)
            segs.extend(cs)
            for (x0, y0, x1, y1) in cs:
                min_x = min(min_x, x0, x1)
                max_x = max(max_x, x0, x1)
                min_y = min(min_y, y0, y1)
                max_y = max(max_y, y0, y1)
        # Mask grid, in SS units, aligned to whole final pixels:
        # x origin is a multiple of SS at or left of the ink's left
        # edge (pen offset qx included); y origin the same for the top.
        ox_ss = math.floor((qx + min_x) / SS) * SS
        oy_ss = math.floor((qy - max_y) / SS) * SS
        w_ss = math.ceil((qx + max_x) / SS) * SS - ox_ss
        h_ss = math.ceil((qy - min_y) / SS) * SS - oy_ss
        w_ss = max(SS, w_ss)
        h_ss = max(SS, h_ss)
        shifted = [(x0 + qx - ox_ss, qy - y0 - oy_ss,
                    x1 + qx - ox_ss, qy - y1 - oy_ss)
                   for (x0, y0, x1, y1) in segs]
        big = _fill_mask(shifted, w_ss, h_ss)
        # Downsample SS x SS -> alpha; w_ss/h_ss are multiples of SS.
        dw = w_ss // SS
        dh = h_ss // SS
        small = bytearray(dw * dh)
        for yy in range(dh):
            for xx in range(dw):
                total = 0
                for sy in range(SS):
                    by = yy * SS + sy
                    for sx in range(SS):
                        total += big[by * w_ss + xx * SS + sx]
                small[yy * dw + xx] = total // (SS * SS)
        # Mask origin, in whole final px, relative to the pen's
        # integer part (floor of the pen position).
        gm = GlyphMask(small, dw, dh, ox_ss // SS, oy_ss // SS, adv)
        self._mask_cache[key] = gm
        return gm


# ------------------------------------------------------------------ canvas

# Gamma-correct text blending tables: coverage alpha is composited in
# linear light, so partial-coverage edge pixels render at their true
# luminance instead of going grey (naive sRGB-space blending darkens
# them). Only the glyph blit path uses these; scene shapes keep the
# old blend_pixel. Deterministic 256-entry tables.
_TO_LIN = tuple(round(255 * (v / 255) ** 2.2) for v in range(256))
_TO_SRGB = tuple(round(255 * (v / 255) ** (1 / 2.2)) for v in range(256))


class Canvas:
    def __init__(self, width, height, bg=(255, 255, 255)):
        self.w = width
        self.h = height
        self.px = bytearray(width * height * 3)
        r, g, b = bg
        for i in range(0, len(self.px), 3):
            self.px[i] = r
            self.px[i + 1] = g
            self.px[i + 2] = b

    def set_pixel(self, x, y, color):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i], self.px[i + 1], self.px[i + 2] = color

    def blend_pixel(self, x, y, color, alpha):
        if alpha <= 0 or not (0 <= x < self.w and 0 <= y < self.h):
            return
        i = (y * self.w + x) * 3
        if alpha >= 255:
            self.px[i], self.px[i + 1], self.px[i + 2] = color
            return
        inv = 255 - alpha
        self.px[i] = (color[0] * alpha + self.px[i] * inv) // 255
        self.px[i + 1] = (color[1] * alpha + self.px[i + 1] * inv) // 255
        self.px[i + 2] = (color[2] * alpha + self.px[i + 2] * inv) // 255

    def blend_text_pixel(self, x, y, color, alpha):
        """Gamma-correct alpha blend, for glyphs only: composite the
        coverage in linear light so edge pixels keep their true
        luminance. Core pixels (alpha 255) are untouched."""
        if alpha <= 0 or not (0 <= x < self.w and 0 <= y < self.h):
            return
        i = (y * self.w + x) * 3
        if alpha >= 255:
            self.px[i], self.px[i + 1], self.px[i + 2] = color
            return
        inv = 255 - alpha
        self.px[i] = _TO_SRGB[(_TO_LIN[self.px[i]] * inv +
                               _TO_LIN[color[0]] * alpha) // 255]
        self.px[i + 1] = _TO_SRGB[(_TO_LIN[self.px[i + 1]] * inv +
                                   _TO_LIN[color[1]] * alpha) // 255]
        self.px[i + 2] = _TO_SRGB[(_TO_LIN[self.px[i + 2]] * inv +
                                   _TO_LIN[color[2]] * alpha) // 255]

    def rect(self, x, y, w, h, color):
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(self.w, int(x + w))
        y1 = min(self.h, int(y + h))
        for yy in range(y0, y1):
            base = (yy * self.w + x0) * 3
            for xx in range(x0, x1):
                i = base + (xx - x0) * 3
                self.px[i], self.px[i + 1], self.px[i + 2] = color

    def hline(self, x, y, w, color, thickness=1):
        self.rect(x, y, w, thickness, color)

    def vline(self, x, y, h, color, thickness=1):
        self.rect(x, y, thickness, h, color)

    def fill_polygon(self, points, color):
        """Even-odd scanline fill of a polygon given as [(x, y), ...]."""
        if len(points) < 3:
            return
        segs = []
        n = len(points)
        for i in range(n):
            x0, y0 = points[i]
            x1, y1 = points[(i + 1) % n]
            segs.append((float(x0), float(y0), float(x1), float(y1)))
        ys = [p[1] for p in points]
        y0 = max(0, int(min(ys)))
        y1 = min(self.h, int(max(ys)) + 1)
        for yy in range(y0, y1):
            yc = yy + 0.5
            xs = []
            for (ax, ay, bx, by) in segs:
                if ay == by:
                    continue
                if (yc >= min(ay, by)) and (yc < max(ay, by)):
                    t = (yc - ay) / (by - ay)
                    xs.append(ax + t * (bx - ax))
            xs.sort()
            for k in range(0, len(xs) - 1, 2):
                xa = max(0, int(xs[k]))
                xb = min(self.w, int(xs[k + 1]) + 1)
                for xx in range(xa, xb):
                    self.set_pixel(xx, yy, color)

    def circle(self, cx, cy, r, color):
        r = int(r)
        for yy in range(cy - r, cy + r + 1):
            for xx in range(cx - r, cx + r + 1):
                if (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r:
                    self.set_pixel(xx, yy, color)

    def draw_text(self, font, size, x, y, text, color, tracking=0):
        """Draw text with the baseline at y (y grows downward).

        tracking adds extra px between glyphs (letter spacing).
        Each glyph is rasterised at the pen's sub-pixel offset
        (see Font.glyph) and blitted at whole pixels, so text is
        sharp and evenly placed at once.
        """
        cx = float(x)
        base_y = math.floor(float(y))
        n = len(text)
        for i, ch in enumerate(text):
            qx = int(round((cx - math.floor(cx)) * SS)) % SS
            qy = int(round((float(y) - base_y) * SS)) % SS
            gm = font.glyph(ch, size, qx, qy)
            if gm.w and gm.h:
                left = math.floor(cx) + gm.ox
                top = base_y + gm.oy
                for my in range(gm.h):
                    for mx in range(gm.w):
                        a = gm.mask[my * gm.w + mx]
                        if a:
                            self.blend_text_pixel(left + mx, top + my,
                                                  color, a)
            cx += gm.advance + (tracking if i < n - 1 else 0)
        return cx

    def text_width(self, font, size, text, tracking=0):
        return font.text_width(text, size, tracking)

    def png_bytes(self):
        raw = bytearray()
        stride = self.w * 3
        for yy in range(self.h):
            raw.append(0)
            raw.extend(self.px[yy * stride:(yy + 1) * stride])
        comp = zlib.compress(bytes(raw), 6)

        def chunk(tag, data):
            out = struct.pack(">I", len(data)) + tag + data
            out += struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            return out

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) +
                chunk(b"IDAT", comp) + chunk(b"IEND", b""))


"""Sunday 29 November 2026, on one page.

A program that writes one 1024x1024 PNG to /output/entry.png (or output/
locally). Pure Python 3.13 stdlib only: it reads real TrueType fonts from
fonts/ and rasterises them itself (see render.py), so headlines and body
text are smooth vector type, not bitmap blocks.

Reads input/stories.json (bundled with this repo, or /input/stories.json
when the harness provides it) and input/regions.json the same way.
No network, no clock, no randomness: two runs write the same bytes.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

PAPER = (250, 247, 239)
INK = (17, 24, 39)
NAVY = (15, 32, 64)
DEEP = (8, 18, 40)
RED = (163, 22, 33)
GREY = (100, 100, 105)
LIGHT = (238, 234, 224)


def load_json(name):
    for p in (os.path.join("/input", name),
              os.path.join(HERE, "input", name),
              os.path.join("input", name)):
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    raise SystemExit("input/%s not found" % name)


def wrap(font, size, text, width, tracking=0):
    """Greedy word wrap; returns a list of lines that fit in width px."""
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if font.text_width(trial, size, tracking) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_lines(c, font, size, x, y, lines, color, leading=None):
    lh = leading if leading is not None else int(size * 1.28)
    for ln in lines:
        c.draw_text(font, size, x, y, ln, color)
        y += lh
    return y


# Clause separators, strongest first, for clean trims: cutting at one
# of these leaves a complete clause, never a sentence broken
# mid-thought. Weak prepositions are included only as a fallback.
_CLAUSE_SEPS = ("; ", ": ", ", ", " \u2014 ", " - ", " and ", " as ",
                 " after ", " while ", " with ", " before ", " when ",
                 " but ", " so ", " if ", " in ", " to ", " for ",
                 " of ", " at ", " on ", " by ", " from ", " over ")


def fit_trunc(font, size, text, width, tracking=0):
    """Single-line fit, measured on exact rendered pixel width.

    Returns text unchanged when it fits. Otherwise trims to the last
    complete word boundary that fits, then prefers the last clause
    boundary (a comma, semicolon, colon or conjunction) that keeps
    at least half the line, and appends an ellipsis. Never clips
    mid-word and never overflows the width."""
    if font.text_width(text, size, tracking) <= width:
        return text
    ell = "\u2026"
    budget = width - font.text_width(ell, size, tracking)
    words = text.split(" ")
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if font.text_width(trial, size, tracking) <= budget or not cur:
            cur = trial
        else:
            break
    if not cur:
        return ell
    best = cur
    for sep in _CLAUSE_SEPS:
        idx = cur.rfind(sep)
        if idx > len(cur) // 2:
            cand = cur[:idx].rstrip(",;:")
            if cand:
                best = cand
                break
    return best + ell


def fit_lines(font, size, text, width, max_lines, tracking=0):
    """Wrap text to at most max_lines lines, measured on exact
    rendered pixel width. When the text overflows, the last visible
    line is the start of the remainder, trimmed by fit_trunc to a
    complete word/clause boundary with an ellipsis. Returns exactly
    the lines to draw, so nothing is ever silently dropped."""
    lines = wrap(font, size, text, width, tracking)
    if len(lines) <= max_lines:
        return lines
    rest = " ".join(lines[max_lines - 1:])
    return lines[:max_lines - 1] + [fit_trunc(font, size, rest, width,
                                              tracking)]


def trunc(font, size, text, width, tracking=0):
    # Kept for call sites that only need one line: same clean
    # clause-boundary trim as fit_trunc.
    return fit_trunc(font, size, text, width, tracking)


# ------------------------------------------------------------------- scenes

def _star_points(cx, cy, r_out, r_in, n=8):
    """8-point star polygon (explosion burst)."""
    pts = []
    for i in range(n * 2):
        r = r_out if i % 2 == 0 else r_in
        a = math.pi * i / n - math.pi / 2
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _lerp(c1, c2, t):
    """Blend two RGB colours; t=0 gives c1, t=1 gives c2."""
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def _vgrad(c, x, y, w, h, top, bottom):
    """Vertical gradient: top colour at y, bottom colour at y+h."""
    if h <= 0 or w <= 0:
        return
    for yy in range(h):
        t = yy / max(1, h - 1)
        c.hline(x, y + yy, w, _lerp(top, bottom, t))


def _hgrad(c, x, y, w, h, left, right):
    """Horizontal gradient: left colour at x, right colour at x+w."""
    if h <= 0 or w <= 0:
        return
    for xx in range(w):
        t = xx / max(1, w - 1)
        c.vline(x + xx, y, h, _lerp(left, right, t))


def _glow(c, cx, cy, r, color, peak=80):
    """Soft radial glow: filled discs, alpha rising toward the centre."""
    for rr in range(r, 0, -1):
        a = int(peak * (1 - rr / (r + 1)))
        if a <= 0:
            continue
        for yy in range(cy - rr, cy + rr + 1):
            dy = yy - cy
            dx = int((rr * rr - dy * dy) ** 0.5)
            for xx in range(cx - dx, cx + dx + 1):
                c.blend_pixel(xx, yy, color, a)


def _soft_disc(c, cx, cy, r, color, alpha):
    """One translucent filled disc (cloud / smoke / haze puff)."""
    for yy in range(cy - r, cy + r + 1):
        dy = yy - cy
        dx = int((r * r - dy * dy) ** 0.5)
        for xx in range(cx - dx, cx + dx + 1):
            c.blend_pixel(xx, yy, color, alpha)


def _speckle(c, x, y, w, h, color, density=5, seed=7):
    """Deterministic grain: same pixels every run, no randomness."""
    for yy in range(y, y + h):
        for xx in range(x, x + w):
            v = (xx * 374761393 + yy * 668265263 + seed * 974634) & 0xFFFFFFFF
            if v % 100 < density:
                c.blend_pixel(xx, yy, color, 60)


def _line(c, x0, y0, x1, y1, color):
    """Bresenham line, deterministic; used for crisp outlines."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        c.set_pixel(x0, y0, color)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _outline_polygon(c, points, color):
    """Stroke a polygon's edges with _line."""
    n = len(points)
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        _line(c, x0, y0, x1, y1, color)


def _ring(c, cx, cy, r, color):
    """1px circle outline."""
    r = int(r)
    for yy in range(cy - r, cy + r + 1):
        for xx in range(cx - r, cx + r + 1):
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            if (r - 1) ** 2 < d2 <= r * r:
                c.set_pixel(xx, yy, color)


def _wave(c, x0, x1, wy, amp, color):
    """A thin sine-curve ribbon (one wave line) from x0 to x1."""
    step = 4
    n = max(2, (x1 - x0) // step)
    pts = []
    for i in range(n + 1):
        px = x0 + i * step
        pts.append((px, wy + amp * math.sin((px - x0) * 2 * math.pi / 52)))
    for i in range(n, -1, -1):
        px = x0 + i * step
        pts.append((px, wy + amp * math.sin((px - x0) * 2 * math.pi / 52) + 2))
    c.fill_polygon(pts, color)


def scene_ship(c, x, y, w, h):
    # Iran says two tankers hit mines in Hormuz: an angled tanker
    # crossing a sunset strait, a spiky sea mine beside it, an
    # explosion burst with smoke plumes rising from it.
    # sunset sky and sea, sun low on the right
    _vgrad(c, x, y, w, h - 26, (250, 178, 108), (236, 140, 90))
    _glow(c, x + w - 58, y + 13, 15, (255, 214, 140), 80)
    _soft_disc(c, x + w - 70, y + 10, 9, (255, 220, 180), 35)
    # two thin clouds drifting over the strait
    _soft_disc(c, x + 100, y + 6, 7, (255, 228, 196), 30)
    _soft_disc(c, x + 140, y + 10, 5, (255, 228, 196), 25)
    _vgrad(c, x, y + h - 26, w, 26, (70, 128, 168), (38, 84, 126))
    # curved wave ribbons on the water, kept clear of the badge
    for wy, col in ((y + h - 21, (125, 175, 210)),
                    (y + h - 13, (140, 185, 215)),
                    (y + h - 6, (160, 200, 225))):
        _wave(c, x + 6, x + w - 70, wy, 2, col)
    # sun reflection: short bright streaks on the water, moved left
    # so they no longer pass under the credibility badge
    for i, yy in enumerate((y + h - 19, y + h - 14, y + h - 9, y + h - 4)):
        c.hline(x + w - 104, yy, 30 - i * 5, (255, 205, 130), 2)
    # angled hull: the deck slopes gently down toward a raked bow
    deck0 = (x + 118, y + h - 48)
    deck1 = (x + w - 66, y + h - 38)
    hull = [deck0, deck1, (x + w - 16, y + h - 24),
            (x + w - 30, y + h - 20), (x + 126, y + h - 20)]
    c.fill_polygon(hull, (30, 41, 59))
    # lit deck edge (two parallel lines along the slope)
    _line(c, deck0[0], deck0[1], deck1[0], deck1[1], (110, 140, 170))
    _line(c, deck0[0], deck0[1] + 1, deck1[0], deck1[1] + 1, (90, 120, 150))
    # red waterline just above the hull's bottom edge
    _line(c, x + 128, y + h - 22, x + w - 32, y + h - 22, RED)
    _line(c, x + 128, y + h - 21, x + w - 32, y + h - 21, RED)
    # containers: parallelograms leaning with the deck slope
    cols = [(220, 38, 38), (234, 88, 12), (37, 99, 235), (22, 163, 74),
            (234, 179, 8)]
    zone0, zone1 = x + 126, x + w - 78
    cw = (zone1 - zone0) // 5

    def deck_y(px):
        return y + h - 48 + (px - x - 118) * 10 // (w - 184)
    for i, col in enumerate(cols):
        bx0 = zone0 + i * cw
        bx1 = bx0 + cw - 3
        quad = [(bx0, deck_y(bx0)), (bx1, deck_y(bx1)),
                (bx1 + 3, deck_y(bx1) - 18), (bx0 + 3, deck_y(bx0) - 18)]
        c.fill_polygon(quad, col)
        light = tuple(min(255, ch + 70) for ch in col)
        top = [(bx0 + 3, deck_y(bx0) - 18), (bx1 + 3, deck_y(bx1) - 18),
               (bx1 + 3, deck_y(bx1) - 15), (bx0 + 3, deck_y(bx0) - 15)]
        c.fill_polygon(top, light)
    # bridge tower mid-ship, leaning with the hull, window band
    bx = x + w // 2 - 8
    by = deck_y(bx)
    tower = [(bx, by), (bx + 14, by), (bx + 16, by - 14), (bx + 2, by - 14)]
    c.fill_polygon(tower, (245, 245, 245))
    c.fill_polygon([(bx + 2, by - 13), (bx + 15, by - 13),
                    (bx + 15, by - 9), (bx + 2, by - 9)], (30, 60, 90))
    _line(c, bx + 9, by - 14, bx + 9, by - 22, (245, 245, 245))
    # sea mine: black ball with spikes, floating left of the ship
    mx, my = x + 30, y + h - 14
    c.circle(mx, my, 5, (17, 24, 39))
    c.circle(mx - 2, my - 2, 2, (90, 90, 90))
    for dx, dy in ((-7, 0), (7, 0), (0, -7), (0, 7),
                   (-5, -5), (5, -5), (-5, 5), (5, 5)):
        c.circle(mx + dx, my + dy, 1, (17, 24, 39))
    # explosion burst above the mine, layered: glow, orange star,
    # red core, white flash
    _glow(c, x + 58, y + 16, 14, (255, 150, 60), 70)
    c.fill_polygon(_star_points(x + 58, y + 16, 11, 4), (234, 179, 8))
    c.fill_polygon(_star_points(x + 58, y + 16, 5, 2), (220, 38, 38))
    c.fill_polygon(_star_points(x + 58, y + 16, 3, 1), (255, 240, 200))
    # smoke plumes rising from the burst, drifting right with the
    # wind; every disc stays inside the scene (top edge y+1)
    _soft_disc(c, x + 64, y + 12, 6, (110, 110, 110), 65)
    _soft_disc(c, x + 72, y + 7, 5, (125, 125, 125), 55)
    _soft_disc(c, x + 80, y + 5, 4, (140, 140, 140), 45)
    _soft_disc(c, x + 88, y + 4, 3, (155, 155, 155), 35)
    # crisp hull outline, container seams, and a second mine
    # drifting right of the ship, clear of the credibility chip
    _outline_polygon(c, hull, (16, 24, 40))
    for i in range(1, 5):
        cx = zone0 + i * cw
        _line(c, cx - 1, deck_y(cx), cx + 2, deck_y(cx) - 18, (16, 24, 40))
    mx2, my2 = x + w - 72, y + h - 12
    c.circle(mx2, my2, 4, (17, 24, 39))
    for dx, dy in ((-6, 0), (6, 0), (0, -6), (0, 6),
                   (-4, -4), (4, -4), (-4, 4), (4, 4)):
        c.circle(mx2 + dx, my2 + dy, 1, (17, 24, 39))
    _glow(c, mx2, my2 - 8, 8, (255, 150, 60), 45)
    _soft_disc(c, mx2 + 4, my2 - 12, 3, (130, 130, 130), 45)


def scene_ballot(c, x, y, w, h):
    # Spain votes in a snap election: ballot box, paper slip,
    # green tick, small Spanish flag planted on the box.
    _vgrad(c, x, y, w, h, (220, 230, 242), (244, 242, 234))
    _soft_disc(c, x + w // 2, y + h - 4, 40, (120, 115, 105), 30)
    # queue of voters waiting behind the box: muted silhouettes
    for qx in (x + 22, x + 40, x + 58):
        c.circle(qx, y + 14, 5, (140, 148, 165))
        c.rect(qx - 7, y + 20, 14, 10, (140, 148, 165))
        c.rect(qx - 7, y + 20, 14, 2, (165, 172, 186))
    # table: warm wood band along the bottom
    c.rect(x, y + h - 14, w, 14, (176, 138, 88))
    c.rect(x, y + h - 14, w, 2, (140, 108, 66))
    # stack of ballot papers on the left
    for py in (y + 44, y + 50, y + 56):
        c.rect(x + 16, py, 34, 7, (255, 255, 255))
        c.hline(x + 20, py + 3, 26, (180, 180, 180), 1)
    # ballot box: narrower and centred, not filling the scene;
    # lit left face, shaded right face
    bw = min(110, int(w * 0.45))
    bx = x + (w - bw) // 2
    top, bot = y + 32, y + h - 14
    cx = x + w // 2
    c.fill_polygon([(bx, top), (bx + bw, top),
                    (bx + bw - 8, bot), (bx + 8, bot)],
                   (37, 99, 235))
    c.fill_polygon([(bx, top), (bx + bw // 2, top),
                    (bx + bw // 2 - 4, bot), (bx + 8, bot)],
                   (74, 134, 245))
    c.fill_polygon([(bx + bw // 2, top), (bx + bw, top),
                    (bx + bw - 8, bot), (bx + bw // 2 - 4, bot)],
                   (28, 78, 200))
    # top face of the box, lit from above, so the box reads 3D
    c.fill_polygon([(bx - 4, top), (bx + bw + 4, top),
                    (bx + bw, top - 5), (bx, top - 5)],
                   (120, 170, 250))
    c.rect(cx - 16, top - 4, 32, 5, (20, 40, 80))
    c.fill_polygon([(cx - 11, top - 4), (cx + 1, top - 4),
                    (cx + 9, top - 22), (cx - 3, top - 22)],
                   (255, 255, 255))
    c.hline(cx - 7, top - 16, 12, (37, 99, 235), 2)
    c.hline(cx - 7, top - 11, 12, (37, 99, 235), 2)
    # green tick on the box front
    c.fill_polygon([(cx - 12, top + 14), (cx - 3, top + 25),
                    (cx + 15, top + 5), (cx + 10, top + 3),
                    (cx - 3, top + 18), (cx - 8, top + 10)],
                   (22, 163, 74))
    # Spanish flag on the box, right side
    fx = bx + bw + 6
    c.rect(fx, top + 2, 2, 12, (90, 90, 90))
    c.rect(fx + 2, top + 2, 16, 10, (255, 255, 255))
    c.rect(fx + 2, top + 2, 16, 3, (220, 38, 38))
    c.rect(fx + 2, top + 9, 16, 3, (220, 38, 38))
    c.rect(fx + 2, top + 5, 16, 4, (234, 179, 8))
    # a pencil resting on the ballot papers, left of the box
    c.rect(x + 14, y + 41, 4, 3, (220, 38, 38))
    c.rect(x + 18, y + 41, 28, 3, (234, 179, 8))
    c.fill_polygon([(x + 46, y + 41), (x + 51, y + 42),
                    (x + 46, y + 44)], (220, 180, 130))
    # crisp box outline, a check mark on the slip going into the
    # slot, and a baseline under each waiting voter
    _outline_polygon(c, [(bx, top), (bx + bw, top),
                         (bx + bw - 8, bot), (bx + 8, bot)],
                     (16, 40, 90))
    _outline_polygon(c, [(bx - 4, top), (bx + bw + 4, top),
                         (bx + bw, top - 5), (bx, top - 5)],
                     (16, 40, 90))
    c.fill_polygon([(cx - 2, top - 11), (cx + 1, top - 8),
                    (cx + 7, top - 17), (cx + 5, top - 18),
                    (cx + 1, top - 12), (cx, top - 13)],
                   (37, 99, 235))
    for qx in (x + 22, x + 40, x + 58):
        c.hline(qx - 7, y + 30, 14, (110, 118, 135), 1)


def scene_troops(c, x, y, w, h):
    # Pakistan sends troops to Saudi Arabia: three soldiers with
    # rifles, Saudi green flag.
    # desert sky and ground, sun low on the left
    _vgrad(c, x, y, w, h - 18, (250, 214, 150), (238, 196, 130))
    _glow(c, x + 30, y + 12, 14, (255, 224, 160), 70)
    _vgrad(c, x, y + h - 18, w, 18, (190, 158, 104), (165, 132, 84))
    _speckle(c, x, y + h - 18, w, 18, (120, 95, 60), 6, 11)
    # distant dune line
    c.fill_polygon([(x, y + h - 18), (x + w // 3, y + h - 26),
                    (x + 2 * w // 3, y + h - 20), (x + w, y + h - 26),
                    (x + w, y + h - 18)], (214, 178, 118))
    # a paler second ridge behind it, for depth
    c.fill_polygon([(x, y + h - 24), (x + w // 4, y + h - 31),
                    (x + w // 2, y + h - 26), (x + 3 * w // 4, y + h - 32),
                    (x + w, y + h - 27), (x + w, y + h - 24)],
                   (226, 194, 138))
    # distant convoy truck on the ridge, hazy silhouette
    tx, ty = x + 158, y + h - 38
    c.rect(tx, ty, 22, 8, (120, 100, 70))
    c.rect(tx + 22, ty + 2, 8, 6, (120, 100, 70))
    c.circle(tx + 5, ty + 9, 2, (60, 50, 35))
    c.circle(tx + 17, ty + 9, 2, (60, 50, 35))
    c.circle(tx + 26, ty + 9, 2, (60, 50, 35))
    # Saudi flag: green with a lit top edge
    c.rect(x + 14, y + 10, 4, 44, (90, 90, 90))
    c.rect(x + 18, y + 10, 34, 20, (22, 163, 74))
    c.rect(x + 18, y + 10, 34, 3, (60, 200, 110))
    c.hline(x + 22, y + 17, 26, (255, 255, 255), 2)
    c.hline(x + 26, y + 23, 18, (255, 255, 255), 2)
    # three soldiers with slung rifles, helmets catching the light;
    # bigger and spread across the scene, not crowded on the right
    for i, fx in enumerate((int(w * 0.34), int(w * 0.57), int(w * 0.80))):
        c.fill_polygon([(x + fx - 10, y + 28), (x + fx - 8, y + 28),
                        (x + fx + 8, y + 54), (x + fx + 6, y + 54)],
                       (90, 90, 90))
        c.circle(x + fx, y + 22, 8, (30, 41, 59))
        c.circle(x + fx - 3, y + 20, 3, (90, 120, 150))
        c.rect(x + fx - 7, y + 31, 14, 22, (30, 41, 59))
        c.rect(x + fx - 7, y + 31, 4, 22, (70, 85, 110))
        c.rect(x + fx - 6, y + 53, 5, 11, (30, 41, 59))
        c.rect(x + fx + 1, y + 53, 5, 11, (30, 41, 59))
        # ground shadow and a puff of dust at the boots
        c.rect(x + fx - 9, y + 63, 18, 2, (150, 120, 75))
        _soft_disc(c, x + fx + 5, y + 58, 5, (215, 190, 145), 45)
    # rifle barrels over the shoulder, helmet bands, body edge
    # shading, and a finial ball on the flag pole
    for i, fx in enumerate((int(w * 0.34), int(w * 0.57), int(w * 0.80))):
        _line(c, x + fx + 4, y + 30, x + fx + 14, y + 14, (20, 20, 20))
        _line(c, x + fx - 8, y + 22, x + fx + 8, y + 22, (16, 24, 40))
        c.rect(x + fx + 7, y + 31, 2, 22, (16, 24, 40))
    c.circle(x + 16, y + 9, 2, (220, 200, 120))


def scene_parliament(c, x, y, w, h):
    # Netanyahu offers Eisenkot first turn: Israel's parliament,
    # blue-and-white flag on top.
    # morning sky, sun glow behind the flag
    _vgrad(c, x, y, w, h, (214, 230, 244), (240, 238, 230))
    _glow(c, x + w // 2, y + 8, 16, (255, 226, 160), 60)
    _soft_disc(c, x + w // 2, y + h - 4, 40, (120, 115, 105), 28)
    # two thin clouds over the chamber
    _soft_disc(c, x + 26, y + 8, 6, (255, 255, 255), 40)
    _soft_disc(c, x + w - 28, y + 6, 5, (255, 255, 255), 35)
    cx = x + w // 2
    # low dome rising behind the pediment, with a finial
    c.circle(cx, y + 18, 12, (140, 135, 128))
    # Israeli flag on top: white with two blue stripes
    c.rect(cx - 1, y + 2, 2, 10, (90, 90, 90))
    c.rect(cx + 1, y + 2, 14, 8, (255, 255, 255))
    c.rect(cx + 1, y + 2, 14, 2, (37, 99, 235))
    c.rect(cx + 1, y + 8, 14, 2, (37, 99, 235))
    # pediment: wide triangle, sunlit face with a shaded edge
    c.fill_polygon([(x + 8, y + 28), (x + w - 8, y + 28),
                    (cx, y + 12)], (155, 150, 142))
    c.fill_polygon([(cx, y + 12), (x + w - 8, y + 28),
                    (cx, y + 28)], (140, 135, 128))
    # entablature
    c.rect(x + 12, y + 28, w - 24, 5, (120, 113, 108))
    c.rect(x + 12, y + 28, w - 24, 2, (150, 143, 138))
    # four columns: lit face, shaded side, capital on top
    for i in range(4):
        colx = x + 24 + i * ((w - 48) // 3)
        c.rect(colx - 1, y + 30, 10, 3, (160, 150, 138))
        c.rect(colx, y + 33, 8, 17, (180, 170, 155))
        c.rect(colx + 5, y + 33, 3, 17, (150, 140, 128))
    # side wings, lower than the colonnade, with lit top edges
    c.rect(x + 2, y + 36, 10, 14, (150, 142, 130))
    c.rect(x + 2, y + 36, 10, 2, (175, 168, 156))
    c.rect(x + w - 12, y + 36, 10, 14, (150, 142, 130))
    c.rect(x + w - 12, y + 36, 10, 2, (175, 168, 156))
    # two base steps
    c.rect(x + 10, y + 50, w - 20, 5, (120, 113, 108))
    c.rect(x + 6, y + 55, w - 12, 5, (100, 95, 90))
    # walkway in front of the steps
    c.rect(x + w // 2 - 14, y + 60, 28, 4, (110, 104, 98))
    # two diplomats shaking hands on the walkway: dark suit left,
    # grey suit right, hands meeting at the centre; and a crisp
    # outline on the pediment
    for dx, suit, shade in ((-14, (30, 41, 59), (70, 85, 110)),
                            (8, (90, 90, 90), (130, 130, 130))):
        hx = cx + dx
        c.circle(hx + 3, y + 40, 3, (220, 190, 160))
        c.rect(hx, y + 43, 6, 11, suit)
        c.rect(hx, y + 43, 2, 11, shade)
        c.rect(hx + 1, y + 54, 2, 6, suit)
        c.rect(hx + 4, y + 54, 2, 6, suit)
    _line(c, cx - 8, y + 47, cx - 1, y + 49, (220, 190, 160))
    _line(c, cx + 2, y + 49, cx + 9, y + 47, (220, 190, 160))
    _outline_polygon(c, [(x + 8, y + 28), (x + w - 8, y + 28),
                         (cx, y + 12)], (110, 105, 98))


def scene_drone(c, x, y, w, h):
    # Russia says it downed 1,246 drones: a swarm of quadcopters,
    # one bursting in a red star.
    # night sky with stars and a hazy horizon
    _vgrad(c, x, y, w, h, (14, 20, 40), (42, 56, 86))
    for sx, sy in ((x + 16, y + 8), (x + w - 20, y + 6), (x + w // 2, y + 4),
                   (x + 30, y + 22), (x + w - 40, y + 26)):
        c.circle(sx, sy, 1, (226, 232, 240))
    _soft_disc(c, x + w // 2, y + h - 6, 30, (120, 140, 180), 40)
    cx, cy = x + w // 2 - 14, y + h // 2 + 4
    # main quadcopter: big body, four rotor arms, white rotors;
    # bright top edge, rotor blur discs
    c.rect(cx - 20, cy - 7, 40, 14, (148, 163, 184))
    c.rect(cx - 20, cy - 7, 40, 3, (190, 200, 215))
    c.circle(cx, cy, 6, (220, 38, 38))
    c.circle(cx - 2, cy - 2, 2, (255, 120, 120))
    for dx, dy in ((-32, -18), (32, -18), (-32, 18), (32, 18)):
        c.hline(cx + dx - 12, cy + dy, 24, (148, 163, 184), 2)
        c.circle(cx + dx, cy + dy, 5, (226, 232, 240))
        _soft_disc(c, cx + dx, cy + dy, 7, (226, 232, 240), 60)
    # two smaller drones behind: a swarm, not one craft
    sx, sy = x + 28, y + 34
    c.rect(sx - 10, sy - 4, 20, 8, (100, 116, 139))
    c.circle(sx - 14, sy - 6, 3, (226, 232, 240))
    c.circle(sx + 14, sy - 6, 3, (226, 232, 240))
    sx2, sy2 = x + 22, y + h - 14
    c.rect(sx2 - 8, sy2 - 3, 16, 6, (100, 116, 139))
    c.circle(sx2 - 11, sy2 - 5, 3, (226, 232, 240))
    c.circle(sx2 + 11, sy2 - 5, 3, (226, 232, 240))
    # third tiny drone, right of the number badge
    sx3, sy3 = x + 40, y + 12
    c.rect(sx3 - 7, sy3 - 3, 14, 6, (100, 116, 139))
    c.circle(sx3 - 9, sy3 - 4, 2, (226, 232, 240))
    c.circle(sx3 + 9, sy3 - 4, 2, (226, 232, 240))
    # red burst: one of them being shot down, moved clear of the
    # credibility badge at the bottom-right
    bx, by = x + w - 70, y + h - 14
    _glow(c, bx, by, 14, (255, 120, 40), 70)
    c.fill_polygon(_star_points(bx, by, 9, 3), (220, 38, 38))
    c.fill_polygon(_star_points(bx, by, 4, 2), (250, 204, 21))
    # crisp body outline, rotor motion ticks, burst debris
    c.hline(cx - 20, cy + 7, 40, (60, 70, 90), 1)
    c.vline(cx - 20, cy - 7, 14, (60, 70, 90), 1)
    c.vline(cx + 19, cy - 7, 14, (60, 70, 90), 1)
    for dx, dy in ((-32, -18), (32, -18), (-32, 18), (32, 18)):
        c.hline(cx + dx - 8, cy + dy - 9, 16, (200, 210, 230), 1)
    for ddx, ddy in ((-12, -8), (10, -10), (-9, 9), (12, 7)):
        c.circle(bx + ddx, by + ddy, 1, (255, 200, 120))


def scene_pylon(c, x, y, w, h):
    # Zelenskyy warns of attack on power grid: pylon, lightning,
    # a dark house with its lights out.
    # dusk sky, sun setting behind the tower
    _vgrad(c, x, y, w, h, (254, 226, 170), (238, 196, 140))
    _glow(c, x + w // 2 - 26, y + 10, 14, (255, 214, 140), 70)
    _soft_disc(c, x + w - 30, y + 10, 8, (255, 230, 190), 35)
    cx = x + w // 2 - 26
    # A-frame tower in thin strokes: two legs, two crossbars, two arms;
    # lit edge on the left leg
    c.fill_polygon([(cx - 2, y + 12), (cx + 2, y + 12),
                    (cx + 6, y + h - 6), (cx + 2, y + h - 6)], (90, 90, 90))
    c.fill_polygon([(cx - 2, y + 12), (cx + 2, y + 12),
                    (cx - 2, y + h - 6), (cx - 6, y + h - 6)], (90, 90, 90))
    c.fill_polygon([(cx - 2, y + 12), (cx - 1, y + 12),
                    (cx - 5, y + h - 6), (cx - 6, y + h - 6)],
                   (150, 150, 150))
    c.hline(cx - 14, y + 18, 28, (90, 90, 90), 2)
    c.hline(cx - 10, y + 28, 20, (90, 90, 90), 2)
    c.hline(cx - 18, y + 12, 36, (90, 90, 90), 2)
    # lightning bolt with a glow, raised clear of the badge
    bx = x + w - 58
    _glow(c, bx + 11, y + 30, 12, (250, 204, 21), 60)
    c.fill_polygon([(bx + 14, y + 14), (bx + 2, y + 30), (bx + 10, y + 30),
                    (bx, y + 44), (bx + 20, y + 28), (bx + 12, y + 28),
                    (bx + 22, y + 14)], (234, 179, 8))
    c.fill_polygon([(bx + 14, y + 14), (bx + 8, y + 24), (bx + 12, y + 24),
                    (bx + 8, y + 34), (bx + 16, y + 26), (bx + 12, y + 26),
                    (bx + 20, y + 14)], (250, 220, 90))
    # dark house, lights out, bottom left; roof catches the dusk
    hx, hy = x + 10, y + h - 22
    c.fill_polygon([(hx, hy), (hx + 32, hy), (hx + 16, hy - 10)],
                   (60, 60, 60))
    c.fill_polygon([(hx, hy), (hx + 16, hy), (hx + 16, hy - 10)],
                   (90, 80, 70))
    c.rect(hx + 2, hy, 28, 16, (100, 100, 105))
    c.rect(hx + 2, hy, 28, 3, (130, 130, 135))
    c.rect(hx + 7, hy + 6, 5, 6, (30, 41, 59))
    c.rect(hx + 20, hy + 6, 5, 6, (30, 41, 59))
    # sagging power lines from the tower toward the dark house and
    # off to the right, and insulator discs on the crossarms
    _line(c, cx - 18, y + 12, cx - 40, y + 24, (70, 70, 70))
    _line(c, cx - 40, y + 24, hx + 16, y + 32, (70, 70, 70))
    _line(c, cx + 18, y + 12, cx + 40, y + 22, (70, 70, 70))
    c.circle(cx - 14, y + 18, 2, (220, 220, 220))
    c.circle(cx + 14, y + 18, 2, (220, 220, 220))
    c.circle(cx - 10, y + 28, 2, (220, 220, 220))
    c.circle(cx + 10, y + 28, 2, (220, 220, 220))


def scene_rally(c, x, y, w, h):
    # Hasina supporters rally in Gopalganj: stage, microphone,
    # crowd. (The boxing glove from the old rally card is gone:
    # this is a political rally now, not a boxing bill.)
    # red stage with a spotlight glow from above
    _vgrad(c, x, y, w, h, (140, 18, 28), (178, 26, 38))
    _glow(c, x + w // 2, y + 6, 22, (255, 200, 180), 50)
    c.rect(x + 10, y + h - 30, w - 20, 8, (90, 20, 25))
    c.rect(x + 10, y + h - 30, w - 20, 2, (140, 40, 45))
    # microphone: stand with a lit edge, round head with shading
    c.rect(x + w // 2 - 3, y + 14, 6, 26, (245, 245, 245))
    c.rect(x + w // 2 - 3, y + 14, 2, 26, (200, 200, 200))
    c.circle(x + w // 2, y + 12, 6, (245, 245, 245))
    c.circle(x + w // 2 - 2, y + 10, 2, (200, 200, 200))
    # crowd: heads in slightly varied shades, one raised hand
    for i in range(7):
        fx = x + 14 + i * ((w - 28) // 6)
        shade = (250, 247, 239) if i % 2 == 0 else (232, 226, 214)
        c.circle(fx, y + h - 14, 5, shade)
    c.rect(x + 12, y + 8, 22, 14, (37, 99, 235))
    c.rect(x + 12, y + 8, 22, 3, (90, 140, 250))
    c.rect(x + w - 34, y + 8, 22, 14, (255, 255, 255))
    c.rect(x + w - 34, y + 8, 22, 3, (220, 220, 220))
    # second row of heads behind the front row, shoulders on the
    # front row, microphone cable down to the stage, dark stage edge
    for i in range(6):
        fx = x + 22 + i * ((w - 44) // 5)
        c.circle(fx, y + h - 24, 4, (232, 226, 214) if i % 2 else (250, 247, 239))
    for i in range(7):
        fx = x + 14 + i * ((w - 28) // 6)
        c.rect(fx - 6, y + h - 9, 12, 9, (250, 247, 239) if i % 2 == 0 else (232, 226, 214))
    _line(c, x + w // 2 + 2, y + 18, x + w // 2 + 10, y + 34, (220, 220, 220))
    c.hline(x + 10, y + h - 23, w - 20, (60, 15, 18), 1)


def scene_bank(c, x, y, w, h):
    # Rial crashes past 3 million: a bank, columns and
    # pediment, door sign on the door.
    _vgrad(c, x, y, w, h, (224, 230, 240), (240, 238, 232))
    _soft_disc(c, x + w // 2, y + h - 4, 36, (120, 115, 105), 28)
    # pediment: sunlit face with a shaded edge
    c.fill_polygon([(x + 8, y + 22), (x + w - 8, y + 22),
                    (x + w // 2, y + 6)], (115, 115, 120))
    c.fill_polygon([(x + w // 2, y + 6), (x + w - 8, y + 22),
                    (x + w // 2, y + 22)], (100, 100, 105))
    c.rect(x + 12, y + 22, w - 24, 4, (60, 60, 60))
    c.rect(x + 12, y + 22, w - 24, 2, (90, 90, 90))
    # columns: lit face, shaded side
    for i in range(4):
        cx = x + 20 + i * ((w - 40) // 3)
        c.rect(cx, y + 26, 7, h - 44, (180, 170, 155))
        c.rect(cx + 4, y + 26, 3, h - 44, (150, 140, 128))
    c.rect(x + 12, y + h - 18, w - 24, 4, (60, 60, 60))
    # steps under the door
    c.rect(x + w // 2 - 20, y + h - 14, 40, 4, (120, 113, 108))
    c.rect(x + w // 2 - 16, y + h - 34, 32, 10, (220, 38, 38))
    c.rect(x + w // 2 - 16, y + h - 34, 32, 2, (255, 120, 120))
    # pediment outline, column capitals and bases, sign lettering
    _outline_polygon(c, [(x + 8, y + 22), (x + w - 8, y + 22),
                         (x + w // 2, y + 6)], (70, 70, 72))
    for i in range(4):
        cx = x + 20 + i * ((w - 40) // 3)
        c.rect(cx - 1, y + 26, 9, 2, (200, 190, 175))
        c.rect(cx - 1, y + h - 20, 9, 2, (160, 150, 138))
    c.hline(x + w // 2 - 12, y + h - 31, 24, (255, 255, 255), 1)
    c.hline(x + w // 2 - 12, y + h - 28, 24, (255, 255, 255), 1)
    c.hline(x + 12, y + h - 18, w - 24, (40, 40, 40), 1)


def scene_tower(c, x, y, w, h):
    # KMT keeps Taipei: Taipei 101, tapered tiers with lit windows.
    # blue sky, sun glow, drifting clouds
    _vgrad(c, x, y, w, h, (186, 214, 232), (224, 234, 242))
    _glow(c, x + w - 24, y + 10, 14, (255, 226, 160), 70)
    _soft_disc(c, x + 24, y + 12, 8, (255, 255, 255), 45)
    _soft_disc(c, x + w - 44, y + 30, 6, (255, 255, 255), 40)
    cx = x + w // 2
    # tapered tower with setbacks, like Taipei 101: tall tiers, lit windows
    for i, tw in enumerate((48, 42, 36, 30)):
        ty = y + 10 + i * 12
        c.rect(cx - tw // 2, ty, tw, 11, (30, 41, 59))
        c.rect(cx - tw // 2, ty, tw, 2, (90, 120, 150))
        c.rect(cx + tw // 2 - 3, ty, 3, 11, (16, 24, 40))
        for wx in range(3):
            lit = (250, 204, 21) if (i + wx) % 2 == 0 else (200, 220, 240)
            c.rect(cx - tw // 2 + 6 + wx * (tw // 3), ty + 5, 3, 3, lit)
    # spire
    c.rect(cx - 2, y + 2, 4, 8, (30, 41, 59))
    c.circle(cx, y + 2, 2, (250, 204, 21))
    # ground line and two suns (city lights)
    c.rect(x + 10, y + h - 6, w - 20, 4, (90, 90, 90))
    c.circle(x + 16, y + 40, 6, (250, 204, 21))
    _glow(c, x + 16, y + 40, 9, (250, 204, 21), 50)
    c.circle(x + w - 18, y + 22, 4, (255, 255, 255))
    # flanking city silhouettes, tier floor lines, spire beacon
    c.rect(x + 34, y + h - 26, 18, 20, (70, 85, 110))
    c.rect(x + 34, y + h - 26, 18, 2, (120, 140, 170))
    c.rect(x + w - 32, y + h - 22, 18, 16, (70, 85, 110))
    c.rect(x + w - 32, y + h - 22, 18, 2, (120, 140, 170))
    for i, tw in enumerate((48, 42, 36, 30)):
        ty = y + 10 + i * 12
        c.hline(cx - tw // 2, ty + 10, tw, (16, 24, 40), 1)
    _glow(c, cx, y + 2, 7, (250, 204, 21), 55)


def scene_school(c, x, y, w, h):
    # Blast near an Afghan school kills 10 students: the school,
    # an explosion burst at its wall, smoke rising.
    # warm afternoon sky, sun glow
    _vgrad(c, x, y, w, h, (254, 232, 180), (244, 214, 160))
    _glow(c, x + w - 26, y + 10, 13, (255, 220, 150), 65)
    _soft_disc(c, x + w // 2, y + h - 4, 36, (120, 110, 95), 28)
    # school wall with a lit top edge, red roof
    c.rect(x + 14, y + 24, w - 28, h - 40, (220, 180, 130))
    c.rect(x + 14, y + 24, w - 28, 3, (240, 205, 155))
    c.rect(x + 14, y + h - 16, w - 28, 3, (190, 150, 105))
    c.fill_polygon([(x + 8, y + 24), (x + w - 8, y + 24),
                    (x + w // 2, y + 8)], (163, 22, 33))
    c.fill_polygon([(x + w // 2, y + 8), (x + w - 8, y + 24),
                    (x + w // 2, y + 24)], (140, 18, 28))
    c.rect(x + w // 2 - 8, y + h - 30, 16, 14, (90, 60, 30))
    c.rect(x + 22, y + 34, 14, 12, (186, 214, 232))
    c.rect(x + w - 36, y + 34, 14, 12, (186, 214, 232))
    c.hline(x + 22, y + 40, 14, (163, 22, 33), 2)
    c.hline(x + w - 36, y + 40, 14, (163, 22, 33), 2)
    # explosion burst at the left wall, kept clear of the badge:
    # layered star with a white flash core, debris flying out
    bx, by = x + 34, y + h - 18
    _glow(c, bx, by, 14, (255, 150, 60), 70)
    c.fill_polygon(_star_points(bx, by, 11, 4), (234, 88, 12))
    c.fill_polygon(_star_points(bx, by, 5, 2), (250, 204, 21))
    c.fill_polygon(_star_points(bx, by, 3, 1), (255, 240, 200))
    for dx, dy, col in ((-15, -9, (60, 60, 60)), (17, -11, (234, 88, 12)),
                        (-12, 7, (90, 60, 40)), (19, 5, (60, 60, 60))):
        c.circle(bx + dx, by + dy, 1, col)
    # smoke rising from the blast: dark at the base, pale at the top
    _soft_disc(c, bx + 2, y + h - 24, 7, (105, 105, 105), 65)
    _soft_disc(c, bx + 8, y + h - 30, 6, (125, 125, 125), 70)
    _soft_disc(c, bx + 14, y + h - 38, 5, (145, 145, 145), 60)
    _soft_disc(c, bx + 20, y + h - 46, 4, (165, 165, 165), 55)
    _soft_disc(c, bx + 25, y + h - 52, 3, (185, 185, 185), 50)
    # cracked plaster on the wall above the blast, clear of the window
    c.fill_polygon([(x + 46, y + 42), (x + 51, y + 34), (x + 55, y + 41),
                    (x + 60, y + 33), (x + 64, y + 41), (x + 68, y + 47),
                    (x + 46, y + 47)], (90, 60, 40))


def scene_vial(c, x, y, w, h):
    # Uganda starts Africa's first mRNA Ebola trial: vaccine vial
    # with a medical cross, syringe beside it.
    # pale green lab background, soft light from above
    _vgrad(c, x, y, w, h, (214, 244, 228), (240, 250, 242))
    _soft_disc(c, x + w // 2, y + h - 4, 34, (150, 170, 155), 30)
    cx = x + w // 2 - 18
    # vial: liquid gradient, bright edge, dark side
    _vgrad(c, cx - 12, y + 12, 24, 36, (60, 200, 130), (16, 130, 60))
    c.rect(cx - 12, y + 12, 3, 36, (120, 230, 170))
    c.rect(cx + 9, y + 12, 3, 36, (10, 100, 48))
    c.rect(cx - 8, y + 6, 16, 6, (60, 60, 60))
    c.rect(cx - 8, y + 6, 16, 2, (120, 120, 120))
    c.rect(cx - 12, y + 28, 24, 8, (255, 255, 255))
    # white medical cross on the vial
    c.rect(cx - 2, y + 15, 4, 11, (255, 255, 255))
    c.rect(cx - 6, y + 18, 12, 4, (255, 255, 255))
    # syringe, horizontal at the bottom left, kept clear of the badge
    c.rect(x + 8, y + 44, 26, 7, (148, 163, 184))
    c.rect(x + 8, y + 44, 26, 2, (190, 200, 215))
    c.rect(x + 2, y + 46, 6, 3, (100, 100, 100))
    c.rect(x + 34, y + 42, 6, 11, (30, 41, 59))
    c.rect(x + 40, y + 44, 8, 7, (22, 163, 74))
    # measurement ticks on the vial, syringe graduations and
    # needle, a second bottle, and a shelf line under both
    for ty in (y + 18, y + 22):
        c.hline(cx + 6, ty, 6, (10, 100, 48), 1)
    c.vline(cx - 12, y + 12, 36, (10, 100, 48), 1)
    for sx in (x + 14, x + 20, x + 26):
        c.vline(sx, y + 44, 7, (100, 116, 139), 1)
    _line(c, x + 48, y + 47, x + 58, y + 47, (150, 150, 150))
    c.rect(x + w - 30, y + 32, 12, 14, (180, 200, 190))
    c.rect(x + w - 27, y + 28, 6, 4, (120, 130, 125))
    c.hline(x + 8, y + 52, w - 16, (150, 170, 155), 1)


def scene_flood(c, x, y, w, h):
    # Floods kill 34 in Ecuador: a house half under water, rain
    # falling, a second roof poking out of the flood.
    # storm sky, rain, flood water with a reflection
    _vgrad(c, x, y, w, h - 22, (170, 190, 210), (210, 220, 232))
    _soft_disc(c, x + w // 3, y + 8, 12, (150, 160, 175), 50)
    _soft_disc(c, x + 2 * w // 3, y + 6, 9, (150, 160, 175), 45)
    # rain: four slanted streaks from the top
    for rx in (x + 18, x + 52, x + w - 60, x + w - 26):
        c.fill_polygon([(rx, y + 4), (rx + 2, y + 4),
                        (rx - 4, y + 16), (rx - 6, y + 16)],
                       (120, 140, 170))
    # house: roof with a lit edge, wall with a light top
    c.fill_polygon([(x + 16, y + 30), (x + w - 16, y + 30),
                    (x + w // 2, y + 12)], (163, 22, 33))
    c.fill_polygon([(x + w // 2, y + 12), (x + w - 16, y + 30),
                    (x + w // 2, y + 30)], (140, 18, 28))
    c.rect(x + 20, y + 30, w - 40, 22, (220, 180, 130))
    c.rect(x + 20, y + 30, w - 40, 3, (240, 205, 155))
    # flood water: gradient with wave lines and the house reflection
    _vgrad(c, x, y + h - 22, w, 22, (58, 110, 150), (38, 84, 126))
    c.rect(x + w // 2 - 16, y + h - 22, 32, 8, (90, 120, 150))
    for wy in (y + h - 18, y + h - 10):
        for i in range(4):
            wx = x + 8 + i * ((w - 16) // 4)
            c.hline(wx, wy, (w - 16) // 4 - 6, (180, 210, 235), 3)
    # second roof poking out of the water, left, clear of the badge
    c.fill_polygon([(x + 10, y + h - 12), (x + 42, y + h - 12),
                    (x + 26, y + h - 26)], (163, 22, 33))
    c.fill_polygon([(x + 26, y + h - 26), (x + 42, y + h - 12),
                    (x + 26, y + h - 12)], (140, 18, 28))


def scene_ball(c, x, y, w, h):
    # Everton hold Liverpool 1-1 in the derby: a football in front
    # of a goal.
    # pitch with mowing stripes and a touchline
    _vgrad(c, x, y, w, h, (26, 170, 80), (18, 140, 66))
    for i in range(4):
        if i % 2 == 0:
            c.rect(x, y + i * (h // 4), w, h // 4, (30, 178, 88))
    _speckle(c, x, y, w, h, (10, 110, 55), 4, 13)
    # goal frame: two posts and a crossbar, shaded sides
    c.rect(x + 12, y + 8, 4, 40, (255, 255, 255))
    c.rect(x + 15, y + 8, 1, 40, (200, 200, 200))
    c.rect(x + w - 16, y + 8, 4, 40, (255, 255, 255))
    c.rect(x + w - 13, y + 8, 1, 40, (200, 200, 200))
    c.rect(x + 12, y + 8, w - 24, 4, (255, 255, 255))
    # net: faint grid behind the posts
    for ny in (y + 16, y + 24, y + 32, y + 40):
        c.hline(x + 16, ny, w - 32, (220, 220, 220), 1)
    # touchline
    c.rect(x, y + h - 10, w, 10, (255, 255, 255))
    c.rect(x, y + h - 10, w, 2, (220, 220, 220))
    # centre circle and centre line behind the ball, and vertical
    # strands on the goal net
    _ring(c, x + w // 2, y + h // 2 + 2, 26, (255, 255, 255))
    c.vline(x + w // 2, y, h, (255, 255, 255), 1)
    for nx in range(x + 24, x + w - 16, 12):
        c.vline(nx, y + 12, 32, (220, 220, 220), 1)
    # ball: white with a shaded lower-right side
    cx, cy = x + w // 2, y + h // 2 + 2
    c.circle(cx, cy, 18, (255, 255, 255))
    c.fill_polygon([(cx + 4, cy - 16), (cx + 16, cy - 6),
                    (cx + 18, cy + 10), (cx + 8, cy + 18),
                    (cx + 2, cy + 2)], (215, 215, 215))
    c.fill_polygon([(cx, cy - 7), (cx + 7, cy - 2), (cx + 4, cy + 6),
                    (cx - 4, cy + 6), (cx - 7, cy - 2)], (17, 24, 39))
    c.hline(cx - 18, cy - 12, 9, (17, 24, 39), 2)
    c.hline(cx + 9, cy - 12, 9, (17, 24, 39), 2)
    c.hline(cx - 18, cy + 10, 9, (17, 24, 39), 2)
    c.hline(cx + 9, cy + 10, 9, (17, 24, 39), 2)
    # crisp ball outline and a contact shadow under it
    _ring(c, cx, cy, 18, (200, 200, 200))
    c.rect(cx - 16, cy + 18, 32, 2, (10, 110, 55))


def scene_rocket_car(c, x, y, w, h):
    # SpaceX and Tesla near a $3.4tn merger: a rocket on its pad
    # beside a car, under a night sky. Rocket centre, car low-left
    # so the number badge (top-left), tag (top-right) and
    # credibility chip (bottom-right) stay clear.
    # night sky, stars
    _vgrad(c, x, y, w, h, (12, 24, 56), (58, 92, 150))
    _speckle(c, x, y, w, h, (255, 255, 255), 3, 21)
    cx = x + w // 2
    # rocket: red nose, white body, dark window, fins, flame
    c.fill_polygon([(cx - 8, y + 10), (cx + 8, y + 10), (cx, y + 2)],
                   (220, 38, 38))
    c.rect(cx - 8, y + 10, 16, 32, (245, 245, 245))
    c.rect(cx + 5, y + 10, 3, 32, (200, 200, 200))
    c.circle(cx, y + 22, 3, (30, 41, 59))
    c.fill_polygon([(cx - 8, y + 38), (cx - 17, y + 50), (cx - 8, y + 44)],
                   (200, 200, 200))
    c.fill_polygon([(cx + 8, y + 38), (cx + 17, y + 50), (cx + 8, y + 44)],
                   (200, 200, 200))
    _glow(c, cx, y + 52, 9, (255, 150, 60), 70)
    c.fill_polygon([(cx - 5, y + 44), (cx + 5, y + 44), (cx, y + 58)],
                   (255, 200, 80))
    c.fill_polygon([(cx - 3, y + 44), (cx + 3, y + 44), (cx, y + 54)],
                   (255, 240, 180))
    # launch pad and ground line
    c.rect(cx - 22, y + h - 8, 44, 4, (70, 70, 70))
    c.rect(x, y + h - 4, w, 4, (40, 40, 50))
    # car, low-left: red body, cabin, windows, wheels
    c.fill_polygon([(x + 18, y + h - 22), (x + 24, y + h - 30),
                    (x + 44, y + h - 30), (x + 52, y + h - 22)],
                   (160, 22, 32))
    c.rect(x + 8, y + h - 22, 56, 10, (200, 30, 40))
    c.rect(x + 8, y + h - 22, 56, 2, (255, 90, 90))
    c.rect(x + 26, y + h - 29, 8, 6, (180, 220, 240))
    c.rect(x + 36, y + h - 29, 8, 6, (180, 220, 240))
    c.circle(x + 20, y + h - 11, 5, (20, 20, 20))
    c.circle(x + 54, y + h - 11, 5, (20, 20, 20))
    c.circle(x + 20, y + h - 11, 2, (200, 200, 200))
    c.circle(x + 54, y + h - 11, 2, (200, 200, 200))
    # crisp rocket outline and panel line, car contact shadow
    # and headlight glow
    _line(c, cx - 8, y + 10, cx - 8, y + 42, (120, 120, 120))
    _line(c, cx + 8, y + 10, cx + 8, y + 42, (120, 120, 120))
    c.hline(cx - 8, y + 30, 16, (180, 180, 180), 1)
    _outline_polygon(c, [(cx - 8, y + 10), (cx + 8, y + 10), (cx, y + 2)],
                     (120, 20, 20))
    c.rect(x + 8, y + h - 7, 56, 2, (60, 10, 12))
    _glow(c, x + 62, y + h - 18, 5, (255, 240, 180), 60)


def scene_flags(c, x, y, w, h):
    # Cabal names its 2027 ticket in Guatemala City: a podium with
    # a microphone between two flags. Flags sit in the middle band
    # (y+26..y+42) so the number badge, tag and credibility chip
    # in the corners stay clear.
    # pale sky, soft light behind the podium
    _vgrad(c, x, y, w, h, (200, 225, 245), (235, 242, 250))
    _glow(c, x + w // 2, y + 40, 26, (255, 255, 255), 40)
    # left flag: Guatemala, blue-white-blue vertical stripes
    c.rect(x + 38, y + 26, 2, 20, (60, 60, 60))
    c.rect(x + 40, y + 26, 10, 16, (73, 109, 184))
    c.rect(x + 50, y + 26, 10, 16, (255, 255, 255))
    c.rect(x + 60, y + 26, 10, 16, (73, 109, 184))
    # right flag: white party banner with a blue stripe
    c.rect(x + w - 40, y + 26, 2, 20, (60, 60, 60))
    c.rect(x + w - 70, y + 26, 28, 16, (255, 255, 255))
    c.rect(x + w - 70, y + 32, 28, 4, (37, 99, 235))
    # podium with a lit top edge, microphone above it
    cx = x + w // 2
    c.rect(cx - 1, y + 32, 2, 10, (60, 60, 60))
    c.circle(cx, y + 30, 4, (40, 40, 40))
    c.circle(cx - 1, y + 29, 1, (150, 150, 150))
    c.rect(cx - 22, y + 42, 44, 16, (90, 60, 30))
    c.rect(cx - 22, y + 42, 44, 3, (140, 95, 50))
    # ground strip
    c.rect(x, y + h - 6, w, 6, (110, 130, 110))
    # pole finials, flag outlines, podium emblem and side edges,
    # confetti clear of the badge, tag and chip
    c.circle(x + 39, y + 25, 2, (220, 200, 120))
    c.circle(x + w - 39, y + 25, 2, (220, 200, 120))
    _outline_polygon(c, [(x + 40, y + 26), (x + 70, y + 26),
                         (x + 70, y + 42), (x + 40, y + 42)],
                     (50, 80, 140))
    _outline_polygon(c, [(x + w - 70, y + 26), (x + w - 42, y + 26),
                         (x + w - 42, y + 42), (x + w - 70, y + 42)],
                     (90, 90, 90))
    c.circle(cx, y + 50, 5, (255, 255, 255))
    c.circle(cx, y + 50, 2, (37, 99, 235))
    _line(c, cx - 22, y + 42, cx - 22, y + 58, (60, 40, 20))
    _line(c, cx + 21, y + 42, cx + 21, y + 58, (60, 40, 20))
    for px, py, col in ((x + 50, y + 10, (220, 38, 38)),
                        (x + 70, y + 14, (37, 99, 235)),
                        (x + 90, y + 8, (234, 179, 8)),
                        (x + 30, y + 52, (22, 163, 74)),
                        (x + 52, y + 56, (220, 38, 38))):
        c.circle(px, py, 1, col)


SCENES = {
    "me1": scene_ship, "eu1": scene_ballot, "me2": scene_troops,
    "me3": scene_parliament, "uk1": scene_drone, "uk2": scene_pylon,
    "us1": scene_rocket_car, "me6": scene_bank, "ap1": scene_tower,
    "sa1": scene_rally, "af1": scene_vial, "la1": scene_flags,
    "sp1": scene_ball,
}
# scene_school and scene_flood stay defined but are unused in v11:
# their stories (Afghan school blast, Ecuador floods) are dated
# 28 / 26-27 Nov, so they were replaced; the scenes are kept for
# future editions.

# ------------------------------------------------------------------ layout

def draw_card(c, fonts, story, x, y, w, h, num, region_color, hero=False,
              lead=False):
    serif_b, sans, sans_b = fonts
    # scene: every row-1 card gets the same 72 px scene (v18: the
    # hero's 86 px scene pushed its region/headline/summary 14-26 px
    # below its neighbours, so the row read as staggered). The hero
    # stays dominant by width (394 px, two grid columns) and its
    # 22 pt headline; row-2/3 cards keep 64 px. Equal scene heights
    # mean the region line and headline top start at the same offset
    # in every card of a row.
    scene_h = 72 if (hero or lead) else 64
    SCENES[story["id"]](c, x, y, w, scene_h)
    # number badge
    bx, by = x + 6, y + 6
    c.circle(bx + 10, by + 10, 11, NAVY)
    label = str(num)
    tw = sans_b.text_width(label, 13)
    c.draw_text(sans_b, 13, bx + 11 - tw / 2, by + 15, label, (255, 255, 255))
    # tag
    tag = story.get("tag", "")
    if tag:
        tw = sans_b.text_width(tag, 10)
        c.rect(x + w - tw - 12, y + 4, tw + 8, 15, RED)
        c.draw_text(sans_b, 10, x + w - tw - 8, y + 15, tag, (255, 255, 255))
    # credibility badge: small chip at the bottom-right of the scene
    cred = story.get("credibility", "")
    cred_col = {"OFFICIAL": (22, 163, 74),
                "REPORTED": (217, 119, 6),
                "CLAIM": (220, 38, 38)}.get(cred)
    if cred_col:
        bw = sans_b.text_width(cred, 9) + 10
        c.rect(x + w - bw - 4, y + scene_h - 17, bw, 13, cred_col)
        c.draw_text(sans_b, 9, x + w - bw + 1, y + scene_h - 6, cred,
                    (255, 255, 255))
    # region + source on one strict line
    ry = y + scene_h + 14
    c.draw_text(sans_b, 10, x + 2, ry, story["region"].upper(), region_color)
    src = story["source"].upper()
    sw = sans_b.text_width(src, 10)
    c.draw_text(sans_b, 10, x + w - sw - 2, ry, src, GREY)
    # headline box: top at scene + 20, 20 px per line. Headlines are
    # capped at 2 lines and the summary always gets its lines, so
    # no sentence is ever cut short by a 3-line headline.
    # The hero lead gets a larger headline (17 -> 22 pt, leading 25)
    # so it reads as the front page's focal point. Row-1 secondary
    # cards are narrower (193 px) than the v13 row-1 cards, so their
    # headlines step down to 15 pt (leading 19) and their summaries
    # may use 3 lines -- measured: every headline and summary still
    # fits with zero truncation.
    hsize = 22 if hero else (15 if lead else 17)
    hlead = 25 if hero else (19 if lead else 20)
    htop = y + scene_h + 20
    hlines = fit_lines(serif_b, hsize, story["headline"], w - 4, 2)
    draw_lines(c, serif_b, hsize, x + 2, htop + hsize, hlines, INK, hlead)
    # summary box: below headline, 13 px per line. Row-1 secondary
    # cards get 3 lines (their summaries are the longest); every
    # other card keeps 2. fit_lines trims any overflow to a complete
    # clause + ellipsis -- the checker asserts no ellipsis anywhere.
    # The summary top is pinned to a fixed 2-line headline box
    # (v18): every headline here is 2 lines, so this is identical
    # to following the actual headline -- but the offset no longer
    # depends on the headline's line count, so summaries in a row
    # always start at the same offset for cards of the same kind.
    # (The hero's summary still sits 12 px below the leads': its
    # 22 pt headline uses 25 px leading against their 19 px. That
    # is typography, not layout -- pinning all three to one offset
    # would leave a 16 px dead gap under the lead headlines.)
    stop = htop + 2 * hlead + 2
    slines = fit_lines(sans, 11, story["summary"], w - 4, 3 if lead else 2)
    draw_lines(c, sans, 11, x + 2, stop + 11, slines, (60, 60, 60), 13)
    # why it matters: fixed strip at the bottom of the card. The
    # text is a darker grey than v13 (90 -> 70) so it stays readable
    # at thumbnail scale; the red bar keeps the label distinct.
    # Hierarchy is preserved: headline INK, summary (60), WHY (70).
    why = story.get("why", "")
    if why:
        c.rect(x + 2, y + h - 13, 3, 10, RED)
        wl = fit_trunc(sans, 9, "WHY IT MATTERS  " + why, w - 10)
        c.draw_text(sans, 9, x + 8, y + h - 4, wl, (70, 70, 70))


def draw_numbers(c, fonts, numbers, x, y, w, h):
    serif_b, sans, sans_b = fonts
    # Deeper ink than the timeline/footer navy: the metrics strip
    # reads as the masthead's companion block.
    # v18: the sidebar is 196 px wide (one grid column, aligned
    # with the card grid) instead of 213. The two longest labels
    # ("Drones downed, Russia says" needs 178.7 px, "SpaceX-Tesla
    # merger value" needs 183.1 px) only fit untruncated with the
    # tighter insets here -- value inset 10 -> 6, label gap 16 -> 4,
    # trunc allowance 28 -> 12. Measured: every label fits, none
    # is truncated; the longest ends 2.9 px from the sidebar edge.
    c.rect(x, y, w, h, DEEP)
    c.draw_text(sans_b, 12, x + 6, y + 18, "THE DAY IN NUMBERS", (250, 204, 21))
    yy = y + 26
    # Row spacing stretches with the box so the six figures fill a
    # taller strip instead of leaving a blank foot (25 at h=176).
    step = max(25, (h - 50) // 5)
    for n in numbers:
        vw = serif_b.text_width(n["value"], 16)
        c.draw_text(serif_b, 16, x + 6, yy + 15, n["value"], (255, 255, 255))
        lab = trunc(sans, 9, n["label"], w - vw - 12)
        c.draw_text(sans, 9, x + 6 + vw + 4, yy + 14, lab, (200, 205, 215))
        yy += step
        if n is not numbers[-1]:
            c.hline(x + 6, yy - 2, w - 12, (60, 70, 95), 1)


# Simplified continent outlines on a 0-100 x 0-50 grid.
CONTINENTS = [
    # North America
    [(-168, 66), (-161, 58), (-153, 58), (-145, 60), (-137, 58),
     (-130, 54), (-125, 49), (-124, 42), (-120, 34), (-114, 29),
     (-109, 23), (-105, 20), (-99, 17), (-94, 17), (-90, 14),
     (-86, 12), (-83, 9), (-79, 9), (-81, 13), (-85, 16), (-88, 21),
     (-91, 19), (-96, 19), (-97, 26), (-94, 29), (-89, 30), (-84, 30),
     (-81, 25), (-80, 32), (-76, 35), (-74, 39), (-70, 42), (-67, 45),
     (-64, 44), (-60, 46), (-55, 47), (-59, 50), (-64, 52), (-65, 55),
     (-68, 58), (-72, 61), (-78, 62), (-85, 66), (-92, 66), (-96, 69),
     (-108, 68), (-120, 69), (-135, 69), (-148, 70), (-158, 71),
     (-165, 68)],
    # South America
    [(-79, 9), (-77, 4), (-80, -3), (-81, -6), (-78, -12), (-72, -18),
     (-70, -24), (-70, -30), (-72, -37), (-73, -44), (-74, -50),
     (-70, -54), (-66, -55), (-65, -47), (-62, -41), (-58, -34),
     (-52, -32), (-48, -28), (-41, -23), (-39, -17), (-35, -9),
     (-35, -6), (-40, -3), (-44, -2), (-50, 0), (-53, 4), (-58, 6),
     (-62, 9), (-68, 11), (-72, 12), (-77, 8)],
    # Africa
    [(-17, 15), (-17, 21), (-15, 27), (-10, 31), (-5, 35), (-1, 35),
     (6, 37), (10, 37), (11, 34), (15, 32), (20, 32), (25, 32),
     (30, 31), (32, 31), (34, 28), (37, 22), (39, 18), (41, 12),
     (44, 11), (48, 11), (51, 12), (51, 2), (48, -2), (42, -8),
     (40, -12), (36, -18), (33, -26), (32, -29), (28, -33), (20, -35),
     (17, -32), (15, -27), (12, -18), (13, -12), (12, -6), (9, -1),
     (9, 4), (-8, 4), (-13, 8), (-17, 12)],
    # Europe: simple outline (no self-intersections) covering
    # Iberia, France, the Low Countries, Germany, Scandinavia,
    # Poland, the Balkans and Greece. The old coastline trace
    # left a hole over central Europe, so Paris/Bern/Tirana
    # fell in the sea.
    [(-10, 36), (-9, 38), (-9, 43), (-5, 47), (-3, 50), (0, 52),
     (3, 54), (6, 54), (8, 57), (10, 58), (13, 57), (18, 56),
     (21, 55), (24, 58), (27, 59), (30, 60), (30, 64), (32, 68),
     (30, 70), (25, 71), (19, 69), (13, 66), (9, 63), (5, 60),
     (7, 59), (10, 57), (13, 55), (16, 54), (19, 54), (22, 55),
     (25, 56), (28, 57), (30, 57), (33, 55), (35, 53), (37, 51),
     (39, 49), (40, 47), (38, 46), (35, 45), (32, 44), (29, 44),
     (26, 43), (23, 42), (21, 42), (19, 40), (21, 38), (23, 38),
     (26, 37), (29, 37), (28, 39), (26, 40), (23, 40), (21, 40),
     (18, 41), (16, 43), (14, 44), (12, 44), (8, 44), (6, 43),
     (3, 43), (3, 41), (0, 39), (-2, 37), (-6, 36), (-9, 37)],
    # New Zealand (two islands, coarse) and the Greater Antilles
    # (one thin sliver): both were missing, so Wellington and
    # San Juan had no land under them.
    [(173, -35), (176, -37), (178, -38), (176, -40), (175, -41.5),
     (173, -40), (172, -37)],
    [(167, -45), (169, -43), (172, -41), (174, -42), (171, -44),
     (168, -46)],
    [(-85, 23), (-65, 19), (-65, 18), (-85, 22)],
    # Asia: Arctic coast, Pacific coast, SE Asia, India, Pakistan,
    # Iran's Gulf coast, around Arabia, Red Sea, Levant, Turkey.
    [(30, 70), (40, 68), (50, 69), (60, 70), (70, 72), (80, 73),
     (90, 75), (100, 77), (110, 74), (120, 73), (130, 72), (140, 72),
     (150, 70), (160, 69), (170, 66), (178, 65), (170, 60), (162, 58),
     (158, 52), (150, 59), (142, 54), (142, 50), (140, 45), (135, 43),
     (130, 42), (127, 40), (126, 38), (122, 38), (120, 32), (122, 28),
     (118, 25), (110, 20), (109, 18), (105, 10), (103, 8), (100, 8),
     (98, 10), (94, 16), (92, 21), (89, 22), (86, 20), (80, 16),
     (77, 8), (75, 10), (72, 20), (70, 23), (66, 25), (61, 25),
     (57, 27), (56, 27), (54, 28), (51, 29), (49, 30), (48, 30),
     (48, 29), (50, 26), (51, 25), (54, 24), (55, 26), (57, 26),
     (59, 23), (58, 20), (55, 17), (52, 15), (48, 14), (45, 13),
     (43, 12), (42, 15), (40, 18), (39, 21), (38, 24), (35, 28),
     (34, 29), (34, 31), (35, 34), (36, 36), (30, 36)],
    # Great Britain (island)
    [(-5.7, 50.1), (-3.5, 50.6), (-1.5, 50.8), (0.0, 51.2),
     (1.4, 51.1), (1.0, 52.5), (0.5, 53.5), (0.0, 54.5), (-1.0, 55.5),
     (-2.0, 56.5), (-3.0, 57.5), (-4.0, 58.3), (-5.0, 58.0),
     (-6.0, 57.0), (-5.5, 56.0), (-5.0, 55.0), (-4.5, 54.0),
     (-3.5, 53.5), (-4.0, 52.5), (-5.0, 52.0), (-5.5, 51.0)],
    # Luzon (Philippines) and the Korean peninsula: both were
    # missing, so Manila and Seoul had no land under them.
    [(119.9, 18.8), (121.8, 18.6), (122.3, 16.8), (121.8, 14.8),
     (121.0, 13.7), (120.2, 13.9), (119.8, 15.5), (119.7, 17.2)],
    [(126.0, 41.0), (128.0, 40.0), (129.5, 38.5), (129.0, 36.5),
     (127.5, 35.0), (126.5, 34.5), (126.0, 36.0), (124.5, 37.5),
     (125.0, 39.5)],
    # Taiwan (island, drawn as a thin sliver)
    [(120.2, 25.3), (121.0, 25.3), (122.1, 24.8), (122.0, 23.5),
     (121.1, 22.6), (120.2, 22.6), (120.1, 23.5)],
    # Australia
    [(114, -22), (114, -30), (115, -35), (118, -35), (124, -33),
     (129, -32), (132, -32), (135, -35), (138, -35), (140, -38),
     (145, -38), (150, -37), (153, -32), (153, -27), (151, -24),
     (146, -19), (142, -15), (142, -11), (137, -12), (135, -15),
     (132, -12), (130, -13), (126, -14), (122, -17), (118, -20)],
]

# (lon, lat) of the 13 featured stories, in featured order.
# Moscow and Riyadh are nudged ~2 deg so the numbered
# circles (r=5) do not overlap their neighbours.
DOTS = [
    # Hormuz, Madrid, Riyadh, Tel Aviv, Moscow, Kyiv,
    # Austin, Tehran, Taipei, Gopalganj, Goma, Guatemala City, Liverpool
    (57.2, 27.2), (-3.7, 40.4), (44.0, 22.0), (34.8, 32.1),
    (41.5, 58.0), (30.5, 50.5), (-97.7, 30.3), (51.4, 35.7),
    (121.6, 25.0), (89.8, 23.0), (29.2, -1.7), (-90.5, 14.6),
    (-3.0, 53.4),
]

# (lon, lat) of the 28 also-on stories, in rest order (items 14-41).
# Approximate city/region of each story.
ALSO_ON_DOTS = [
    # Ras Tanura, Gaza, Kyiv, Ramgarh, Zaporizhzhia, Washington DC,
    # Minneapolis, Mexico City, Washington DC, London, Bern, Tirana,
    # (Ras Tanura nudged ~0.7 deg inland: the coarse Gulf coast
    # outline leaves the town itself in the sea.)
    (49.3, 26.9), (34.5, 31.5), (30.5, 50.5), (85.5, 23.6),
    (35.2, 47.85), (-77.0, 38.9), (-93.3, 45.0), (-99.1, 19.4),
    (-77.0, 38.9), (-0.1, 51.5), (7.4, 46.95), (19.8, 41.3),
    # Paris, Manila, Mrauk-U, Melbourne, Pyongyang, Dhaka,
    # Gaza, Mogadishu, Wellington, Sydney, San Juan, Mexico City,
    # (la3's Mexico City dot is nudged ~6 deg W of us5's, so the
    # two stories at one city read as two dots 4.5 px apart.)
    (2.35, 48.85), (121.0, 14.6), (93.2, 20.6), (145.0, -37.8),
    (125.75, 39.03), (90.4, 23.8), (34.5, 31.5), (45.35, 2.05),
    (174.8, -41.3), (151.2, -33.9), (-66.1, 18.47), (-105.24, 21.67),
    # London, London, Seoul, Hormuz
    # (Three stories share London: eu2 stays at the true spot
    # (hidden under Liverpool's pin), sp2 is nudged ~5 deg E and
    # sp3 ~5 deg S, so the two extra dots sit 4.5-5 px from the
    # true spot and 5 px apart -- both still on land.)
    (5.08, 49.44), (-0.73, 46.11), (127.0, 37.5), (57.2, 27.2),
]

DOT_SLATE = (70, 85, 110)

# De-cluttered labels for the Europe / Middle East cluster: the 8
# featured pins there sit within ~45x35 px, so their numbers are
# unreadable inside the circles. DOT positions stay at their true
# verified locations; only the number LABELS move out to small red
# chips around the cluster, joined by 1 px orthogonal leader lines.
# Chips are (chip_x, chip_y, chip_w); leaders are axis-aligned
# segments (x0, y0, x1, y1) from the chip edge to the dot edge.
# Coordinates are absolute page pixels (map at x=764, y=734).
CLUSTER_LABELS = {
    13: (854, 780, 15, [(881, 786, 869, 786)]),
    2: (854, 797, 12, [(881, 802, 866, 802)]),
    5: (910, 761, 12, [(916, 778, 916, 772)]),
    6: (883, 763, 12, [(909, 785, 889, 774)]),
    8: (942, 788, 12, [(928, 800, 942, 793)]),
    4: (882, 820, 12, [(909, 810, 894, 820)]),
    1: (946, 824, 12, [(930, 815, 946, 824)]),
    3: (930, 832, 12, [(922, 819, 930, 832)]),
}


def draw_map(c, fonts, x, y, w, h):
    serif_b, sans, sans_b = fonts
    # v18: title baseline 746, the same as the ALSO ON header
    # baseline (both 12 pt, both at y + 12) -- before, the map
    # title sat 2 px lower than the list header beside it.
    c.draw_text(sans_b, 12, x, y + 12, "WHERE IT HAPPENED", NAVY)
    mx, my, mw, mh = x, y + 20, w, h - 44
    c.rect(mx, my, mw, mh, (226, 232, 240))
    for poly in CONTINENTS:
        pts = [(mx + (lon + 180) / 360.0 * mw,
                my + (90 - lat) / 180.0 * mh) for (lon, lat) in poly]
        c.fill_polygon(pts, (148, 163, 184))
    # sharper coastlines: a darker 1px stroke on every polygon
    for poly in CONTINENTS:
        pts = [(mx + (lon + 180) / 360.0 * mw,
                my + (90 - lat) / 180.0 * mh) for (lon, lat) in poly]
        _outline_polygon(c, pts, (105, 122, 145))
    # soft lat/lon grid, every 30 degrees, faint over land and sea
    # alike so the eye can place every pin at a glance
    for lon in range(-150, 151, 30):
        gx = mx + (lon + 180) / 360.0 * mw
        c.vline(int(gx), my, mh, (203, 211, 222), 1)
    for lat in (-60, -30, 0, 30, 60):
        gy = my + (90 - lat) / 180.0 * mh
        c.hline(mx, int(gy), mw, (203, 211, 222), 1)
    # featured halos first: the soft red glow is the bottom layer, so
    # an also-on dot near a featured pin (Manila #27 under Taipei's
    # halo) is not tinted by it.
    for i, (lon, lat) in enumerate(DOTS):
        dx = mx + (lon + 180) / 360.0 * mw
        dy = my + (90 - lat) / 180.0 * mh
        num = i + 1
        if num in CLUSTER_LABELS:
            _glow(c, int(dx), int(dy), 7, (220, 38, 38), 30)
        else:
            _glow(c, int(dx), int(dy), 11, (220, 38, 38), 40)
    # also-on stories: small slate dots, on top of the halos (so
    # Manila #27 renders pure slate) but under the red pin circles
    # (so a dot sharing a featured pin's spot, e.g. Kyiv, stays
    # hidden under the pin instead of punching a hole in it).
    for (lon, lat) in ALSO_ON_DOTS:
        dx = mx + (lon + 180) / 360.0 * mw
        dy = my + (90 - lat) / 180.0 * mh
        c.circle(int(dx), int(dy), 2, DOT_SLATE)
    # featured stories: numbered red circles on top, each with a
    # crisp white ring so the number reads.
    # Cluster pins (Europe / Middle East) get a smaller dot, and
    # their numbers move out to labelled chips (CLUSTER_LABELS) so
    # no two numbers ever overlap.
    for i, (lon, lat) in enumerate(DOTS):
        dx = mx + (lon + 180) / 360.0 * mw
        dy = my + (90 - lat) / 180.0 * mh
        num = i + 1
        if num in CLUSTER_LABELS:
            c.circle(int(dx), int(dy), 5, RED)
            _ring(c, int(dx), int(dy), 5, (255, 255, 255))
        else:
            c.circle(int(dx), int(dy), 6, RED)
            _ring(c, int(dx), int(dy), 6, (255, 255, 255))
            ns = 8 if num < 10 else 7
            tw = sans_b.text_width(str(num), ns)
            c.draw_text(sans_b, ns, int(dx) - tw / 2, int(dy) + 4,
                        str(num), (255, 255, 255))
    # leader lines first, then the number chips on top (white border,
    # red face, white number) so every cluster number reads cleanly.
    # Each leader is one short direct line from its dot's edge to its
    # chip's edge (Bresenham, so diagonals are as crisp as the
    # axis-aligned ones).
    for num, (cx, cy, cw, segs) in CLUSTER_LABELS.items():
        for (x0, y0, x1, y1) in segs:
            _line(c, x0, y0, x1, y1, RED)
    for num, (cx, cy, cw, segs) in CLUSTER_LABELS.items():
        c.rect(cx - 1, cy - 1, cw + 2, 13, (255, 255, 255))
        c.rect(cx, cy, cw, 11, RED)
        ns = 8 if num < 10 else 7
        tw = sans_b.text_width(str(num), ns)
        c.draw_text(sans_b, ns, cx + (cw - tw) / 2, cy + 9,
                    str(num), (255, 255, 255))
    c.draw_text(sans_b, 10, x, y + h - 8,
                "numbered: pictured \u00b7 dot: also on Sun",
                GREY)


def main():
    data = load_json("stories.json")
    regions = load_json("regions.json")["regions"]
    region_color = {r["name"]: tuple(r["color"]) for r in regions}
    counts = {}
    for s in data["stories"]:
        counts[s["region"]] = counts.get(s["region"], 0) + 1
    by_id = {s["id"]: s for s in data["stories"]}
    featured = [by_id[i] for i in data["featured"]]
    rest = [s for s in data["stories"] if s["id"] not in set(data["featured"])]

    serif_b = Font(os.path.join(HERE, "fonts", "DejaVuSerif-Bold.ttf"))
    sans = Font(os.path.join(HERE, "fonts", "DejaVuSans.ttf"))
    sans_b = Font(os.path.join(HERE, "fonts", "DejaVuSans-Bold.ttf"))
    fonts = (serif_b, sans, sans_b)

    c = Canvas(1024, 1024, PAPER)
    # top bar
    c.draw_text(sans_b, 10, 12, 14, "THE WORLD ON ONE PAGE", INK)
    right = "41 STORIES  \u00b7  11 REGIONS  \u00b7  13 SCENES  \u00b7  1 MAP"
    rw = sans_b.text_width(right, 10)
    c.draw_text(sans_b, 10, 1024 - 12 - rw, 14, right, INK)
    # masthead: a deep-ink band (deeper than the navy strips) with
    # the date in paper-white, so the nameplate is the first thing
    # the eye lands on at thumbnail scale. The band's own edge
    # replaces the old rule under the top bar.
    c.rect(0, 20, 1024, 84, DEEP)
    title = "Sunday 29 November 2026"
    tw = serif_b.text_width(title, 62)
    c.draw_text(serif_b, 62, (1024 - tw) / 2, 84, title, PAPER)
    c.hline(0, 102, 1024, RED, 2)
    # red subhead: top three headlines
    subs = [featured[0]["headline"], featured[1]["headline"],
            featured[5]["headline"]]
    sub = "  \u00b7  ".join(subs)
    sw = sans_b.text_width(sub, 15)
    if sw > 1000:
        sub = trunc(sans_b, 15, sub, 1000)
        sw = sans_b.text_width(sub, 15)
    c.draw_text(sans_b, 15, (1024 - sw) / 2, 122, sub, RED)
    # region pills (short names so the row fits)
    short = {"Middle East": "MIDDLE EAST", "Ukraine & Russia": "UKRAINE",
             "United States": "USA", "Europe": "EUROPE",
             "Asia-Pacific": "ASIA-PAC", "South Asia": "S. ASIA",
             "Africa": "AFRICA", "Oceania": "OCEANIA",
             "Latin America": "LATAM", "Sport & Culture": "SPORT",
             "Faith & Tech": "TECH"}
    pills = []
    for r in regions:
        n = counts.get(r["name"], 0)
        if n:
            pills.append((short[r["name"]] + " " + str(n), tuple(r["color"])))
    px = 12
    total_w = sum(sans_b.text_width(t, 10) + 12 for (t, _) in pills) + \
        6 * (len(pills) - 1)
    px = (1024 - total_w) // 2
    for (t, col) in pills:
        tw = sans_b.text_width(t, 10)
        c.rect(px, 132, tw + 12, 16, col)
        c.draw_text(sans_b, 10, px + 6, 144, t, (255, 255, 255))
        px += tw + 18
    # UTC timeline strip (replaces the old facts strip). The label
    # is 12 pt (v15, was 10) so it reads as the strip's title, like
    # THE DAY IN NUMBERS; 106 px wide, still clear of the first
    # event at x=142, and it fits the 18 px band (cap top ~160).
    c.rect(0, 156, 1024, 18, NAVY)
    c.draw_text(sans_b, 12, 12, 169, "SUNDAY IN UTC", (250, 204, 21))
    tl = sorted(data["timeline"], key=lambda t: t["time"])
    # Lay the events out by content width with a gap between units
    # (never a fixed slot): labels can no longer crowd or touch,
    # and no label is ever truncated. The gap widens to fill the
    # strip when the content allows it, and the row is centred.
    units = []
    for ev in tl:
        tw = sans_b.text_width(ev["time"], 10)
        lw = sans_b.text_width(ev["label"], 10)
        units.append((ev, tw, lw))
    content = sum(tw + 4 + lw for _, tw, lw in units)
    gap = min(30, max(20, (1024 - 12 - 140 - content) // (len(units) - 1)))
    total = content + gap * (len(units) - 1)
    tx = 140 + max(0, (1024 - 12 - 140 - total) // 2)
    for ev, tw, lw in units:
        c.draw_text(sans_b, 10, tx, 169, ev["time"], (255, 255, 255))
        c.draw_text(sans_b, 10, tx + tw + 4, 169, ev["label"], (200, 205, 215))
        tx += tw + 4 + lw + gap
    # row 1 (v18, aligned): the whole page sits on ONE 5-column
    # grid -- columns at 12, 213, 414, 615, 816 (193, 193, 193,
    # 193, 196) with 8 px gutters, outer edges 12 and 1012. Story
    # #1 spans the first two columns exactly (12..406, 394 px) with
    # a 22 pt headline, so it is still unmistakably the lead; #2/#3
    # take columns 3-4 (414, 615) and the metrics sidebar takes
    # column 5 (816..1012, 196 px). Before v18 the hero was 377 px
    # and the sidebar 213 px, so every row-1 seam sat 17 px left of
    # the grid below it and the page read as two stacked grids.
    # (The sidebar's labels fit at 196 px only with the tighter
    # insets in draw_numbers -- measured, no label is truncated.)
    row1_y, row1_h = 180, 190
    draw_card(c, fonts, featured[0], 12, row1_y, 394, row1_h, 1,
              region_color[featured[0]["region"]], hero=True)
    xs1 = [414, 615]
    for i, st in enumerate(featured[1:3]):
        draw_card(c, fonts, st, xs1[i], row1_y, 193, row1_h, i + 2,
                  region_color[st["region"]], lead=True)
    draw_numbers(c, fonts, data["numbers"], 816, row1_y, 196, row1_h)
    # row 2 and row 3: five cards each, shifted down for the taller
    # hero row and shortened 2 px so the bottom sections still fit
    xs5 = [12, 213, 414, 615, 816]
    ws5 = [193, 193, 193, 193, 196]
    for row, y0 in enumerate((378, 556)):
        for i, st in enumerate(featured[3 + row * 5:8 + row * 5]):
            draw_card(c, fonts, st, xs5[i], y0, ws5[i], 170, 4 + row * 5 + i,
                      region_color[st["region"]])
    # also-on list + map
    ay = 734
    c.draw_text(sans_b, 12, 12, ay + 12, "ALSO ON SUNDAY 29 NOVEMBER",
                NAVY)
    cnt = "28 more stories, each with its source"
    cw = sans_b.text_width(cnt, 10)
    c.draw_text(sans_b, 10, 752 - cw, ay + 12, cnt, GREY)
    c.hline(12, ay + 18, 740, INK, 1)
    # source abbreviations, same convention as the winners' short tags
    SRC_ABBR = {"WORLDBRIEFNOW": "WBN", "CRICKETTIMES": "CT",
                "STRAITS TIMES": "ST"}
    cols = [rest[0:10], rest[10:20], rest[20:28]]
    col_x = [12, 262, 512]
    for ci, col in enumerate(cols):
        yy = ay + 28
        for j, st in enumerate(col):
            n = 14 + ci * 10 + j
            num = str(n) + "  "
            nw = sans_b.text_width(num, 10)
            c.draw_text(sans_b, 10, col_x[ci], yy, num, RED)
            src = SRC_ABBR.get(st["source"].upper(),
                               st["source"].upper())
            tag = src
            if st["id"] in ("me4", "ap5"):
                tag += " CLAIM"
            sw = sans_b.text_width(tag, 8)
            # Letter-spacing rule: every other role uses tracking 0
            # (the 0.5/0.6/0.7 overrides were removed: they made small
            # text spacing visibly inconsistent). These small titles
            # are now bold 9pt (regular 9pt stems have no solid core,
            # see the gamma/bold note at the top of the file) and keep
            # a tightened -0.2 tracking so all 28 fit; measure, draw
            # and trunc all use the same -0.2.
            head = trunc(sans_b, 9, st["headline"], 240 - nw - sw - 8, -0.2)
            c.draw_text(sans_b, 9, col_x[ci] + nw, yy, head, INK, -0.2)
            hw = sans_b.text_width(head, 9, -0.2)
            sx = col_x[ci] + nw + hw + 4
            c.draw_text(sans_b, 8, sx, yy, src, (90, 90, 90))
            if st["id"] in ("me4", "ap5"):
                cw2 = sans_b.text_width(src, 8)
                c.draw_text(sans_b, 8, sx + cw2 + 3, yy, "CLAIM", RED)
            yy += 19
    draw_map(c, fonts, 764, ay, 248, 206)
    # footer: date check + legend
    fy = 946
    c.rect(0, fy, 1024, 38, NAVY)
    dc = fit_lines(sans_b, 12, "DATE CHECK  " + data["date_check"], 1000, 2)
    ly = fy + 15
    for ln in dc[:2]:
        c.draw_text(sans_b, 12, 12, ly, ln, (255, 255, 255))
        ly += 15
    c.draw_text(sans_b, 11, 12, 994,
                "HOW SURE:  OFFICIAL  an authority's own word, count or data    "
                "REPORTED  a named outlet    CLAIM  one side's word, "
                "unverified", GREY)
    c.draw_text(sans_b, 11, 12, 1009,
                "Scenes are drawn illustrations, not photographs.",
                GREY)

    out_dir = "/output" if os.path.isdir("/output") else "output"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "entry.png")
    with open(path, "wb") as f:
        f.write(c.png_bytes())
    print("wrote", path)


if __name__ == "__main__":
    main()
