"""Vector font engine + canvas + PNG writer, pure Python stdlib only.

Reads real TrueType fonts (DejaVu Serif Bold / DejaVu Sans / DejaVu Sans
Bold, shipped in fonts/) and rasterises glyphs with 4x supersampling, so
text has smooth anti-aliased edges instead of the blocky bitmap look.

Deterministic: no randomness, no time, no dict-order dependence in any
output path. All arithmetic is fixed; floats are rounded the same way on
every run, and the PNG encoder writes identical bytes for identical input.
"""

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

    def text_width(self, text, size):
        t = self.ttf
        scale = size / t.units_per_em
        w = 0.0
        for ch in text:
            w += t.advance(t.glyph_index(ord(ch))) * scale
        return w

    def glyph(self, ch, size):
        key = (ch, size)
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
        # Mask coordinates: x right from the glyph's left edge, y down from
        # the glyph's top (font y is up, so mask row 0 == max font y).
        import math
        ox = math.floor(min_x)
        oy_top = math.floor(max_y)
        oy_bot = math.floor(min_y)
        w = max(1, math.floor(max_x) - ox + 1)
        h = max(1, oy_top - oy_bot + 1)
        shifted = [(x0 - ox, oy_top - y0, x1 - ox, oy_top - y1)
                   for (x0, y0, x1, y1) in segs]
        big = _fill_mask(shifted, w, h)
        # Downsample SS x SS -> alpha.
        dw = (w + SS - 1) // SS
        dh = (h + SS - 1) // SS
        small = bytearray(dw * dh)
        for yy in range(dh):
            for xx in range(dw):
                total = 0
                count = 0
                for sy in range(SS):
                    by = yy * SS + sy
                    if by >= h:
                        break
                    for sx in range(SS):
                        bx = xx * SS + sx
                        if bx >= w:
                            break
                        total += big[by * w + bx]
                        count += 1
                small[yy * dw + xx] = (total // count) if count else 0
        # ox: mask left edge in px relative to the pen; oy: mask top edge in
        # px above the baseline.
        gm = GlyphMask(small, dw, dh, ox // SS, oy_top // SS, adv)
        self._mask_cache[key] = gm
        return gm


# ------------------------------------------------------------------ canvas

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

    def draw_text(self, font, size, x, y, text, color):
        """Draw text with the baseline at y (y grows downward)."""
        cx = float(x)
        for ch in text:
            gm = font.glyph(ch, size)
            if gm.w and gm.h:
                top = int(y) - gm.oy
                left = int(cx) + gm.ox
                for my in range(gm.h):
                    for mx in range(gm.w):
                        a = gm.mask[my * gm.w + mx]
                        if a:
                            self.blend_pixel(left + mx, top + my, color, a)
            cx += gm.advance
        return cx

    def text_width(self, font, size, text):
        return font.text_width(text, size)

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


def wrap(font, size, text, width):
    """Greedy word wrap; returns a list of lines that fit in width px."""
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if font.text_width(trial, size) <= width or not cur:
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


def trunc(font, size, text, width):
    if font.text_width(text, size) <= width:
        return text
    while text and font.text_width(text + "...", size) > width:
        text = text[:-1]
    return text + "..."


# ------------------------------------------------------------------- scenes

def scene_ship(c, x, y, w, h):
    c.rect(x, y, w, h, (186, 214, 232))
    c.rect(x, y + h - 22, w, 22, (58, 110, 150))
    c.rect(x, y + h - 26, w, 4, (40, 90, 130))
    # hull
    c.fill_polygon([(x + 8, y + h - 34), (x + w - 8, y + h - 34),
                    (x + w - 22, y + h - 18), (x + 22, y + h - 18)],
                   (30, 41, 59))
    # containers
    cols = [(220, 38, 38), (234, 88, 12), (37, 99, 235), (22, 163, 74),
            (234, 179, 8)]
    cw = (w - 40) // 5
    for i, col in enumerate(cols):
        c.rect(x + 20 + i * cw, y + h - 52, cw - 2, 18, col)
    # bridge + smoke
    c.rect(x + w - 30, y + h - 64, 12, 12, (245, 245, 245))
    c.circle(x + 26, y + 16, 7, (120, 120, 120))
    c.circle(x + 36, y + 10, 9, (140, 140, 140))
    c.circle(x + 48, y + 16, 6, (120, 120, 120))


def scene_ballot(c, x, y, w, h):
    c.rect(x, y, w, h, (226, 232, 240))
    # ballot box: trapezoid with a slot, paper slip sticking out
    c.fill_polygon([(x + 22, y + 30), (x + w - 22, y + 30),
                    (x + w - 30, y + h - 12), (x + 30, y + h - 12)],
                   (37, 99, 235))
    c.rect(x + w // 2 - 18, y + 26, 36, 5, (20, 40, 80))
    c.fill_polygon([(x + w // 2 - 12, y + 26), (x + w // 2 + 2, y + 26),
                    (x + w // 2 + 10, y + 6), (x + w // 2 - 4, y + 6)],
                   (255, 255, 255))
    c.hline(x + w // 2 - 8, y + 12, 12, (37, 99, 235), 2)
    c.hline(x + w // 2 - 8, y + 17, 12, (37, 99, 235), 2)
    # green tick on the box front
    c.fill_polygon([(x + w // 2 - 14, y + 44), (x + w // 2 - 4, y + 56),
                    (x + w // 2 + 16, y + 34), (x + w // 2 + 11, y + 32),
                    (x + w // 2 - 4, y + 48), (x + w // 2 - 10, y + 40)],
                   (22, 163, 74))


def scene_troops(c, x, y, w, h):
    c.rect(x, y, w, h, (232, 220, 190))
    c.rect(x, y + h - 18, w, 18, (180, 150, 100))
    # flag
    c.rect(x + 14, y + 10, 4, 44, (90, 90, 90))
    c.rect(x + 18, y + 10, 34, 20, (22, 163, 74))
    c.circle(x + 35, y + 20, 5, (255, 255, 255))
    # three figures
    for i, fx in enumerate((w - 78, w - 52, w - 26)):
        c.circle(x + fx, y + 24, 6, (30, 41, 59))
        c.rect(x + fx - 5, y + 31, 10, 18, (30, 41, 59))
        c.rect(x + fx - 5, y + 49, 4, 11, (30, 41, 59))
        c.rect(x + fx + 1, y + 49, 4, 11, (30, 41, 59))


def scene_parliament(c, x, y, w, h):
    c.rect(x, y, w, h, (226, 232, 240))
    c.rect(x + 10, y + h - 26, w - 20, 6, (120, 113, 108))
    for i in range(4):
        cx = x + 24 + i * ((w - 48) // 3)
        c.rect(cx, y + 22, 8, h - 48, (180, 170, 155))
    c.rect(x + 14, y + 16, w - 28, 6, (120, 113, 108))
    c.fill_polygon([(x + w // 2 - 26, y + 16), (x + w // 2 + 26, y + 16),
                    (x + w // 2, y + 2)], (163, 22, 33))


def scene_drone(c, x, y, w, h):
    c.rect(x, y, w, h, (30, 41, 59))
    cx, cy = x + w // 2, y + h // 2
    c.rect(cx - 16, cy - 6, 32, 12, (148, 163, 184))
    c.circle(cx, cy, 5, (220, 38, 38))
    for dx, dy in ((-26, -14), (26, -14), (-26, 14), (26, 14)):
        c.hline(cx + dx - 10, cy + dy, 20, (148, 163, 184), 2)
        c.circle(cx + dx, cy + dy, 4, (226, 232, 240))
    c.circle(x + 16, y + 12, 3, (250, 204, 21))
    c.circle(x + w - 20, y + 18, 3, (250, 204, 21))


def scene_pylon(c, x, y, w, h):
    c.rect(x, y, w, h, (254, 243, 199))
    cx = x + w // 2 - 26
    # A-frame tower in thin strokes: two legs, two crossbars, two arms
    c.fill_polygon([(cx - 2, y + 12), (cx + 2, y + 12),
                    (cx + 6, y + h - 6), (cx + 2, y + h - 6)], (90, 90, 90))
    c.fill_polygon([(cx - 2, y + 12), (cx + 2, y + 12),
                    (cx - 2, y + h - 6), (cx - 6, y + h - 6)], (90, 90, 90))
    c.hline(cx - 14, y + 18, 28, (90, 90, 90), 2)
    c.hline(cx - 10, y + 28, 20, (90, 90, 90), 2)
    c.hline(cx - 18, y + 12, 36, (90, 90, 90), 2)
    # lightning bolt
    bx = x + w - 44
    c.fill_polygon([(bx + 14, y + 8), (bx + 2, y + 34), (bx + 10, y + 34),
                    (bx, y + 56), (bx + 20, y + 26), (bx + 12, y + 26),
                    (bx + 22, y + 8)], (234, 179, 8))


def scene_rally(c, x, y, w, h):
    c.rect(x, y, w, h, (163, 22, 33))
    c.rect(x + 10, y + h - 30, w - 20, 8, (90, 20, 25))
    c.rect(x + w // 2 - 3, y + 14, 6, 26, (245, 245, 245))
    c.circle(x + w // 2, y + 12, 6, (245, 245, 245))
    for i in range(7):
        fx = x + 14 + i * ((w - 28) // 6)
        c.circle(fx, y + h - 14, 5, (250, 247, 239))
    c.rect(x + 12, y + 8, 22, 14, (37, 99, 235))
    c.rect(x + w - 34, y + 8, 22, 14, (255, 255, 255))


def scene_bank(c, x, y, w, h):
    c.rect(x, y, w, h, (226, 232, 240))
    c.fill_polygon([(x + 10, y + 22), (x + w - 10, y + 22),
                    (x + w // 2, y + 6)], (100, 100, 105))
    c.rect(x + 12, y + 22, w - 24, 4, (60, 60, 60))
    for i in range(4):
        cx = x + 20 + i * ((w - 40) // 3)
        c.rect(cx, y + 26, 7, h - 44, (180, 170, 155))
    c.rect(x + 12, y + h - 18, w - 24, 4, (60, 60, 60))
    c.rect(x + w // 2 - 16, y + h - 34, 32, 10, (220, 38, 38))


def scene_tower(c, x, y, w, h):
    c.rect(x, y, w, h, (186, 214, 232))
    cx = x + w // 2
    # tapered tower with setbacks, like Taipei 101
    for i, tw in enumerate((40, 34, 28, 22)):
        c.rect(cx - tw // 2, y + 14 + i * 12, tw, 10, (30, 41, 59))
        c.rect(cx - tw // 2, y + 14 + i * 12, tw, 2, (70, 90, 110))
    c.rect(cx - 2, y + 4, 4, 10, (30, 41, 59))
    c.rect(x + 10, y + h - 12, w - 20, 4, (90, 90, 90))
    c.circle(x + 16, y + 16, 6, (250, 204, 21))
    c.circle(x + w - 18, y + 22, 4, (255, 255, 255))


def scene_school(c, x, y, w, h):
    c.rect(x, y, w, h, (254, 243, 199))
    c.rect(x + 14, y + 24, w - 28, h - 40, (220, 180, 130))
    c.fill_polygon([(x + 8, y + 24), (x + w - 8, y + 24),
                    (x + w // 2, y + 8)], (163, 22, 33))
    c.rect(x + w // 2 - 8, y + h - 30, 16, 14, (90, 60, 30))
    c.rect(x + 22, y + 34, 14, 12, (186, 214, 232))
    c.rect(x + w - 36, y + 34, 14, 12, (186, 214, 232))
    c.hline(x + 22, y + 40, 14, (163, 22, 33), 2)
    c.hline(x + w - 36, y + 40, 14, (163, 22, 33), 2)


def scene_vial(c, x, y, w, h):
    c.rect(x, y, w, h, (220, 252, 231))
    cx = x + w // 2 - 18
    c.rect(cx - 12, y + 12, 24, 36, (22, 163, 74))
    c.rect(cx - 8, y + 6, 16, 6, (60, 60, 60))
    c.rect(cx - 12, y + 28, 24, 8, (255, 255, 255))
    # syringe, horizontal at the bottom right
    c.rect(cx + 22, y + 44, 26, 7, (148, 163, 184))
    c.rect(cx + 48, y + 46, 10, 3, (100, 100, 100))
    c.rect(cx + 16, y + 42, 6, 11, (30, 41, 59))
    c.rect(cx + 22, y + 44, 8, 7, (22, 163, 74))


def scene_flood(c, x, y, w, h):
    c.rect(x, y, w, h, (186, 214, 232))
    c.fill_polygon([(x + 16, y + 30), (x + w - 16, y + 30),
                    (x + w // 2, y + 12)], (163, 22, 33))
    c.rect(x + 20, y + 30, w - 40, 22, (220, 180, 130))
    for wy in (y + h - 18, y + h - 10):
        for i in range(4):
            wx = x + 8 + i * ((w - 16) // 4)
            c.hline(wx, wy, (w - 16) // 4 - 6, (58, 110, 150), 3)
    c.hline(x + 16, y + 8, 10, (148, 163, 184), 2)
    c.hline(x + w - 30, y + 14, 10, (148, 163, 184), 2)


def scene_ball(c, x, y, w, h):
    c.rect(x, y, w, h, (22, 163, 74))
    c.rect(x, y + h - 10, w, 10, (255, 255, 255))
    cx, cy = x + w // 2, y + h // 2 - 4
    c.circle(cx, cy, 22, (255, 255, 255))
    c.fill_polygon([(cx, cy - 8), (cx + 8, cy - 3), (cx + 5, cy + 7),
                    (cx - 5, cy + 7), (cx - 8, cy - 3)], (17, 24, 39))
    c.hline(cx - 22, cy - 14, 10, (17, 24, 39), 2)
    c.hline(cx + 12, cy - 14, 10, (17, 24, 39), 2)
    c.hline(cx - 22, cy + 12, 10, (17, 24, 39), 2)
    c.hline(cx + 12, cy + 12, 10, (17, 24, 39), 2)


SCENES = {
    "me1": scene_ship, "eu1": scene_ballot, "me2": scene_troops,
    "me3": scene_parliament, "uk1": scene_drone, "uk2": scene_pylon,
    "us1": scene_rally, "us2": scene_bank, "ap1": scene_tower,
    "sa1": scene_school, "af1": scene_vial, "la1": scene_flood,
    "sp1": scene_ball,
}

TAGS = {
    "me1": "MINES", "eu1": "ELECTION", "me2": "TROOPS", "me3": "UNITY",
    "uk1": "1,246 DOWNED", "uk2": "GRID", "us1": "RALLY", "us2": "CLOSED",
    "ap1": "TAIPEI", "sa1": "10 KILLED", "af1": "VACCINE", "la1": "FLOODS",
    "sp1": "1-1 DRAW",
}

WHY = {
    "me1": "a fifth of world oil",
    "eu1": "Sanchez may fall",
    "me2": "Riyadh's war widens",
    "me3": "deadlock could end",
    "uk1": "past 1,000 a night",
    "uk2": "winter bites",
    "us1": "a new podium voice",
    "us2": "depositors move on",
    "ap1": "KMT's best decade",
    "sa1": "many children hurt",
    "af1": "first mRNA Ebola trial",
    "la1": "two countries hit",
    "sp1": "Liverpool drop points",
}

# ------------------------------------------------------------------ layout

def draw_card(c, fonts, story, x, y, w, h, num, region_color):
    serif_b, sans, sans_b = fonts
    # scene
    scene_h = 64
    SCENES[story["id"]](c, x, y, w, scene_h)
    # number badge
    bx, by = x + 6, y + 6
    c.circle(bx + 10, by + 10, 11, NAVY)
    label = str(num)
    tw = sans_b.text_width(label, 13)
    c.draw_text(sans_b, 13, bx + 11 - tw / 2, by + 15, label, (255, 255, 255))
    # tag
    tag = TAGS.get(story["id"], "")
    if tag:
        tw = sans_b.text_width(tag, 10)
        c.rect(x + w - tw - 12, y + 4, tw + 8, 15, RED)
        c.draw_text(sans_b, 10, x + w - tw - 8, y + 15, tag, (255, 255, 255))
    # region + source on one strict line
    ry = y + scene_h + 14
    c.draw_text(sans_b, 10, x + 2, ry, story["region"].upper(), region_color)
    src = story["source"].upper()
    sw = sans_b.text_width(src, 10)
    c.draw_text(sans_b, 10, x + w - sw - 2, ry, src, GREY)
    # headline box: top at scene + 20, 20 px per line
    htop = y + scene_h + 20
    lines = wrap(serif_b, 17, story["headline"], w - 4)
    hlines = lines[:3]
    n_h = len(hlines)
    draw_lines(c, serif_b, 17, x + 2, htop + 17, hlines, INK, 20)
    # summary box: below headline, 13 px per line
    stop = htop + n_h * 20 + 2
    n_s = 2 if n_h <= 2 else 1
    slines = wrap(sans, 11, story["summary"], w - 4)
    draw_lines(c, sans, 11, x + 2, stop + 11, slines[:n_s], (60, 60, 60), 13)
    # why it matters: fixed strip at the bottom of the card
    why = WHY.get(story["id"], "")
    if why:
        c.rect(x + 2, y + h - 13, 3, 10, RED)
        wl = trunc(sans, 9, "WHY IT MATTERS  " + why, w - 10)
        c.draw_text(sans, 9, x + 8, y + h - 4, wl, (90, 90, 90))


def draw_numbers(c, fonts, numbers, x, y, w, h):
    serif_b, sans, sans_b = fonts
    c.rect(x, y, w, h, NAVY)
    c.draw_text(sans_b, 12, x + 10, y + 18, "THE DAY IN NUMBERS", (250, 204, 21))
    yy = y + 26
    for n in numbers:
        vw = serif_b.text_width(n["value"], 16)
        c.draw_text(serif_b, 16, x + 10, yy + 15, n["value"], (255, 255, 255))
        lab = trunc(sans, 9, n["label"], w - vw - 28)
        c.draw_text(sans, 9, x + 16 + vw, yy + 14, lab, (200, 205, 215))
        yy += 25
        if n is not numbers[-1]:
            c.hline(x + 10, yy - 2, w - 20, (60, 70, 95), 1)


# Simplified continent outlines on a 0-100 x 0-50 grid.
CONTINENTS = [
    [(4, 8), (14, 4), (24, 6), (28, 12), (22, 18), (16, 16), (12, 22),
     (8, 18), (3, 14)],  # North America
    [(24, 28), (30, 26), (34, 32), (30, 42), (26, 44), (23, 36)],  # S America
    [(46, 8), (54, 6), (58, 10), (56, 16), (50, 18), (46, 14)],  # Europe
    [(46, 22), (56, 20), (60, 26), (58, 38), (52, 44), (48, 34)],  # Africa
    [(60, 6), (76, 4), (92, 8), (96, 14), (88, 20), (76, 18), (68, 22),
     (62, 16)],  # Asia
    [(80, 40), (90, 38), (94, 42), (88, 46), (80, 44)],  # Oceania
]

# (lon, lat) of the 13 featured stories, in featured order.
DOTS = [
    (57, 26), (-4, 40), (47, 25), (35, 32), (37, 56), (30, 50),
    (-77, 39), (-86, 34), (121, 25), (69, 34), (32, 0), (-79, 0), (-3, 53),
]


def draw_map(c, fonts, x, y, w, h):
    serif_b, sans, sans_b = fonts
    c.draw_text(sans_b, 12, x, y + 14, "WHERE IT HAPPENED", NAVY)
    mx, my, mw, mh = x, y + 20, w, h - 44
    c.rect(mx, my, mw, mh, (226, 232, 240))
    for poly in CONTINENTS:
        pts = [(mx + px / 100.0 * mw, my + py / 50.0 * mh) for (px, py) in poly]
        c.fill_polygon(pts, (148, 163, 184))
    for i, (lon, lat) in enumerate(DOTS):
        dx = mx + (lon + 180) / 360.0 * mw
        dy = my + (90 - lat) / 180.0 * mh
        c.circle(int(dx), int(dy), 3, RED)
    c.draw_text(sans, 10, x, y + h - 8,
                "red dots: the 13 pictured stories",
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
    c.hline(0, 18, 1024, INK, 2)
    # masthead
    title = "Sunday 29 November 2026"
    tw = serif_b.text_width(title, 62)
    c.draw_text(serif_b, 62, (1024 - tw) / 2, 88, title, NAVY)
    c.hline(0, 96, 1024, RED, 2)
    # red subhead: top three headlines
    subs = [featured[0]["headline"], featured[1]["headline"],
            featured[5]["headline"]]
    sub = "  \u00b7  ".join(subs)
    sw = sans_b.text_width(sub, 15)
    if sw > 1000:
        sub = trunc(sans_b, 15, sub, 1000)
        sw = sans_b.text_width(sub, 15)
    c.draw_text(sans_b, 15, (1024 - sw) / 2, 118, sub, RED)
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
        c.rect(px, 128, tw + 12, 16, col)
        c.draw_text(sans_b, 10, px + 6, 140, t, (255, 255, 255))
        px += tw + 18
    # facts strip
    c.rect(0, 152, 1024, 18, NAVY)
    strip = ("SUNDAY 29 NOVEMBER 2026   \u00b7   SPAIN VOTES   \u00b7   "
             "NETANYAHU\u2013EISENKOT TALKS   \u00b7   HORMUZ TENSIONS   \u00b7   "
             "SUPREME COURT SITS MONDAY")
    c.draw_text(sans, 11, 12, 165, strip, (255, 255, 255))
    # row 1: three featured cards + numbers sidebar
    row1_y, row1_h = 176, 176
    xs1 = [12, 265, 518]
    for i, st in enumerate(featured[0:3]):
        draw_card(c, fonts, st, xs1[i], row1_y, 245, row1_h, i + 1,
                  region_color[st["region"]])
    draw_numbers(c, fonts, data["numbers"], 771, row1_y, 241, row1_h)
    # row 2 and row 3: five cards each
    xs5 = [12, 213, 414, 615, 816]
    ws5 = [193, 193, 193, 193, 196]
    for row, y0 in enumerate((360, 540)):
        for i, st in enumerate(featured[3 + row * 5:8 + row * 5]):
            draw_card(c, fonts, st, xs5[i], y0, ws5[i], 172, 4 + row * 5 + i,
                      region_color[st["region"]])
    # also-on list + map
    ay = 720
    c.draw_text(sans_b, 12, 12, ay + 12, "ALSO ON SUNDAY 29 NOVEMBER",
                NAVY)
    c.hline(12, ay + 18, 740, INK, 1)
    cols = [rest[0:10], rest[10:20], rest[20:28]]
    col_x = [12, 262, 512]
    for ci, col in enumerate(cols):
        yy = ay + 28
        for j, st in enumerate(col):
            n = 14 + ci * 10 + j
            num = str(n) + "  "
            nw = sans_b.text_width(num, 12)
            c.draw_text(sans_b, 12, col_x[ci], yy, num, RED)
            head = trunc(sans, 12, st["headline"], 240 - nw - 4)
            c.draw_text(sans, 12, col_x[ci] + nw, yy, head, INK)
            yy += 19
    draw_map(c, fonts, 764, ay, 248, 216)
    # footer: date check + legend
    fy = 944
    c.rect(0, fy, 1024, 40, NAVY)
    dc = wrap(sans, 12, "DATE CHECK  " + data["date_check"], 1000)
    ly = fy + 15
    for ln in dc[:2]:
        c.draw_text(sans, 12, 12, ly, ln, (255, 255, 255))
        ly += 15
    c.draw_text(sans, 11, 12, 994,
                "HOW SURE:  OFFICIAL  an authority's own word, count or data    "
                "REPORTED  carried by named outlets    CLAIM  one side's word, "
                "unverified", GREY)
    c.draw_text(sans, 11, 12, 1009,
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
