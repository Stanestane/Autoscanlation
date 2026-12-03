"""Typeset prose on comic pages: paragraphs of small, even type that is not inside a balloon or caption box.

The normal flow translates lettering region by region. Book-style prose (illustrated novels, guide books, encyclopedia
pages) needs a different approach: find the text lines at full resolution, group them into paragraphs, read each
paragraph line by line, translate the paragraph as a whole, then erase the original and set the English inside the
area the paragraph occupied, in a book serif. This module is independent of the balloon pipeline; prose_pages.py
applies it to pages that were already translated.
"""
from dataclasses import dataclass, field
import re

import cv2
import numpy as np


@dataclass
class Line:
    box: tuple            # x1, y1, x2, y2
    height: float         # typical letter height in the line
    text: str = ''


@dataclass
class Paragraph:
    lines: list = field(default_factory=list)
    text: str = ''
    translation: str = ''

    @property
    def box(self):
        xs1, ys1, xs2, ys2 = zip(*(l.box for l in self.lines))
        return min(xs1), min(ys1), max(xs2), max(ys2)

    @property
    def height(self):
        return float(np.median([l.height for l in self.lines]))


# ---------------------------------------------------------------- ink and lines

def ink_mask(rgb, letter_height=None):
    """Pixels that differ clearly from their local background (dark text on paper, or light text on colour)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = int(max(31, (letter_height or 20) * 4)) | 1
    background = cv2.medianBlur(gray, min(k, 255))
    diff = cv2.absdiff(gray, background)
    return (diff > 45).astype(np.uint8)


def letter_height(ink):
    """x-height of the page's dominant type: the most common height of letter-like components, or None."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    h, w, area = stats[1:, 3], stats[1:, 2], stats[1:, 4]
    H = ink.shape[0]
    x, y = stats[1:, 0], stats[1:, 1]
    ok = (h >= max(7, H * .0035)) & (h <= H * .03) & (w <= h * 2.5) & (w >= h * .25) & (area >= h * w * .12) & (area <= h * w * .9)
    idx = np.nonzero(ok)[0]
    if len(idx) < 40:
        return None
    # letters sit in rows: keep components with a similar-sized neighbour on the same baseline close to the right
    bottom = y + h
    order = idx[np.argsort(x[idx])]
    rows = {}
    for i in order:
        rows.setdefault(int(bottom[i] // 6), []).append(i)
    aligned = np.zeros(len(h), bool)
    for i in idx:
        hi = h[i]
        for key in (int(bottom[i] // 6) - 1, int(bottom[i] // 6), int(bottom[i] // 6) + 1):
            for j in rows.get(key, ()):
                if j != i and 0 < x[j] - (x[i] + w[i]) < hi * 1.2 and abs(bottom[j] - bottom[i]) <= max(2, hi * .2) \
                        and .6 < h[j] / hi < 1.7:
                    aligned[i] = True
                    break
            if aligned[i]:
                break
    ok = ok & aligned
    if ok.sum() < 40:
        return None
    hist = np.bincount(h[ok])
    smooth = np.convolve(hist, np.ones(3), 'same')
    return float(np.argmax(smooth))


def find_lines(rgb, exclude=()):
    """Text-line boxes of the page's dominant small type. Heights here are in units of the x-height xh."""
    ink = ink_mask(rgb)
    xh = letter_height(ink)
    if xh is None:
        return [], None
    ink = ink_mask(rgb, xh * 2)
    for x1, y1, x2, y2 in exclude:
        ink[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = 0
    # keep only letter-sized components, so art strokes and big lettering do not join lines
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    h, w = stats[:, 3], stats[:, 2]
    keep = ((h >= xh * .45) & (h <= xh * 2.8) & (w <= xh * 4)) | ((h <= xh * .45) & (w >= xh * .5) & (w <= xh * 4))  # + dashes
    keep[0] = False
    letters = keep[labels].astype(np.uint8)
    run = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (int(xh * 1.2) | 1, 1)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(run, 8)
    lines = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < xh * 8 or h < xh * 1.0:
            continue
        for sy, ey in _split_rows(letters[y:y + h, x:x + w], xh):
            sub = letters[y + sy:y + ey, x:x + w]
            cols = np.nonzero(sub.any(axis=0))[0]
            if len(cols) == 0:
                continue
            lx1, lx2 = x + cols[0], x + cols[-1] + 1
            sub = sub[:, cols[0]:cols[-1] + 1]
            hh, ww = ey - sy, lx2 - lx1
            if ww < xh * 8 or hh < xh * 1.0 or hh > xh * 3.6:
                continue
            nlet = cv2.connectedComponents(sub, connectivity=8)[0] - 1
            if nlet < ww / (xh * 3) or sub.mean() > .5 or sub.mean() < .08:
                continue
            lines.append(Line((lx1, y + sy, lx2, y + ey), xh * 2))
    return sorted(lines, key=lambda l: (l.box[1], l.box[0])), xh


def _split_rows(sub, xh):
    """Split a blob that spans several touching text lines at the emptiest rows between them."""
    h = sub.shape[0]
    if h <= xh * 3.6:
        return [(0, h)]
    profile = sub.sum(axis=1).astype(float)
    profile = np.convolve(profile, np.ones(3) / 3, 'same')
    low = profile < profile.max() * .12
    cuts, start = [], 0
    y = 0
    while y < h:
        if low[y]:
            e = y
            while e < h and low[e]:
                e += 1
            if y - start >= xh:
                cuts.append((start, y))
            start, y = e, e
        else:
            y += 1
    if h - start >= xh:
        cuts.append((start, h))
    out = []
    for a, b in cuts:                       # touching lines with no clear gap: cut at the lowest point every ~2.4 xh
        if b - a > xh * 3.6:
            n = max(2, round((b - a) / (xh * 2.4)))
            step = (b - a) / n
            edges = [a] + [a + int(np.argmin(profile[int(a + step * k - xh * .5):int(a + step * k + xh * .5)]) + a + step * k - xh * .5 - a)
                           for k in range(1, n)] + [b]
            out += [(int(edges[k]), int(edges[k + 1])) for k in range(n)]
        else:
            out.append((a, b))
    return out


def merge_fragments(lines, max_gap=1.1):
    """Join pieces of one text line that were split at wider gaps (after a full stop, around a dash)."""
    lines = sorted(lines, key=lambda l: l.box[0])
    out = []
    for l in lines:
        x1, y1, x2, y2 = l.box
        for m in out:
            mx1, my1, mx2, my2 = m.box
            vo = min(y2, my2) - max(y1, my1)
            gap = x1 - mx2
            if vo > .6 * min(y2 - y1, my2 - my1) and -l.height < gap < l.height * max_gap:
                m.box = (min(x1, mx1), min(y1, my1), max(x2, mx2), max(y2, my2))
                break
        else:
            out.append(Line(l.box, l.height))
    return sorted(out, key=lambda l: (l.box[1], l.box[0]))


def group_paragraphs(lines, min_lines=2):
    """Stack lines that share a column into paragraphs (a line joins the paragraph whose last line it overlaps most)."""
    paras = []
    for line in sorted(lines, key=lambda l: (l.box[1], l.box[0])):
        x1, y1, x2, y2 = line.box
        best, best_ov = None, 0
        for p in paras:
            px1, py1, px2, py2 = p.lines[-1].box
            overlap = min(x2, px2) - max(x1, px1)
            gap = y1 - py2
            if overlap > .5 * min(x2 - x1, px2 - px1) and -line.height * .3 < gap < line.height * 1.2 and overlap > best_ov:
                best, best_ov = p, overlap
        if best:
            best.lines.append(line)
        else:
            paras.append(Paragraph([line]))
    return [p for p in paras if len(p.lines) >= min_lines]


# ---------------------------------------------------------------- reading

def join_lines(texts):
    """Join OCR lines into running text, undoing end-of-line hyphenation."""
    out = ''
    for t in (t.strip() for t in texts):
        if not t:
            continue
        if out.endswith('-') and t[:1].islower():
            out = out[:-1] + t
        else:
            out = (out + ' ' + t).strip()
    return re.sub(r'\s+', ' ', out)


def _segments(rgb, line, xh, max_width):
    """Split a long line at word gaps into pieces no wider than max_width (Florence shrinks wide crops to 768 px)."""
    x1, y1, x2, y2 = line.box
    if x2 - x1 <= max_width:
        return [(x1, x2)]
    ink = ink_mask(rgb[y1:y2, x1:x2], xh * 2)
    cols = ink.any(axis=0)
    gaps, x = [], 0
    while x < len(cols):                            # word gaps: blank runs at least 0.5 xh wide
        if not cols[x]:
            e = x
            while e < len(cols) and not cols[e]:
                e += 1
            if e - x >= xh * .5:
                gaps.append(x1 + (x + e) // 2)
            x = e
        else:
            x += 1
    n = int(np.ceil((x2 - x1) / max_width))
    cuts = [x1]
    for k in range(1, n):
        want = x1 + (x2 - x1) * k / n
        cuts.append(min(gaps, key=lambda g: abs(g - want)) if gaps else int(want))
    cuts.append(x2)
    cuts = sorted(set(cuts))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > xh]


def tidy(text):
    """Space after sentence ends that the translator glued together."""
    return re.sub(r'([.!?;:])(?=[A-ZÀ-Ý"«])', r'\1 ', text)


def read_paragraph(pipeline, image, para, pad=None):
    """OCR each line at full resolution and join them."""
    from PIL import Image
    pipeline.load_models()
    texts = []
    rgb = np.asarray(image)
    xh = para.height / 2
    scale = max(1.0, 22 / xh)                      # Florence reads small type better when the x-height is ~22 px
    for line in para.lines:
        parts = []
        segs = _segments(rgb, line, xh, max_width=640 / scale)
        for k, (sx1, sx2) in enumerate(segs):
            x1, y1, x2, y2 = sx1, line.box[1], sx2, line.box[3]
            # only this piece: margins at the line's own ends, none at internal cuts (they fall in word gaps and a
            # margin there would catch the neighbouring word's first letters)
            vy = int(xh * .25)
            cx1 = max(0, x1 - int(xh)) if k == 0 else x1
            cx2 = min(image.width, x2 + int(xh)) if k == len(segs) - 1 else x2
            cy1, cy2 = max(0, y1 - vy), min(image.height, y2 + vy)
            crop = rgb[cy1:cy2, cx1:cx2]
            pad = np.full((crop.shape[0], int(xh), 3), np.median(crop.reshape(-1, 3), axis=0), np.uint8)
            crop = np.concatenate([pad, crop, pad], axis=1)
            paper = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
            canvas = np.full((crop.shape[0] + int(xh * 2), crop.shape[1], 3), paper, np.uint8)
            canvas[int(xh):int(xh) + crop.shape[0]] = crop
            im = Image.fromarray(canvas)
            if scale > 1:
                im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
            result = pipeline.ocr(im, num_beams=3)
            parts.append(re.sub(r'</?s>', ' ', result.get('text', '')).strip())
        line.text = ' '.join(p for p in parts if p)
        texts.append(line.text)
    para.text = join_lines(texts)
    return para.text


def looks_like_prose(para, min_letters=20):
    """OCR text that is real running text: enough words, mostly letters, and roughly as many letters as the
    line widths can hold (art read as text gives few, scattered letters)."""
    text = para.text
    letters = sum(c.isalpha() for c in text)
    words = re.findall(r"[^\W\d_]{2,}", text)
    if letters < min_letters or len(words) < 4 or letters / max(1, len(text.replace(' ', ''))) < .75:
        return False
    xh = para.height / 2
    capacity = sum((l.box[2] - l.box[0]) / (xh * 1.25) for l in para.lines)   # ~ letters a line of this width holds
    if letters < capacity * .35:
        return False
    # most words should be words: a vowel each, not runs of consonants or single letters
    good = sum(1 for w in words if re.search('[aeiouyàâäéèêëîïôöùûüAEIOUY]', w))
    return good >= .8 * len(words)


# ---------------------------------------------------------------- erasing

def erase(target, original, para, pad=None):
    """Remove the paragraph's original lettering from `target` (an RGB array, edited in place).
    Ink is found on the untouched original; plain paper is filled flat, textured backgrounds are inpainted."""
    xh = para.height / 2
    pad = int(pad or xh * .6)
    H, W = original.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for line in para.lines:
        x1, y1, x2, y2 = line.box
        x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
        region = original[y1:y2, x1:x2]
        mask[y1:y2, x1:x2] |= ink_mask(region, xh * 2) if region.size else 0
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=max(1, int(xh / 8)))
    # the whole line, not just the ink the mask found: dense bold type fools the local-background estimate and
    # leaves ghost letters. Prose lines sit on flat paper (checked when they were found), so filling them is safe.
    for line in para.lines:
        x1, y1, x2, y2 = line.box
        q, qx = int(xh * .25), int(xh * .8)
        mask[max(0, y1 - q):min(H, y2 + q), max(0, x1 - qx):min(W, x2 + qx)] = 1
    x1, y1, x2, y2 = para.box
    x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    area = mask[y1:y2, x1:x2] > 0
    patch = target[y1:y2, x1:x2]
    paper = patch[~area]
    if paper.size and float(paper.std(axis=0).mean()) < 14:              # plain paper: flat fill
        patch[area] = np.median(paper, axis=0).astype(np.uint8)
    else:
        bgr = cv2.cvtColor(np.ascontiguousarray(patch), cv2.COLOR_RGB2BGR)
        fixed = cv2.inpaint(bgr, area.astype(np.uint8) * 255, max(3, int(xh * .6)), cv2.INPAINT_TELEA)
        patch[:] = cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB)
    return mask


def ink_colour(original, para, mask):
    """Median colour of the original lettering, so dark text stays dark and light text stays light."""
    x1, y1, x2, y2 = para.box
    region = original[y1:y2, x1:x2]
    m = mask[y1:y2, x1:x2] > 0
    pix, paper = region[m], region[~m]
    if not len(pix) or not len(paper):
        return (0, 0, 0)
    bg = np.median(paper, axis=0)
    # the mask is dilated, so most of its pixels are anti-aliasing or paper: take the 15% furthest from the paper
    dist = np.abs(pix.astype(float) - bg).sum(axis=1)
    core = pix[dist >= np.percentile(dist, 85)]
    return tuple(int(v) for v in np.median(core, axis=0))


def font_style(rgb, para):
    """Measure the paragraph's type: stroke contrast (serif faces mix thin and thick strokes, sans faces do not) and
    stroke weight relative to the x-height. Returns dict(contrast, weight)."""
    xh = para.height / 2
    s = 40 / xh                                     # measure at x-height 40 px, so thin strokes are several px wide
    widths, feet = [], []
    for l in para.lines[:12]:
        x1, y1, x2, y2 = map(int, l.box)
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if ink.mean() > .5:                         # dark text on light paper: ink is the minority class
            ink = 1 - ink
        dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
        peaks = (dist >= cv2.dilate(dist, np.ones((5, 5), np.uint8))) & (dist > 1)
        widths.extend(dist[peaks] * 2)
        # serif feet: ink along the baseline and the x-height line, compared with the middle of the x-height band
        prof = ink.sum(axis=1).astype(float)
        dense = np.nonzero(prof > prof.max() * .45)[0]
        if len(dense) > 10:
            top, base = dense[0], dense[-1]
            mid = prof[top + (base - top) // 3: base - (base - top) // 3]
            if len(mid):
                feet.append(max(prof[max(0, base - 4):base + 1].max(), prof[top:top + 5].max()) / max(1, np.median(mid)))
    if len(widths) < 50:
        return dict(contrast=0.0, weight=0.0, feet=0.0)
    w = np.asarray(widths)
    return dict(contrast=round(float(np.percentile(w, 90) / max(1.0, np.percentile(w, 20))), 2),
                weight=round(float(np.median(w) / 40), 3), feet=round(float(np.median(feet)) if feet else 0.0, 2))


def is_typeset(para):
    """Book type, not hand lettering: long lines of steady height."""
    xh = para.height / 2
    widths = [l.box[2] - l.box[0] for l in para.lines]
    heights = [l.box[3] - l.box[1] for l in para.lines]
    return np.median(widths) >= xh * 16 and np.std(heights) <= np.median(heights) * .35


# ---------------------------------------------------------------- typesetting

def _clear(gray, x1, y1, x2, y2):
    """True when the strip is plain paper or flat tint (nothing drawn there that text would cover)."""
    if gray is None or x2 - x1 < 2 or y2 - y1 < 2:
        return True
    strip = gray[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
    return strip.size == 0 or float(strip.std()) < 10


def _slots(para, pitch, line_h, gray=None):
    """Text-line slots over the paragraph's area at a given line pitch; each slot spans the original lines it covers,
    so the English follows the shape of the original text (columns, text wrapped around a picture). A short line
    (end of a sentence) may borrow the width of its neighbours, but only over plain paper on the erased page, so
    text never runs into art the original wrapped around."""
    x1, y1, x2, y2 = para.box
    boxes = [l.box for l in para.lines]
    slots, y = [], y1
    while y + line_h <= y2 + line_h * .15:
        idx = [i for i, b in enumerate(boxes) if min(y + line_h, b[3]) - max(y, b[1]) > line_h * .3]
        if idx:
            # a slot straddling two lines of different width takes the narrower one, so text never runs past the
            # shorter line into art the original wrapped around
            own = boxes[min(idx):max(idx) + 1]
            ox1, ox2 = max(b[0] for b in own), min(b[2] for b in own)
            near = boxes[max(0, min(idx) - 2):max(idx) + 3]
            nx1, nx2 = min(b[0] for b in near), max(b[2] for b in near)
            sx1 = nx1 if _clear(gray, nx1, y, ox1, y + line_h) else ox1
            sx2 = nx2 if _clear(gray, ox2, y, nx2, y + line_h) else ox2
            if sx2 - sx1 > para.height:
                slots.append((sx1, y, sx2))
        y += pitch
    return slots


def typeset(image, para, text, font_path, colour=(0, 0, 0), min_size=7):
    """Set `text` into the paragraph's area: left aligned, justified except for the last line, shrinking the font
    until everything fits. Returns the font size used, or None if it does not fit even at min_size."""
    from PIL import ImageDraw, ImageFont
    words = text.split()
    if not words:
        return None
    pitch0 = (para.box[3] - para.box[1]) / max(1, len(para.lines) - 1) if len(para.lines) > 1 else para.height * 1.25
    xh = para.height / 2
    size = int(round(xh / .47))                                   # serif x-height is roughly 0.47 of the font size
    draw = ImageDraw.Draw(image)
    gray = np.asarray(image.convert('L'))
    while size >= min_size:
        font = ImageFont.truetype(str(font_path), size)
        scale = size / (xh / .47)
        pitch = max(size * 1.1, pitch0 * scale)
        line_h = size * 1.15
        slots = _slots(para, pitch, line_h, gray)
        space = draw.textlength(' ', font=font)
        lines, i = [], 0
        for sx1, sy, sx2 in slots:
            width = sx2 - sx1
            row = []
            while i < len(words):
                trial = ' '.join(row + [words[i]])
                if draw.textlength(trial, font=font) <= width or not row and draw.textlength(words[i], font=font) <= width:
                    if draw.textlength(trial, font=font) > width:
                        break
                    row.append(words[i]); i += 1
                else:
                    break
            lines.append((sx1, sy, sx2, row))
            if i == len(words):
                break
        if i == len(words):
            ascent = font.getmetrics()[0]
            for k, (sx1, sy, sx2, row) in enumerate(lines):
                if not row:
                    continue
                y = sy + (line_h - size) / 2
                last = k == len(lines) - 1
                if last or len(row) == 1:
                    draw.text((sx1, y), ' '.join(row), font=font, fill=colour)
                    continue
                total = sum(draw.textlength(w, font=font) for w in row)
                gap = (sx2 - sx1 - total) / (len(row) - 1)
                if gap > space * 3:                                # do not stretch short lines into gaping words
                    draw.text((sx1, y), ' '.join(row), font=font, fill=colour)
                    continue
                x = sx1
                for w in row:
                    draw.text((x, y), w, font=font, fill=colour)
                    x += draw.textlength(w, font=font) + gap
            return size
        size -= 1
    return None
