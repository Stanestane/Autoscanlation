"""Combined balloon + prose translation of a page.

1. Prose first, on the original page: find paragraphs of book type, read them line by line, keep the ones that
   read as running text.
2. Erase those paragraphs from a copy of the page and run the normal analysis (detection, OCR, extend, free text)
   on the copy, so the balloon pass never sees prose and never shares a region with it.
3. Render balloons with the normal code (translate_comic.process_page) on that copy.
4. Translate each paragraph whole and typeset it in a book serif where it was. A paragraph that cannot be set
   gets its original pixels back.
Pages without prose come out exactly as translate_comic.process_page makes them.
"""
import copy
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import prose_text as pt
from comic_pipeline import Pipeline, write_json
from translate_comic import process_page as balloon_page

FONTS = [Path(r"C:\Windows\Fonts\georgia.ttf"), Path(r"C:\Windows\Fonts\times.ttf")]
FONT = next((f for f in FONTS if f.exists()), None)
FAMILIES = {   # (regular, bold); the first file that exists is used
    "serif": ([r"C:\Windows\Fonts\georgia.ttf", r"C:\Windows\Fonts\times.ttf"],
              [r"C:\Windows\Fonts\georgiab.ttf", r"C:\Windows\Fonts\timesbd.ttf"]),
    "sans": ([r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"],
             [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf"]),
}
BOLD_WEIGHT = .25     # stroke width / x-height at or above which the original type counts as bold


def font_for(family, rgb, para):
    """Font file for a paragraph: the book's family (serif or sans, set per run; neither stroke contrast nor serif
    feet separate the two reliably on scans), bold when the original strokes are heavy."""
    regular, bold = FAMILIES.get(family, FAMILIES["serif"])
    style = pt.font_style(rgb, para)
    pick = bold if style["weight"] >= BOLD_WEIGHT else regular
    return next((Path(f) for f in pick + regular if Path(f).exists()), FONT), style


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _extent(b):
    x1, y1, x2, y2 = b["box"]
    if b.get("text_box"):
        t = b["text_box"]
        x1, y1, x2, y2 = min(x1, t[0]), min(y1, t[1]), max(x2, t[2]), max(y2, t[3])
    return [int(x1), int(y1), int(x2), int(y2)]


def _ground_stats(rgb, box, xh):
    x1, y1, x2, y2 = map(int, box)
    region = rgb[max(0, y1):y2, max(0, x1):x2]
    if region.size == 0:
        return None
    raw = pt.ink_mask(region, xh * 2) > 0
    ink = cv2.dilate(raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ground = region[~ink]
    if len(ground) < 50 or not raw.any():
        return None
    contrast = float(np.abs(np.median(ground, axis=0) - np.median(region[raw], axis=0)).max())
    return float(ground.std(axis=0).mean()), float(raw.mean()), contrast


def line_on_flat_ground(rgb, line, xh):
    """Ground between the letters of one line. Measured per line so a paragraph next to a photo or a painted
    background is judged by its own strip of paper, not by the picture its bounding box overlaps. Printed letters
    also stand out strongly from their ground; brush marks in a dark painted sky do not."""
    s = _ground_stats(rgb, line.box, xh)
    return s is not None and s[0] < 28 and s[1] < .5 and s[2] > 90


def on_flat_ground(rgb, para, xh):
    """Prose is printed on paper or a flat tint. Lines 'found' in painted skies, starfields or hatching sit on busy
    ground: there the pixels between the letters vary a lot. A paragraph passes when most of its lines do."""
    flat = [line_on_flat_ground(rgb, l, xh) for l in para.lines]
    return bool(flat) and sum(flat) >= .75 * len(flat)


def merge_overlapping(paras, max_gap=None):
    """Paragraphs whose boxes touch at all are one block of text: merge them so it is typeset once (two blocks
    typeset into overlapping areas print over each other). Pieces of one row become a single line."""
    out = []
    for p in sorted(paras, key=lambda p: (p.box[1], p.box[0])):
        for q in out:
            if _inter(p.box, q.box) > 0:
                q.lines = q.lines + p.lines
                break
        else:
            out.append(p)
    for p in out:
        p.lines = merge_rows(p.lines, max_gap)
    return out


def merge_rows(lines, max_gap=None):
    """Lines that share a row (fragments of one line of type) become one line spanning them. With max_gap, only
    pieces at most that far apart are joined (a caption beside the column stays a separate line)."""
    rows = []
    for l in sorted(lines, key=lambda l: (l.box[1], l.box[0])):
        for r in rows:
            vo = min(l.box[3], r.box[3]) - max(l.box[1], r.box[1])
            gap = max(l.box[0], r.box[0]) - min(l.box[2], r.box[2])
            if max_gap is not None and gap > max_gap:
                continue
            if vo > .5 * min(l.box[3] - l.box[1], r.box[3] - r.box[1]):
                r.box = (min(l.box[0], r.box[0]), min(l.box[1], r.box[1]), max(l.box[2], r.box[2]), max(l.box[3], r.box[3]))
                break
        else:
            rows.append(pt.Line(l.box, l.height))
    return sorted(rows, key=lambda l: l.box[1])


def grow_lines(rgb, para, xh):
    """Stretch each line sideways over ink that continues it inside the paragraph's column: words split off by a
    wide justified gap, or a short line start that was too narrow to count as a line on its own. Missed pieces
    would otherwise stay on the page untranslated."""
    px1, _, px2, _ = para.box
    W = rgb.shape[1]
    col_right = float(np.percentile([l.box[2] for l in para.lines], 90))
    lo, hi = max(0, int(px1 - xh * .8)), min(W, int(col_right + xh * .5))
    max_gap = int(xh * 6)                       # justified spaces can be wide; the column edge is the real limit
    original = sorted((tuple(map(int, l.box)) for l in para.lines), key=lambda b: b[1])
    for l in para.lines:
        x1, y1, x2, y2 = map(int, l.box)
        # a justified column shares one right edge: the neighbours' widest reach (as found, before growing) bounds
        # this line, so it does not grow into a picture beside a narrow stretch of the column
        k = next(i for i, b in enumerate(original) if b[1] == y1)
        near = original[max(0, k - 3):k + 4]
        # the furthest edge among neighbours of about the same reach (a much wider section of the column below a
        # picture does not count), so short-found lines still grow to the real column edge
        med_r = float(np.median([b[2] for b in near]))
        med_l = float(np.median([b[0] for b in near]))
        reach_r = max([b[2] for b in near if b[2] <= med_r + xh * 4] + [x2])
        reach_l = min([b[0] for b in near if b[0] >= med_l - xh * 4] + [x1])
        # the column's own right edge counts too, unless this stretch of the column is much narrower (beside a
        # picture), where only the neighbours decide
        if col_right <= med_r + xh * 8:
            reach_r = max(reach_r, col_right)
        line_hi = min(hi, int(reach_r + xh * 2))
        line_lo = max(lo, int(reach_l - xh * 2))
        vp = int(xh * .6)
        band = pt.ink_mask(rgb[max(0, y1 - vp):y2 + vp, lo:hi], xh * 2)
        # letters only: components cut by the (padded) band edge or longer than a few letters are drawing, not type
        n, lab, st, _ = cv2.connectedComponentsWithStats(band, 8)
        ok = (st[:, 2] <= xh * 7) & (st[:, 1] > 0) & (st[:, 1] + st[:, 3] < band.shape[0])
        ok[0] = False
        band = ok[lab].astype(np.uint8)
        cols = band.any(axis=0)
        # word runs: ink separated by blanks; join a run only when the gap is a word space and the run itself sits
        # on flat paper, and stop at the first one that does not (a photo or drawing next to the column)
        runs, x = [], 0
        while x < len(cols):
            if cols[x]:
                e = x
                while e < len(cols) and (cols[e] or (e + 3 < len(cols) and cols[e:e + 4].any())):
                    e += 1
                runs.append((x, e))
                x = e
            else:
                x += 1
        # the stretch of flat paper this line sits on: growth never leaves it
        own = _ground_stats(rgb, (x1, y1, x2, y2), xh)
        if own is not None and own[0] >= 28:     # the line itself is printed over artwork: the column bounds decide
            pl, pr = line_lo, line_hi
        else:
            pl, pr = paper_span(rgb, y1, y2, x1, x2, line_lo, line_hi, xh)
        # the line's baseline, to recognise its own words further out
        n, lab2, st2, _ = cv2.connectedComponentsWithStats(band[:, max(0, x1 - lo):x2 - lo], 8)
        sm = st2[1:][(st2[1:, 3] >= xh * .6) & (st2[1:, 3] <= xh * 1.4)]
        base = float(np.median(sm[:, 1] + sm[:, 3])) if len(sm) else None

        def same_line(s, e):
            if base is None:
                return False
            n, _, st3, _ = cv2.connectedComponentsWithStats(band[:, s:e], 8)
            sm3 = st3[1:][(st3[1:, 3] >= xh * .6) & (st3[1:, 3] <= xh * 1.4)]
            if len(sm3) < 1:
                return False
            return float(np.mean(np.abs(sm3[:, 1] + sm3[:, 3] - base) <= xh * .3)) >= .7

        a, b = x1 - lo, x2 - lo
        for s, e in runs:                                     # rightwards
            if e <= b:
                continue
            if s - b > max_gap:
                break
            if e + lo > pr and not (e + lo <= hi and same_line(s, e)):
                break
            b = e
        for s, e in reversed(runs):                           # leftwards
            if s >= a:
                continue
            if a - e > max_gap or s + lo < pl:
                break
            a = s
        l.box = (a + lo, y1, b + lo, y2)


def paper_span(rgb, y1, y2, x1, x2, lo, hi, xh):
    """Left and right ends of the flat paper the line [x1, x2] sits on, scanning outwards in windows two x-heights
    wide; a window counts as paper when the pixels between its letters are even (all-ink windows count too)."""
    w = max(4, int(xh * 2))
    ref = _ground_colour(rgb, (x1, y1, x2, y2), xh)

    def flat(xa, xb):
        s = _ground_stats(rgb, (xa, y1, xb, y2), xh)
        if s is not None and s[0] >= 20:
            return False
        c = _ground_colour(rgb, (xa, y1, xb, y2), xh)
        return ref is None or c is None or float(np.abs(c - ref).max()) < 30     # same paper, not a photo's sky

    def typed(xa, xb):
        """Not paper, but the line's type carries on over the artwork: letters on one baseline."""
        m = _letters(rgb, (xa, y1 - int(xh * .6), xb, y2 + int(xh * .6)), xh)
        return m.size > 0 and on_baseline(m, xh, min_count=4)

    W6 = int(xh * 6)
    right = x2
    while right < hi:
        if flat(right, min(hi, right + w)):
            right = min(hi, right + w)
        elif typed(right, min(hi, right + W6)):
            right = min(hi, right + W6)
        else:
            break
    left = x1
    while left > lo:
        if flat(max(lo, left - w), left):
            left = max(lo, left - w)
        elif typed(max(lo, left - W6), left):
            left = max(lo, left - W6)
        else:
            break
    return left, right


def _ground_colour(rgb, box, xh):
    x1, y1, x2, y2 = map(int, box)
    region = rgb[max(0, y1):y2, max(0, x1):x2]
    if region.size == 0:
        return None
    ink = cv2.dilate((pt.ink_mask(region, xh * 2) > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    g = region[~ink]
    return np.median(g, axis=0).astype(float) if len(g) > 20 else None


def _flat_piece(rgb, box, xh):
    s = _ground_stats(rgb, box, xh)
    return s is not None and s[0] < 20 and s[2] > 90


def _letters(rgb, box, xh):
    """Mask of letter-sized ink inside box (components cut by the box edge or wider than a word piece dropped)."""
    x1, y1, x2, y2 = map(int, box)
    band = pt.ink_mask(rgb[max(0, y1):y2, max(0, x1):x2], xh * 2)
    if band.size == 0:
        return band
    n, lab, st, _ = cv2.connectedComponentsWithStats(band, 8)
    ok = (st[:, 2] <= xh * 7) & (st[:, 3] >= xh * .3) & (st[:, 3] <= xh * 2.8) & (st[:, 1] > 0) \
        & (st[:, 1] + st[:, 3] < band.shape[0])
    ok[0] = False
    return ok[lab].astype(np.uint8)


def _candidate(rgb, para, y1, y2, xh, taken):
    """A text line in the paragraph's column between y1 and y2, or None. Catches short lines (paragraph starts and
    ends, lines broken by wide justified spaces) that line finding skipped."""
    px1, _, px2, _ = para.box
    if y1 < 0 or y2 > rgb.shape[0] or any(min(y2, b[3]) - max(y1, b[1]) > (y2 - y1) * .3
                                         and min(px2, b[2]) - max(px1, b[0]) > 0 for b in taken):
        return None
    vp = int(xh * .6)
    m = _letters(rgb, (px1, y1 - vp, px2, y2 + vp), xh)[vp:-vp or None]
    if m.size == 0:
        return None
    cols = np.nonzero(m.any(axis=0))[0]
    if len(cols) < xh * 2 or (cols[-1] - cols[0]) < xh * 4:
        return None
    if cols[0] > xh * 2:                       # prose lines start at the column's left edge; signs and labels do not
        return None
    if len(cols) > 1 and int(np.diff(cols).max()) > xh * 6:   # a line of type has no gap wider than a few spaces;
        return None                                            # lettering spread over neighbouring panels does
    if cv2.connectedComponents(m, connectivity=8)[0] - 1 < 3:
        return None
    rows = np.nonzero(m.any(axis=1))[0]
    box = (px1 + cols[0], y1 + rows[0], px1 + cols[-1] + 1, y1 + rows[-1] + 1)
    s = _ground_stats(rgb, box, xh)
    if s is None or s[2] <= 90:
        return None
    if s[0] >= 28 and not on_baseline(m, xh):     # over artwork: only a real line of type, letters on one baseline
        return None
    return pt.Line(box, para.height)


def crosses_frame(rgb, box, xh):
    """True when a drawn stroke runs right through the line's band (a panel border, a balloon tail, an outline):
    an ink component reaching from above the band to below it."""
    x1, y1, x2, y2 = map(int, box)
    vp = int(xh * 1.5)
    region = rgb[max(0, y1 - vp):y2 + vp, max(0, x1):x2]
    if region.size == 0:
        return False
    ink = (pt.ink_mask(region, xh * 2) > 0).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    tall = st[1:, 3] >= ink.shape[0] * .55                  # a vertical border or outline through the band
    long = st[1:, 2] >= xh * 10                              # a horizontal border (letters are never this wide)
    return bool((tall | long).any())


def on_baseline(m, xh, min_count=8):
    """True when most x-height-sized components of the mask sit on one baseline, as printed letters do; strokes of a
    drawing that happen to be letter-sized do not line up."""
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    st = st[1:]
    small = st[(st[:, 3] >= xh * .6) & (st[:, 3] <= xh * 1.4) & (st[:, 2] <= xh * 2)]
    if len(small) < min_count:
        return False
    bottoms = small[:, 1] + small[:, 3]
    return float(np.mean(np.abs(bottoms - np.median(bottoms)) <= xh * .3)) >= .7


def extend_lines(rgb, para, xh, taken):
    """Add the column's missed lines: above the first, below the last, and in gaps of about one line pitch."""
    if len(para.lines) < 2:
        return
    tops = sorted(l.box[1] for l in para.lines)
    lh = int(np.median([l.box[3] - l.box[1] for l in para.lines]))
    diffs = [d for d in np.diff(tops) if d >= lh * .9]
    if not diffs:
        return
    pitch = float(min(diffs))            # the tightest real spacing; gaps and headings only make spacings larger
    if pitch <= xh:
        return
    changed = True
    while changed:
        changed = False
        lines = sorted(para.lines, key=lambda l: l.box[1])
        boxes = [l.box for l in lines] + taken
        new = []
        first, last = lines[0].box, lines[-1].box
        for step in (-1, 1):                       # above the first line, below the last; may skip one blank line
            edge = first if step < 0 else last
            for k in (1, 2):
                y = edge[1] + step * pitch * k
                c = _candidate(rgb, para, int(y), int(y + lh), xh, boxes)
                if c and k == 2 and crosses_frame(rgb, c.box, xh):
                    c = None                       # past a blank line, a row that cuts panel borders is not prose
                if c:
                    new.append(c)
                    break
        for a, b in zip(lines, lines[1:]):
            gap = b.box[1] - a.box[1]
            missing = int(round(gap / pitch)) - 1              # lines that fit evenly between a and b
            for k in range(1, missing + 1):
                y = a.box[1] + gap * k / (missing + 1)
                c = _candidate(rgb, para, int(y), int(y + lh), xh, boxes)
                if c:
                    new.append(c)
        if new:
            para.lines = sorted(lines + new, key=lambda l: l.box[1])
            changed = len(para.lines) < 200


def in_closed_shape(rgb, para, xh):
    """True when the paragraph sits in a small closed outline (a speech balloon or a caption box) rather than on
    the page: the paper around it, cut off by the drawn lines, is not much bigger than the text."""
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = map(int, para.box)
    m = int(max(x2 - x1, y2 - y1) * 1.5)
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
    gray = cv2.cvtColor(rgb[Y1:Y2, X1:X2], cv2.COLOR_RGB2GRAY)
    lines = (pt.ink_mask(rgb[Y1:Y2, X1:X2], xh * 2) > 0) | (gray < 90)
    walls = cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2)
    # the paragraph's own letters are not walls
    walls[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((1 - walls).astype(np.uint8), 4)
    inside = lab[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    k = np.bincount(inside[inside > 0].ravel()).argmax() if (inside > 0).any() else 0
    if k == 0:
        return False
    bx, by, bw, bh, area = st[k]
    touches = bx == 0 or by == 0 or bx + bw >= X2 - X1 or by + bh >= Y2 - Y1
    return not touches and area < 3 * (x2 - x1) * (y2 - y1)


def find_prose(rgb):
    lines, xh = pt.find_lines(rgb)
    if not xh:
        return [], xh
    lines = [l for l in pt.merge_fragments(lines) if line_on_flat_ground(rgb, l, xh)]
    paras = [p for p in pt.group_paragraphs(lines) if pt.is_typeset(p)]
    gap = xh * 1.5                                   # pieces further apart than a wide space stay separate lines
    paras = [p for p in merge_overlapping(paras, gap) if on_flat_ground(rgb, p, xh)]
    paras = [p for p in paras if not in_closed_shape(rgb, p, xh)]
    for p in paras:
        drop_captions(rgb, p, xh)
        grow_lines(rgb, p, xh)
    for p in paras:
        extend_lines(rgb, p, xh, [l.box for q in paras if q is not p for l in q.lines])
    paras = merge_continuations(merge_overlapping(paras, gap), xh)
    for p in paras:
        drop_captions(rgb, p, xh)
        grow_lines(rgb, p, xh)
        p.lines = merge_rows(p.lines)
    return split_headings([p for p in paras if p.lines], rgb, xh), xh


def drop_captions(rgb, para, xh):
    """Take out lines whose letters are clearly smaller than the paragraph's own: a figure caption or label sitting
    beside a column that wraps around a picture, which would otherwise be read into the running text."""
    if len(para.lines) < 4:
        return
    sizes = [letter_size(rgb, l, xh) for l in para.lines]
    body = float(np.median([s for s in sizes if s])) if any(sizes) else 0
    if body:
        para.lines = [l for l, s in zip(para.lines, sizes) if not s or s >= body * .8]


def merge_continuations(paras, xh):
    """A paragraph that starts one line pitch below another, at the same left edge, continues it (a column split
    where its width changes around a picture): merge, so the sentence that crosses the split is translated whole."""
    paras = sorted(paras, key=lambda p: p.box[1])
    out = []
    for p in paras:
        for q in out:
            last = max(q.lines, key=lambda l: l.box[1]).box
            first = min(p.lines, key=lambda l: l.box[1]).box
            pitch = float(np.median(np.diff(sorted(l.box[1] for l in q.lines)))) if len(q.lines) > 1 else xh * 3
            full = np.median([l.box[2] - l.box[0] for l in q.lines])
            runs_on = last[2] - last[0] >= .9 * full          # a short last line ends the paragraph
            if runs_on and 0 <= first[1] - last[1] <= pitch * 1.5 and abs(first[0] - last[0]) <= xh * 1.5:
                q.lines = sorted(q.lines + p.lines, key=lambda l: l.box[1])
                break
        else:
            out.append(p)
    return out


def letter_size(rgb, line, xh):
    """Median height of the letters in a line (a drop cap or one tall glyph does not change it)."""
    m = _letters(rgb, (line.box[0], line.box[1] - xh, line.box[2], line.box[3] + xh), xh * 1.6)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    return float(np.median(st[1:, 3])) if n > 4 else 0.0


def split_headings(paras, rgb=None, xh=None):
    """A first line whose letters are clearly taller than the body's is a heading: set it as its own block, so it
    stays a heading. Letter size, not line height, so a drop cap does not count."""
    out = []
    for p in paras:
        lines = sorted(p.lines, key=lambda l: l.box[1])
        if rgb is None or len(lines) < 3:
            out.append(p); continue
        body = float(np.median([letter_size(rgb, l, xh) for l in lines[1:4]]))
        top = letter_size(rgb, lines[0], xh)
        if body and top > 1.25 * body:
            head = pt.Paragraph([pt.Line(lines[0].box, lines[0].height * top / body)])
            head.heading = True
            body = pt.Paragraph(lines[1:])
            out += [head, body]
        else:
            out.append(p)
    return out


def looks_like_heading(para):
    """A heading reads as one or more real words: mostly letters, each word with a vowel."""
    import re
    words = re.findall(r"[^\W\d_]{2,}", para.text)
    letters = sum(c.isalpha() for c in para.text)
    return letters >= 5 and words and sum(1 for w in words if re.search("[aeiouyàâéèêëîïôùûüAEIOUY]", w)) >= .8 * len(words)


def split_analysis(bubbles, paras, xh):
    """Regions for the balloon pass, prose paragraphs for the prose pass. A region goes to prose when most of its
    lettering lies inside paragraphs; a paragraph goes to the balloon pass when it sits inside a detected balloon."""
    pad = int((xh or 8) * 1.5)
    boxes = [(p.box[0] - pad, p.box[1] - pad, p.box[2] + pad, p.box[3] + pad) for p in paras]
    keep, prose_owned = [], []
    for b in bubbles:
        ext = _extent(b)
        inside = sum(_inter(ext, q) for q in boxes)
        lines_in = sum(1 for p in paras for l in p.lines if _inter(ext, l.box) > .6 * _area(l.box))
        if inside > .5 * _area(ext) or lines_in >= 3:
            prose_owned.append(b)
        else:
            keep.append(b)
    balloons = [b for b in keep if b.get("confidence") is not None and b.get("polygon")]
    paras = [p for p in paras if not any(_inter(p.box, _extent(b)) > .7 * _area(p.box) for b in balloons)]
    return keep, prose_owned, paras


class ProsePipeline(Pipeline):
    """Pipeline whose analysis hands prose regions over to the prose pass."""
    prose = None
    prose_font = "serif"   # "serif" or "sans": the family of the book's own prose type (translate_comic --prose-font)
    prose_mode = True   # translate_comic.render_page sends pages of this pipeline through process_page below

    def analyze(self, path):
        """Prose first, on the untouched page: find paragraphs, read them, keep those that read as running text.
        Those are erased from a copy of the page and the normal analysis runs on that copy, so the balloon pass
        never sees prose (no shared regions, no half-claimed blocks). The copy is returned as the page to render on;
        it keeps the original file name so reports and re-renders still point at the right page."""
        original = Image.open(path).convert("RGB")
        rgb = np.asarray(original)
        found, xh = find_prose(rgb)
        self.prose, self.prose_original, self.prose_rejected = ([], xh), rgb, []
        if not found:
            return super().analyze(path)
        paras = []
        for p in found:
            pt.read_paragraph(self, original, p)
            ok = looks_like_heading(p) if getattr(p, "heading", False) else pt.looks_like_prose(p)
            (paras if ok else self.prose_rejected).append(p)
        self.prose = (paras, xh)
        if not paras:
            return super().analyze(path)
        masked = rgb.copy()
        for p in paras:
            pt.erase(masked, rgb, p)
        with tempfile.TemporaryDirectory(prefix="prose_") as tmp:
            stand_in = Path(tmp) / Path(path).name
            Image.fromarray(masked).save(stand_in, format="PNG")
            image, report = super().analyze(stand_in)
            image = image.copy()
        report = copy.deepcopy(report)
        keep, owned, _ = split_analysis(report["bubbles"], paras, xh)     # leftovers of prose the eraser missed
        report["bubbles"] = keep
        report["prose_owned_regions"] = [_extent(b) for b in owned]
        return image, report


def process_page(input_path, output_path, pipeline, font_size=None):
    """translate_comic.process_page plus the prose pass. `pipeline` must be a ProsePipeline. The balloon pass renders
    on the page with the prose already erased; each paragraph is then translated and typeset there. A paragraph that
    cannot be translated or set gets its original pixels back."""
    report = balloon_page(input_path, output_path, pipeline, font_size)
    paras, xh = pipeline.prose
    rgb = pipeline.prose_original
    done = [dict(box=list(map(int, p.box)), lines=len(p.lines), text=p.text, status="not_prose")
            for p in pipeline.prose_rejected]
    if not paras:
        if done:
            report["prose"] = done
            write_json(Path(output_path).with_suffix(".json"), report)
        return report
    target = np.array(Image.open(output_path).convert("RGB"))
    for p in paras:
        status, size, font = "translated", None, None
        try:
            p.translation = pt.tidy(pipeline.translate(p.text))
            mask = pt.erase(target, rgb, p)                     # second pass: catches anything the first fill left
            colour = pt.ink_colour(rgb, p, mask)
            canvas = Image.fromarray(target)
            font, style = font_for(getattr(pipeline, "prose_font", "serif"), rgb, p)
            size = pt.typeset(canvas, p, p.translation, font, colour) if font else None
            if size is None:
                status = "layout_does_not_fit"
            else:
                target[:] = np.asarray(canvas)
        except Exception as exc:
            status = f"error: {exc}"
        if status != "translated":
            restore(target, rgb, p)
        done.append(dict(box=list(map(int, p.box)), lines=len(p.lines), text=p.text, translation=p.translation,
                         font=Path(font).name if status == "translated" else None, font_size=size, status=status))
    Image.fromarray(target).save(output_path, format="PNG")
    report["prose"] = done
    write_json(Path(output_path).with_suffix(".json"), report)
    print(f"  Prose: {sum(r['status'] == 'translated' for r in done)}/{len(paras)} paragraphs", flush=True)
    return report


def restore(target, original, para):
    """Put the original lettering of a paragraph back (its lines plus a small margin)."""
    pad = int(para.height * .3)
    H, W = original.shape[:2]
    for l in para.lines:
        x1, y1, x2, y2 = l.box
        x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
        target[y1:y2, x1:x2] = original[y1:y2, x1:x2]
