"""Find lettering outside detected balloons: captions without a frame, chapter titles, signs.

The bubble detectors only see balloons and framed narration boxes. This module takes OCR lines
found by a page-wide pass (Florence-2 <OCR_WITH_REGION> on overlapping tiles), drops lines that
belong to detected regions or are not text-like, groups the rest into blocks, and keeps blocks
that sit on clean paper (so sound effects painted over art are left alone).
"""
import re

import cv2
import numpy as np


def tiles(width, height, size=1024, overlap=160):
    """Overlapping tile boxes covering the page."""
    def starts(total):
        if total <= size:
            return [0]
        step = size - overlap
        out = list(range(0, total - size, step))
        out.append(total - size)
        return out
    return [(x, y, min(width, x + size), min(height, y + size)) for y in starts(height) for x in starts(width)]


def text_like(text):
    """Real words, not page numbers, lone symbols or OCR noise."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 4:
        return False
    if len(letters) < .5 * len(re.sub(r'\s', '', text)):
        return False
    words = re.findall(r'[^\W\d_]{2,}', text)
    return bool(words)


def quad_box(quad):
    xs, ys = quad[::2], quad[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def _inside_regions(center, regions, margin):
    for region in regions:
        poly = np.array(region['polygon'], np.float32)
        if cv2.pointPolygonTest(poly, (float(center[0]), float(center[1])), True) >= -margin:
            return True
    return False


def filter_lines(lines, regions):
    """Keep page-pass OCR lines that are text-like and not inside a detected region."""
    kept = []
    for line in lines:
        box = quad_box(line['quad'])
        height = box[3] - box[1]
        if height < 6 or not text_like(line['text']):
            continue
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        if _inside_regions(center, regions, margin=.5 * height):
            continue
        # Lettering already claimed by a region (found past its polygon) belongs to that region.
        if any(r.get('text_box') and r['text_box'][0] - height <= center[0] <= r['text_box'][2] + height
               and r['text_box'][1] - height <= center[1] <= r['text_box'][3] + height for r in regions):
            continue
        area = max(1., (box[2] - box[0]) * (box[3] - box[1]))
        if any(max(0, min(box[2], r['box'][2]) - max(box[0], r['box'][0])) *
               max(0, min(box[3], r['box'][3]) - max(box[1], r['box'][1])) > .4 * area for r in regions):
            continue
        kept.append(dict(line, box=box, height=height))
    # Overlapping tiles read the same line twice: keep the longer reading.
    kept.sort(key=lambda l: -len(l['text']))
    unique = []
    for line in kept:
        a = line['box']
        duplicate = False
        for other in unique:
            b = other['box']
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if smaller and inter / smaller > .5:
                duplicate = True
                break
        if not duplicate:
            unique.append(line)
    return unique


def _separated(gray, a, b):
    """True when a panel border or other long dark rule runs between two stacked lines."""
    if gray is None:
        return False
    top, bottom = (a, b) if a[3] <= b[1] else (b, a)
    h, w = gray.shape[:2]
    # Line boxes from OCR can reach past the page edge; clamp so the strips are never empty.
    y1, y2 = max(0, int(top[3])), min(h, int(bottom[1]))
    x1, x2 = max(0, int(max(a[0], b[0]))), min(w, int(min(a[2], b[2])))
    if y2 - y1 < 2 or x2 - x1 < 8:
        return False
    strip = gray[y1:y2, x1:x2]
    around = gray[max(0, int(top[1])):min(h, int(bottom[3])), x1:x2]
    if strip.size == 0 or around.size == 0:
        return False
    background = float(np.percentile(around, 85))
    dark_rows = (strip < background - 60).mean(axis=1)
    return bool((dark_rows > .6).any())


def group_lines(lines, gray=None):
    """Group lines of similar size that stack or sit side by side into text blocks."""
    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(lines):
        for j in range(i + 1, len(lines)):
            b = lines[j]
            ha, hb = a['height'], b['height']
            if not .55 <= ha / hb <= 1.8:
                continue
            h = max(ha, hb)
            A, B = a['box'], b['box']
            vertical_gap = max(B[1] - A[3], A[1] - B[3])
            horizontal_gap = max(B[0] - A[2], A[0] - B[2])
            x_overlap = min(A[2], B[2]) - max(A[0], B[0])
            stacked = vertical_gap <= 1.3 * h and (x_overlap > -.5 * h or
                                                   abs((A[0] + A[2]) / 2 - (B[0] + B[2]) / 2) < .5 * max(A[2] - A[0], B[2] - B[0]))
            same_row = vertical_gap < -.4 * h and horizontal_gap <= 1.5 * h
            if stacked and not same_row and _separated(gray, A, B):
                continue
            if stacked or same_row:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(lines)):
        groups.setdefault(find(i), []).append(lines[i])
    blocks = []
    for members in groups.values():
        box = [min(m['box'][0] for m in members), min(m['box'][1] for m in members),
               max(m['box'][2] for m in members), max(m['box'][3] for m in members)]
        height = float(np.median([m['height'] for m in members]))
        members.sort(key=lambda m: (m['box'][1], m['box'][0]))
        blocks.append(dict(box=box, height=height, lines=members, text=' '.join(m['text'] for m in members)))
    return blocks


def on_paper(image_rgb, box, inner=None, threshold=.72):
    """True when the lettering's surroundings are mostly flat light paper (caption, title, sign).

    `inner` is the text's own box; when given, only the margin around it is judged, because a
    tight box around a line of text is mostly ink by nature.
    """
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2GRAY)
    margin = np.ones(gray.shape, bool)
    if inner is not None:
        ix1, iy1, ix2, iy2 = (int(round(v)) for v in inner)
        margin[max(0, iy1 - y1):max(0, iy2 - y1), max(0, ix1 - x1):max(0, ix2 - x1)] = False
        if margin.sum() < 20:
            margin[:] = True
    background = float(np.percentile(gray, 85))
    if background < 120:
        return False
    ink = gray < background - 45
    ink = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near_paper = np.abs(gray.astype(float) - background) < 30
    # Art is shaded or coloured around the letters; lettering on paper is surrounded by paper and
    # by more lettering. Stacked caption lines make the margin ink-heavy, so ink alone is no test.
    saturation = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2HSV)[:, :, 1]
    colored = (saturation > 80) & ~ink
    return (float((near_paper | ink)[margin].mean()) >= threshold and float(ink[margin].mean()) < .85
            and float(colored[margin].mean()) < .2)


def display_lettering(height, dialogue_height):
    """Sound effects and title logos are lettered far larger than the page's dialogue."""
    return dialogue_height > 0 and height > 2.2 * dialogue_height


def block_region(block, size):
    """A region dict like the detector's, a padded rectangle around the block."""
    pad = max(4, int(.45 * block['height']))
    x1, y1, x2, y2 = block['box']
    x1, y1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    x2, y2 = min(size[0], int(x2 + pad)), min(size[1], int(y2 + pad))
    return dict(box=[x1, y1, x2, y2], confidence=0., detection='free-text',
                polygon=[[x1, y1], [x2 - 1, y1], [x2 - 1, y2 - 1], [x1, y2 - 1]],
                page_text=block['text'])
