"""Find the full extent of lettering around a detected region.

Detection polygons and OCR line boxes often miss parts of the lettering: words past the
polygon edge, a last line the OCR skipped, bold words in a larger size. This module finds the
light container that holds the text (the real balloon or caption box), then grows the text
selection from the OCR lines to every neighbouring lettering-sized stroke inside it.
"""
import cv2
import numpy as np


def _window(box, size, line_height):
    x1, y1, x2, y2 = box
    grow = int(max(6 * line_height, 0.2 * max(x2 - x1, y2 - y1), 24))
    return (max(0, x1 - grow), max(0, y1 - grow), min(size[0], x2 + grow), min(size[1], y2 + grow))


def _fill_holes(mask):
    """`mask` plus every pixel it encloses (not reachable from the border through non-mask pixels)."""
    h, w = mask.shape
    outside = np.ones((h + 2, w + 2), np.uint8)
    outside[1:-1, 1:-1] = (mask == 0).astype(np.uint8)
    flood = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(outside, flood, (0, 0), 2)
    reachable = outside[1:-1, 1:-1] == 2
    return ((mask > 0) | ~reachable).astype(np.uint8)


def _quads_mask(shape, bubble, offset):
    """OCR line quads of `bubble` (stored relative to its box) drawn in window coordinates."""
    mask = np.zeros(shape, np.uint8)
    ox, oy = bubble['box'][0] - offset[0], bubble['box'][1] - offset[1]
    for region in bubble.get('ocr', {}).get('regions', []):
        quad = np.round(np.array(region['quad'], float).reshape(4, 2) + [ox, oy]).astype(np.int32)
        cv2.fillPoly(mask, [quad], 1)
    return mask


def text_extent(image, bubble, others=(), grow_closed=2.0, grow_open=1.15, max_height=3.2):
    """Return the lettering that belongs to `bubble`, in a window around its box.

    image: PIL image or RGB array of the untouched page.
    others: other regions on the page; their OCR lines are never taken.
    Result keys: window (page box), text (uint8 mask), area (layout mask), closed,
    uncovered (share of text pixels outside the OCR lines), text_box (page box or None).
    """
    rgb = image if isinstance(image, np.ndarray) else np.asarray(image.convert('RGB'))
    height, width = rgb.shape[:2]
    line_height = max(6.0, float(bubble.get('ocr', {}).get('line_height') or 14))
    wx1, wy1, wx2, wy2 = _window(bubble['box'], (width, height), line_height)
    gray = cv2.cvtColor(np.ascontiguousarray(rgb[wy1:wy2, wx1:wx2]), cv2.COLOR_RGB2GRAY)
    shape = gray.shape
    polygon = np.zeros(shape, np.uint8)
    cv2.fillPoly(polygon, [np.round(np.array(bubble['polygon'], float)).astype(np.int32) - [wx1, wy1]], 1)
    inner = cv2.erode(polygon, np.ones((3, 3), np.uint8))
    if not inner.any():
        inner = polygon
    if not inner.any():
        return None
    background = float(np.percentile(gray[inner > 0], 80))
    dark = (gray < background - 30).astype(np.uint8)
    polygon_area = max(1, int(polygon.sum()))
    container = filled = None
    closed = False
    # Balloon outlines often have hairline gaps or meet a panel border; seal small gaps before
    # deciding the container is open, so the text inside can be taken safely.
    for seal in (1, 5, 9):
        barrier = cv2.dilate(dark, np.ones((seal, seal), np.uint8)) if seal > 1 else dark
        light = ((gray >= background - 45) & (barrier == 0)).astype(np.uint8)
        count, labels = cv2.connectedComponents(light, connectivity=4)
        votes = np.bincount(labels[inner > 0].ravel(), minlength=count)
        votes[0] = 0
        if votes.max() == 0:
            continue
        candidate = (labels == votes.argmax()).astype(np.uint8)
        touches_edge = candidate[0].any() or candidate[-1].any() or candidate[:, 0].any() or candidate[:, -1].any()
        if container is None:
            container = candidate
        if not touches_edge:
            cand_filled = _fill_holes(candidate)
            share = float((cand_filled & polygon).sum()) / polygon_area
            if share >= .6 and cand_filled.sum() <= 4 * polygon_area:
                container, filled, closed = candidate, cand_filled, True
                break
    if container is None:
        return None
    if filled is None:
        filled = _fill_holes(container)
    own = _quads_mask(shape, bubble, (wx1, wy1))
    foreign = np.zeros(shape, np.uint8)
    shared = False
    for other in others:
        if other is not bubble and other.get('ocr'):
            foreign |= _quads_mask(shape, other, (wx1, wy1))
            other_poly = np.zeros(shape, np.uint8)
            cv2.fillPoly(other_poly, [np.round(np.array(other['polygon'], float)).astype(np.int32) - [wx1, wy1]], 1)
            if other_poly.any() and (filled & other_poly).sum() > .15 * other_poly.sum():
                shared = True   # two balloons joined into one container: stay near our own polygon
    limited = not closed or shared
    candidates = (dark & filled & (1 - container)).astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    if n <= 1:
        return dict(window=(wx1, wy1, wx2, wy2), text=np.zeros(shape, np.uint8), area=polygon,
                    closed=closed, uncovered=0.0, text_box=None, background=background)
    x, y, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    touches = (x == 0) | (y == 0) | (x + w >= shape[1]) | (y + h >= shape[0])
    own_hits = np.bincount(comp[own > 0].ravel(), minlength=n)
    foreign_hits = np.bincount(comp[foreign > 0].ravel(), minlength=n)
    allowed = (h <= max_height * line_height) & ~touches & ~((foreign_hits > own_hits) & (foreign_hits > 0))
    near = None
    if limited:
        # Open container (page background, art): only strokes that sit mostly within about one
        # line height of the detected region are lettering we can safely claim.
        reach_px = max(3, int(round(line_height)))
        near = cv2.dilate(polygon, np.ones((2 * reach_px + 1,) * 2, np.uint8))
        inside_near = np.bincount(comp[near > 0].ravel(), minlength=n)
        allowed &= inside_near >= 0.7 * stats[:, 4]
    allowed[0] = False
    selected = allowed & (own_hits > 0)
    reach = (grow_open if limited else grow_closed) * line_height
    inside = candidates > 0
    # Pen width: lettering has a consistent stroke thickness; solid art shapes (a black nose,
    # hair, shadows) are much thicker. Half-thickness = largest distance to the stroke edge.
    half = cv2.distanceTransform(candidates, cv2.DIST_L2, 3)
    thickness = np.zeros(n, np.float32)
    np.maximum.at(thickness, comp[inside], half[inside])
    seed_thickness = float(np.median(thickness[selected])) if selected.any() else 2.
    thin_enough = thickness <= 1.8 * seed_thickness + 1.0
    if limited:
        # Only outside a closed balloon: bold words inside a balloon are lettering, not art.
        allowed &= thin_enough | selected
    on_paper = None
    if limited:
        # Share of each stroke's surroundings that is clean paper; lettering sits on paper,
        # art strokes usually touch other ink or shading.
        size_allowed = ((h <= max_height * line_height) & ~touches & ~((foreign_hits > own_hits) & (foreign_hits > 0))
                        & thin_enough)
        size_allowed[0] = False
        ring = cv2.dilate(candidates, np.ones((5, 5), np.uint8)) & (1 - candidates)
        ring_comp = cv2.dilate(comp.astype(np.float32), np.ones((5, 5), np.uint8)).astype(np.int32)
        ring_total = np.bincount(ring_comp[ring > 0].ravel(), minlength=n)
        ring_paper = np.bincount(ring_comp[(ring > 0) & (container > 0)].ravel(), minlength=n)
        on_paper = ring_paper >= .85 * np.maximum(1, ring_total)
    for _ in range(40):
        mask = selected[comp]
        distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
        nearest = np.full(n, np.inf)
        np.minimum.at(nearest, comp[inside], distance[inside])
        grow = allowed & ~selected & (nearest <= reach)
        if limited:
            # Same-line continuation: a stroke on the baseline of selected lettering, of similar
            # height, on clean paper and within a few letter widths of that line's end.
            sel_idx = np.nonzero(selected)[0]
            letter_h = float(np.median(h[sel_idx])) if len(sel_idx) else line_height
            pending = np.nonzero(size_allowed & ~selected & ~grow & on_paper & (nearest <= 3 * line_height))[0]
            for c in pending:
                tiny = h[c] < .35 * letter_h and w[c] <= .6 * letter_h   # dots, commas, accents
                if not tiny and not (.35 * letter_h <= h[c] <= 2.2 * letter_h):
                    continue
                top, bottom = y[c], y[c] + h[c]
                overlap = np.minimum(bottom, y[sel_idx] + h[sel_idx]) - np.maximum(top, y[sel_idx])
                same_line = overlap >= .6 * np.minimum(h[c], h[sel_idx])
                gap = np.maximum(x[sel_idx] - (x[c] + w[c]), x[c] - (x[sel_idx] + w[sel_idx]))
                if np.any(same_line & (gap <= (1.0 if tiny else 2.5) * line_height)):
                    grow[c] = True
        if not grow.any():
            break
        selected |= grow
    text = selected[comp].astype(np.uint8)
    # Same guarantee as the original cleaner: ink inside this region's own OCR lines is always
    # lettering, even when its stroke joins the balloon outline or is a bold word.
    own_lines = cv2.dilate(own, np.ones((3, 3), np.uint8)) & (1 - (foreign & (1 - own)))
    # Letters that touch the balloon outline are not enclosed by it, so inside a closed balloon the
    # detector polygon also counts as inside.
    inside_region = polygon if limited else (filled | polygon)
    text |= (dark & own_lines & inside_region).astype(np.uint8)
    if not text.any():
        return dict(window=(wx1, wy1, wx2, wy2), text=text, area=polygon,
                    closed=closed, uncovered=0.0, text_box=None, background=background)
    covered = cv2.dilate(own, np.ones((5, 5), np.uint8))
    total = int(text.sum())
    uncovered = float((text & (1 - covered)).sum()) / max(1, total)
    ys, xs = np.nonzero(text)
    text_box = [int(xs.min()) + wx1, int(ys.min()) + wy1, int(xs.max()) + 1 + wx1, int(ys.max()) + 1 + wy1]
    if not limited:
        area = cv2.erode(filled, np.ones((3, 3), np.uint8))
    else:
        pad = max(3, int(0.3 * line_height))
        box_mask = np.zeros(shape, np.uint8)
        cv2.rectangle(box_mask, (text_box[0] - wx1 - pad, text_box[1] - wy1 - pad),
                      (text_box[2] - wx1 + pad, text_box[3] - wy1 + pad), 1, -1)
        paper = container | cv2.dilate(text, np.ones((5, 5), np.uint8))
        # Outside a closed balloon the translation may only go on the paper the lettering sits on,
        # never over panel borders or art inside the (rectangular) detected area.
        bounds = polygon | (box_mask & near)
        area = bounds & paper
        # Anti-aliased letter edges are neither paper nor ink and leave holes that would split the
        # layout into fragments; close them within the bounds.
        k = max(3, int(.5 * line_height)) | 1
        area = _fill_holes(cv2.morphologyEx(area, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))) & bounds
    return dict(window=(wx1, wy1, wx2, wy2), text=text, area=area, closed=closed,
                uncovered=uncovered, text_box=text_box, background=background, filled=filled,
                container=container, line_height=line_height, shared=shared,
                limit=None if limited else (filled | polygon))


def nested_regions(bubbles, share=.6):
    """Indexes of regions whose OCR lines lie mostly inside a larger region's polygon.

    Detectors sometimes return a fragment (a tail, half a balloon) next to the full balloon.
    The fragment's OCR repeats words the full region already read; rendering both stacks two
    translations, and the fragment's words block the full region's cleanup.
    """
    def area(b):
        x1, y1, x2, y2 = b['box']
        return (x2 - x1) * (y2 - y1)
    drop = set()
    for i, small in enumerate(bubbles):
        regions = small.get('ocr', {}).get('regions', [])
        if not regions:
            continue
        ox, oy = small['box'][0], small['box'][1]
        centers = [(float(np.mean(r['quad'][::2])) + ox, float(np.mean(r['quad'][1::2])) + oy) for r in regions]
        for j, big in enumerate(bubbles):
            if j == i or area(big) <= area(small) or j in drop:
                continue
            poly = np.array(big['polygon'], np.float32)
            inside = sum(cv2.pointPolygonTest(poly, c, False) >= 0 for c in centers)
            if inside >= share * len(centers):
                drop.add(i)
                break
    return drop
