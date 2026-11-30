"""Regression tests for full-extent lettering removal and free-text grouping (no models)."""
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import free_text
from text_extent import nested_regions, text_extent

FONT = Path(__file__).parent / 'fonts/animeace2_reg.otf'


def font(size):
    try:
        return ImageFont.truetype(str(FONT), size)
    except OSError:
        return ImageFont.load_default(size=size)


def balloon_page():
    """A closed balloon with three lines; OCR boxes cover only the first two."""
    image = Image.new('RGB', (600, 400), 'white')
    draw = ImageDraw.Draw(image)
    draw.ellipse((100, 60, 500, 340), outline='black', width=4)
    f = font(28)
    lines = ['HELLO THERE', 'HOW ARE YOU', 'TODAY FRIEND']
    quads = []
    for i, line in enumerate(lines):
        y = 130 + i * 44
        draw.text((185, y), line, font=f, fill='black')
        b = draw.textbbox((185, y), line, font=f)
        quads.append([b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]])
    box = [140, 90, 460, 310]
    polygon = [[160, 110], [440, 110], [440, 270], [160, 270]]   # tight detector polygon
    rel = [[v - (box[0] if k % 2 == 0 else box[1]) for k, v in enumerate(q)] for q in quads[:2]]
    bubble = dict(box=box, polygon=polygon,
                  ocr=dict(text='HELLO THERE HOW ARE YOU', line_height=28.,
                           regions=[dict(text=lines[i], quad=rel[i]) for i in range(2)]))
    return image, bubble, quads


class TextExtentTests(unittest.TestCase):
    def test_closed_balloon_takes_missed_line_and_keeps_outline(self):
        image, bubble, quads = balloon_page()
        extent = text_extent(image, bubble)
        self.assertTrue(extent['closed'])
        wx1, wy1 = extent['window'][:2]
        third = quads[2]
        region = extent['text'][third[1] - wy1:third[5] - wy1, third[0] - wx1:third[2] - wx1]
        self.assertGreater(region.sum(), 50, 'missed third line was not taken')
        self.assertGreater(extent['uncovered'], .2)
        # The balloon outline (left edge of the ellipse) must not be selected.
        self.assertEqual(int(extent['text'][200 - wy1, 100 - wx1:106 - wx1].sum()), 0)

    def test_open_region_keeps_thick_art_beside_text(self):
        image = Image.new('RGB', (600, 300), 'white')
        draw = ImageDraw.Draw(image)
        f = font(26)
        draw.text((60, 120), 'CAPTION TEXT', font=f, fill='black')
        b = draw.textbbox((60, 120), 'CAPTION TEXT', font=f)
        draw.ellipse((b[2] + 12, b[1] - 2, b[2] + 50, b[3] + 2), fill='black')   # solid art blob on the line
        box = [b[0] - 6, b[1] - 6, b[2] + 6, b[3] + 6]
        quad = [b[0] - box[0], b[1] - box[1], b[2] - box[0], b[1] - box[1],
                b[2] - box[0], b[3] - box[1], b[0] - box[0], b[3] - box[1]]
        bubble = dict(box=box, polygon=[[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
                      ocr=dict(text='CAPTION TEXT', line_height=26., regions=[dict(text='CAPTION TEXT', quad=quad)]))
        extent = text_extent(image, bubble)
        wx1, wy1 = extent['window'][:2]
        blob_center = (b[2] + 31 - wx1, (b[1] + b[3]) // 2 - wy1)
        self.assertEqual(int(extent['text'][blob_center[1], blob_center[0]]), 0, 'solid art blob was taken as text')
        self.assertGreater(int(extent['text'].sum()), 200)

    def test_nested_fragment_is_dropped(self):
        big = dict(box=[0, 0, 300, 200], polygon=[[0, 0], [300, 0], [300, 200], [0, 200]],
                   ocr=dict(regions=[dict(text='A', quad=[10, 10, 50, 10, 50, 30, 10, 30])]))
        fragment = dict(box=[200, 120, 260, 220], polygon=[[200, 120], [260, 120], [260, 220], [200, 220]],
                        ocr=dict(regions=[dict(text='pas', quad=[5, 5, 40, 5, 40, 25, 5, 25])]))
        self.assertEqual(nested_regions([big, fragment]), {1})


class FreeTextTests(unittest.TestCase):
    def test_text_like(self):
        self.assertTrue(free_text.text_like('Chapitre 1'))
        self.assertFalse(free_text.text_like('39'))
        self.assertFalse(free_text.text_like('?!'))

    def test_filter_and_group(self):
        region = dict(box=[0, 0, 200, 200], polygon=[[0, 0], [200, 0], [200, 200], [0, 200]])
        lines = [dict(text='inside balloon', quad=[20, 20, 150, 20, 150, 40, 20, 40]),
                 dict(text='Chapitre 1', quad=[300, 300, 420, 300, 420, 322, 300, 322]),
                 dict(text='LE PAYS CLOS', quad=[290, 330, 440, 330, 440, 354, 290, 354]),
                 dict(text='Chapitre 1', quad=[301, 301, 419, 301, 419, 321, 301, 321]),
                 dict(text='21', quad=[340, 900, 360, 900, 360, 915, 340, 915])]
        kept = free_text.filter_lines(lines, [region])
        self.assertEqual(sorted(l['text'] for l in kept), ['Chapitre 1', 'LE PAYS CLOS'])
        blocks = free_text.group_lines(kept)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]['text'], 'Chapitre 1 LE PAYS CLOS')

    def test_tiles_cover_page(self):
        boxes = free_text.tiles(1600, 2200)
        covered = np.zeros((2200, 1600), bool)
        for x1, y1, x2, y2 in boxes:
            covered[y1:y2, x1:x2] = True
        self.assertTrue(covered.all())


if __name__ == '__main__':
    unittest.main()
