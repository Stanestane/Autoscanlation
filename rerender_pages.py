"""Re-erase and re-render chosen pages of an already translated archive, reusing their saved reports.

Each translated page has a JSON report next to its PNG with the detected regions, their OCR and the translation.
This script takes the original page and that report, re-reads only regions whose lettering reaches past their OCR
lines (missed words or lines), translates only text that is not in the translation cache yet, then erases and lays
out the text again with the current code. No detection and no full-page OCR, so it is much faster than a rerun.
It cannot find text the first run never detected (captions outside balloons, untranslated pages): rerun those.

Replaced PNG/JSON pairs are kept in <run folder>/_before_rerender/, and the run's CBZ is rebuilt.

Example:
  python rerender_pages.py "output/gui_runs/Ici Meme.cbr-1234abcd" "Z:/Comics/Ici Meme.cbr" --pages translated_012.jpg.json translated_015.jpg.json
  python rerender_pages.py RUN_FOLDER SOURCE_ARCHIVE --pages-file pages.txt --no-reread
"""
import argparse
import copy
import shutil
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

from comic_pipeline import Pipeline, ROOT, read_json
from translate_comic import IMAGE_EXTENSIONS, make_pipeline, render_page

RENDER_FIELDS = ('status', 'translation', 'rendered_lines', 'font_size', 'cleaning', 'error')


class ReusePipeline(Pipeline):
    """A pipeline whose analyze() returns the saved regions of the current page instead of detecting again."""
    report = None
    reread = True

    def analyze(self, path):
        with Image.open(path) as source:
            image = source.convert('RGB')
        report = copy.deepcopy(self.report)
        for bubble in report['bubbles']:
            for field in RENDER_FIELDS:
                bubble.pop(field, None)
        for field in ('output', 'summary'):
            report.pop(field, None)
        if self.reread:
            self.extend_regions(image, report['bubbles'])
        return image, report

    def _ocr_masked(self, image, box, keep, num_beams=3):
        self.load_models()   # models load only if some region actually needs re-reading
        return super()._ocr_masked(image, box, keep, num_beams)


def extract(archive, destination):
    import patoolib
    patoolib.extract_archive(str(Path(archive).resolve()), outdir=str(destination), verbosity=-1)
    pages = {}
    for path in Path(destination).rglob('*'):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and '__MACOSX' not in path.parts:
            pages.setdefault(path.name, path)
    return pages


def rebuild_cbz(run_dir):
    run_dir = Path(run_dir)
    for cbz in run_dir.glob('*_[[]*[]].cbz'):
        stage = run_dir / cbz.name.rsplit('_[', 1)[0]
        temporary = cbz.with_suffix('.cbz.tmp')
        with zipfile.ZipFile(cbz) as old, zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as new:
            for info in old.infolist():
                on_disk = stage / info.filename
                if Path(info.filename).name.startswith('translated_') and on_disk.is_file():
                    new.write(on_disk, info.filename)
                else:
                    new.writestr(info, old.read(info))
        with zipfile.ZipFile(temporary) as check:
            if check.testzip() is not None:
                raise IOError(f'Rebuilt archive failed its integrity check: {temporary}')
        temporary.replace(cbz)
        print(f'Rebuilt {cbz}', flush=True)


def rerender(run_dir, source_archive, pages, pipeline):
    run_dir = Path(run_dir)
    backup = run_dir / '_before_rerender'
    reports = {p.name: p for p in run_dir.rglob('translated_*.json') if backup not in p.parents}
    missing = [p for p in pages if p not in reports]
    if missing:
        raise SystemExit(f'No report for: {", ".join(missing)}')
    with tempfile.TemporaryDirectory(prefix='comic_rerender_') as temporary:
        sources = extract(source_archive, temporary)
        for index, name in enumerate(pages, 1):
            report_path = reports[name]
            report = read_json(report_path)
            png = report_path.with_suffix('.png')
            kept = backup / report_path.relative_to(run_dir)
            kept.parent.mkdir(parents=True, exist_ok=True)
            if not kept.exists():   # keep the first version only, so repeated reruns never overwrite it
                shutil.copy2(report_path, kept)
                shutil.copy2(png, kept.with_suffix('.png'))
            print(f'[{index}/{len(pages)}] {name}', flush=True)
            if isinstance(pipeline, ReusePipeline):
                pipeline.report = report
            render_page(sources[report['source']], png, pipeline)
    rebuild_cbz(run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path, help='Output folder of the earlier run (holds the CBZ and page reports)')
    parser.add_argument('source', type=Path, help='The original CBZ/CBR that was translated')
    parser.add_argument('--pages', nargs='*', default=[], help='Report names, e.g. translated_012.jpg.json')
    parser.add_argument('--pages-file', type=Path, help='Text file with one report name per line')
    parser.add_argument('--no-reread', action='store_true', help='Only erase and render; never run OCR')
    parser.add_argument('--full', action='store_true',
                        help='Run the whole pipeline (detection, OCR, free text) on the chosen pages instead of '
                             'reusing their reports')
    parser.add_argument('--prose', action='store_true',
                        help='With --full: also translate book-type prose paragraphs (see translate_comic.py --prose)')
    parser.add_argument('--prose-font', choices=('serif', 'sans'), default='serif',
                        help="With --prose: the family of the book's prose type")
    parser.add_argument('--source-lang', default='auto')
    parser.add_argument('--target-lang', default='en')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'output/.cache/gui')
    args = parser.parse_args()
    pages = list(args.pages)
    if args.pages_file:
        pages += [line.strip() for line in args.pages_file.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not pages:
        parser.error('Give pages with --pages or --pages-file')
    if args.prose and not args.full:
        parser.error('--prose needs --full: prose paragraphs are found by a fresh analysis of the page')
    if args.full:
        pipeline = make_pipeline(args.cache_dir, args.source_lang, args.target_lang, prose=args.prose,
                                 prose_font=args.prose_font)
    else:
        pipeline = ReusePipeline(args.cache_dir, args.source_lang, args.target_lang)
        pipeline.reread = not args.no_reread
    rerender(args.run_dir, args.source, pages, pipeline)


if __name__ == '__main__':
    main()
