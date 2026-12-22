"""Append the student's original scan files without modifying the notebook export."""
from pathlib import Path
import sys, shutil, tempfile, subprocess, re
from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

def page_count(p):
    txt = subprocess.check_output(['pdfinfo',str(p)]).decode()
    return int(re.search(r'^Pages:\s+(\d+)', txt,re.MULTILINE).group(1))

def add_scans(base,scans,output):
    if not scans:
        raise ValueError('В папке Part_A нет сканов. Добавьте PDF, JPG или PNG.')
    if output.exists():
        raise FileExistsError('Готовый файл уже существует. Сначала переименуйте его.')
    if not shutil.which('pdfunite') or not shutil.which('pdfinfo'):
        raise RuntimeError('Для объединения нужен Poppler с pdfunite и pdfinfo.')
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        parts = [base]
        for i,path in enumerate(scans):
            if path.suffix.lower()=='.pdf':
                parts.append(path)
                continue
            pdf = work/f'{i:03d}.pdf'
            with Image.open(path) as original:
                im = ImageOps.exif_transpose(original).convert('RGB')
                w,h = A4 if im.width<=im.height else landscape(A4)
                factor = min((w-32)/im.width,(h-32)/im.height)
                u,v = im.width*factor,im.height*factor
                c = canvas.Canvas(str(pdf),pagesize=(w,h))
                c.drawImage(ImageReader(im),(w-u)/2,(h-v)/2,u,v)
                c.showPage()
                c.save()
            parts.append(pdf)
        dest = work/'combined.pdf'
        count = sum(page_count(p) for p in parts)
        subprocess.run(['pdfunite',*map(str,parts),str(dest)],check=True)
        if page_count(dest)!=count:
            raise RuntimeError('Не совпало число страниц.')
        dest.rename(output)
        print(f'Готово. Страниц {count}. Файл {output}')

if __name__=='__main__':
    root = Path(__file__).resolve().parent
    folder = root/'Part_A'
    folder.mkdir(exist_ok=True)
    scans = sorted(p for p in folder.iterdir() if not p.name.startswith('.')
                   and p.suffix.lower() in {'.jpg','.jpeg','.png','.pdf'})
    for p in scans:
        print(p.name)
    add_scans(root/'AML_3061.pdf',scans,root/'AML_3061_with_A.pdf')
