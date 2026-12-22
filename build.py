from pathlib import Path
import nbformat as nb
book = nb.v4.new_notebook(metadata={'kernelspec':dict(name='python3', display_name='Python 3',language='python')})
for part in sorted(Path('src').glob('*.py')):
    for i, block in enumerate(part.read_text().split('# %%\n')):
        block = block.strip()
        if not block: continue
        md = block.startswith('# md\n')
        new = nb.v4.new_markdown_cell if md else nb.v4.new_code_cell
        cell = new(block[5:] if md else block)
        cell.id = f'section-{part.stem}-{i}'
        if not md: compile(block,str(part),'exec')
        book.cells.append(cell)
nb.write(book,'AML_3061.ipynb')
