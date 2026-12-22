"""Render the complete executed notebook, including code, outputs and plots."""
import base64, io, re, sys, textwrap
from pathlib import Path
from html import escape
import matplotlib
import nbformat
from pygments.lexers import PythonLexer
from pygments import lex
from pygments.token import Token as T
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

source=Path(sys.argv[1] if len(sys.argv)>1 else 'AML_3061.ipynb')
book=nbformat.read(source,4)
fonts=Path(matplotlib.get_data_path())/'fonts/ttf'
for face,filename in [('Text','DejaVuSans'),('Bold','DejaVuSans-Bold'),
                      ('Mono','DejaVuSansMono')]:
    pdfmetrics.registerFont(TTFont(face,str(fonts/(filename+'.ttf'))))
pdfmetrics.registerFontFamily('Text',normal='Text',bold='Bold')
W,H=A4
x=42
w=W-2*x
out=Path(sys.argv[2] if len(sys.argv)>2 else 'AML_3061.pdf')
c=canvas.Canvas(str(out),pagesize=A4,pageCompression=1)
c.setTitle('AML52-EN  |  Traffic signs and ReLU geometry  |  3061')
c.setAuthor('Student 263061')
navy='#132F45'
teal='#08675F'
ink='#193447'
gray='#526679'
def colour(col):
    c.setFillColor(HexColor(col))

def heading(text,face,sz,xx,yy,col):
    colour(col)
    c.setFont(face,sz)
    c.drawString(xx,yy,text)

page=0
section='Overview'
def start():
    global page,y
    if page:c.showPage()
    page+=1
    heading('AML52-EN    /    ADVANCED MACHINE LEARNING','Bold',8,x,H-32,teal)
    c.setFont('Text',8)
    colour(gray)
    c.drawRightString(W-x,H-32,'TAKE-HOME  01     /     3061')
    c.setStrokeColor(HexColor('#C7D5DF'))
    c.line(x,H-42,W-x,H-42)
    c.line(x,38,W-x,38)
    heading('Traffic sign recognition and ReLU geometry','Text',8,x,23,gray)
    heading(f'{page:02}','Bold',9,W-x-13,23,navy)
    y=H-59

def room(h):
    if y-h<50:start()

def prose(s):
    global y,section
    for raw in s.splitlines():
        raw=raw.strip()
        if not raw:continue
        level=len(raw)-len(raw.lstrip('#'))
        plain=raw[level:].strip()
        if plain.startswith('Traffic sign recognition and the geometry'):
            level=4
        size=[9.3,20,15,12,12][level]
        line=size*1.45
        style=ParagraphStyle('custom',fontName='Bold' if level else 'Text',
             fontSize=size,leading=line,textColor=HexColor([ink,navy,navy,teal,teal][level]))
        plain_fmt=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',escape(plain)).replace('`','')
        p=Paragraph(plain_fmt,style)
        _,height=p.wrap(w,700)
        room(height+(90 if level else 8))
        if level in (1,2):
            if y<H-63:y-=7
            section=plain
            dest='part'+str(cell_no)
            c.bookmarkPage(dest)
            c.addOutlineEntry(plain,dest)
        y-=height
        p.drawOn(c,x,y)
        y-=7

def token_colour(tt):
    if tt in T.Comment:return '#52737E'
    if tt in T.String:return '#985116'
    if tt in T.Keyword:return '#69489C'
    if tt in T.Number:return '#1A5E97'
    if tt in T.Name.Function or tt in T.Name.Class or tt in T.Name.Builtin:return teal
    return '#152F43'

def listing(s,output=False):
    global y
    s=re.sub(r'\x1b\[[0-9;]*m','',s).expandtabs(4).rstrip()
    if not s:return
    sz=8.1 if output else 8.0
    lead=sz*1.36
    maxcols=int((w-22)/pdfmetrics.stringWidth('0','Mono',sz))
    rows=[]
    for l in s.splitlines():
        rows.extend(textwrap.wrap(l,maxcols,replace_whitespace=False,drop_whitespace=False,
                                  subsequent_indent='    ',break_on_hyphens=False) or [''])
    while rows:
        cap=int((y-50-13)/lead)
        if cap<min(5,len(rows)) or (len(rows)<=15 and cap<len(rows)):
            start()
            continue
        n=min(len(rows),cap)
        if 0<len(rows)-n<=3:n-=3
        if len(rows)>n and n>10 and not output:
            for k in range(n-1,max(n-9,5),-1):
                if not rows[k].strip() or rows[k].startswith(('def ','class ','    def ')):
                    n=k
                    break
        selected,rows=rows[:n],rows[n:]
        while rows and not rows[0].strip():rows.pop(0)
        h=lead*n+12
        colour('#EAF6F1' if output else '#F2F5F8')
        c.rect(x,y-h,w,h,stroke=0,fill=1)
        colour('#118575' if output else '#91AFC1')
        c.rect(x,y-h,2,h,stroke=0,fill=1)
        yy=y-6-sz
        for l in selected:
            xx=x+10
            if output:
                heading(l,'Mono',sz,xx,yy,'#07574F')
            else:
                for tt,t in lex(l,PythonLexer(stripnl=False,ensurenl=False)):
                    if t.strip():heading(t,'Mono',sz,xx,yy,token_colour(tt))
                    xx+=pdfmetrics.stringWidth(t,'Mono',sz)
            yy-=lead
        y-=h+8

def plot(data):
    global y
    pic=ImageReader(io.BytesIO(base64.b64decode(data)))
    pw,ph=pic.getSize()
    ratio=min(w/pw,595/ph)
    height,width=ph*ratio,pw*ratio
    if y-50<height and y-50>height*.85:
        width*=(y-50)/height
        height=y-50
    room(height)
    c.drawImage(pic,x+(w-width)/2,y-height,width,height,mask='auto')
    y-=height+11

start()
for cell_no,cell in enumerate(book.cells):
    if cell.cell_type=='markdown':
        prose(cell.source)
    else:
        listing(cell.source)
        pending=''
        for o in cell.outputs:
            if o.output_type=='error':raise RuntimeError(o.ename)
            if o.output_type=='stream':
                pending+=o.text
                continue
            listing(pending,True)
            pending=''
            if 'image/png' in o.data:plot(o.data['image/png'])
            elif 'text/plain' in o.data:listing(o.data['text/plain'],True)
        listing(pending,True)
c.save()
print(out,page,'pages')
