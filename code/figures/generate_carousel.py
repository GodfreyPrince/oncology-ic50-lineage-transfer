from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import textwrap
F=Path(__file__).resolve().parent/'carousel';F.mkdir(exist_ok=True)
slides=[('Does RNA prediction transfer to unseen cancer types?','20 drugs','We compared two ways of testing drug sensitivity predictions in 642 cancer cell lines across 16 lineages.'),('What changes when a whole lineage is held out?','0.613 → 0.526','Pooled Pearson r fell for all 20 drugs when we switched from random folds to leaving out each lineage in turn.'),('Now compare cell lines within the same lineage.','0.352 → 0.346','The average within-lineage correlation barely changed. Pooling different tissues answers a different question.'),('Does RNA beat a simple mutation proxy?','15 of 20','RNA had higher pooled r for every drug. Paired 95% intervals excluded zero for 15. These exploratory intervals are not adjusted for multiple comparisons.'),('Dabrafenib shows why the metric matters.','0.184 vs 0.390','Where both varied within a lineage, BRAF scored higher than RNA on average. The pooled ranking was reversed.'),('What this does not tell us','Cell lines ≠ patients','The outcome was log IC50 in a laboratory assay. Our mutation flags were research proxies, not clinical tests. Treatment decisions need patient evidence.')]
for i,(title,value,body) in enumerate(slides,1):
 im=Image.new('RGB',(1080,1350),'#102944');d=ImageDraw.Draw(im)
 def draw(y,t,size,bold=False,c='#f5f4ef'):
  font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size);line=''
  for word in t.split()+[None]:
   if word is None or d.textlength(line+' '+word,font)>930:
    d.text((72,y),line,font=font,fill=c);y+=int(size*1.32);line=''
   if word:line=(line+' '+word).strip()
  return y
 draw(75,f'ONCOLOGY     /     PAPER 08                                      0{i}  /  06',28,True,'#8ee3d1');assert draw(205,title,62,True)<560;draw(586,value,74,True,'#8ee3d1');assert draw(778,body,39)<1180;d.line((72,1190,1008,1190),fill='#8ee3d1',width=2);draw(1230,'Godfrey Prince    /    GDSC2 × DepMap 24Q4    /    In vitro',28);im.save(F/f'slide_{i:02}.png')
