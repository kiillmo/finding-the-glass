import sys,glob,os
from PIL import Image,ImageDraw
src,dst=sys.argv[1:3]; W=int(sys.argv[3]) if len(sys.argv)>3 else 300; fs=sorted(glob.glob(src+'/*.jpg')); n=len(fs); cols=min(5,n); rows=-(-n//cols)
ims=[Image.open(f).convert('RGB') for f in fs]; hs=[int(W*i.height/i.width) for i in ims]; H=max(hs)+18
M=Image.new('RGB',(cols*W,rows*H),'white'); d=ImageDraw.Draw(M)
for k,(f,i,h) in enumerate(zip(fs,ims,hs)):
    x,y=(k%cols)*W,(k//cols)*H; M.paste(i.resize((W,h)),(x,y+18)); d.text((x+3,y+3),os.path.basename(f)[:45],fill='black')
M.save(dst,quality=85); print(M.size)
