import torch
from PIL import Image

from ..common.upscaler import mokuup
from ..common.icon import (
	green_icon,
	red_icon
)

eee="_imgup"

def up_func(path,up_path,win=None):
	if win!=None:
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].update(disabled=True)
	if torch.cuda.is_available():
		d="cuda"
	elif torch.backends.mps.is_available():
		d="mps"
	elif torch.xpu.is_available():
		d="xpu"
	else:
		d="cpu"
	try:
		up=mokuup(up_path,d)
		s=up.get_scale()
		img=Image.open(path)
		x,y=img.size
		x=s*x
		y=s*y
		img=up.run(img,x,y)
		if path.endswith(".jpg"):
			out_path=path.replace(".jpg","_x"+str(s)+".jpg")
			img.save(out_path, 'JPEG' ,quality=85)
		else:
			out_path=path.replace(".png","_x"+str(s)+".png")
			img.save(out_path, "PNG")
		try:
			win["info"+eee].update("fin")
			win.set_icon(pngbase64=green_icon)
			for k in win.key_dict:
				if k.startswith("RUN"):
					win[k].update(disabled=False)
		except:
			pass
	except:
		try:
			win["info"+eee].update("error")
			win.set_icon(pngbase64=green_icon)
			for k in win.key_dict:
				if k.startswith("RUN"):
					win[k].update(disabled=False)
		except:
			pass