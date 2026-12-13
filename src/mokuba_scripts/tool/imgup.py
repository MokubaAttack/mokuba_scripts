import torch
from PIL import Image
import os

from ..common.upscaler import mokuup
from ..common.func import log_time

eee="_imgup"

def up_func(path,up_path,win=0):
	log=log_time("imgup")
	log.stamp(com="start")

	if torch.cuda.is_available():
		d="cuda"
	elif torch.backends.mps.is_available():
		d="mps"
	elif torch.xpu.is_available():
		d="xpu"
	else:
		d="cpu"

	log.stamp("load : "+up_path)
	if win==1:
		print("gui:load : "+os.path.basename(up_path))
	up=mokuup(up_path,d)
	s=up.get_scale()
	img=Image.open(path)
	x,y=img.size
	x=s*x
	y=s*y
	log.stamp("upscale")
	if win==1:
		print("gui:upscale")
	img=up.run(img,x,y)
	if path.endswith(".jpg"):
		out_path=path.replace(".jpg","_x"+str(s)+".jpg")
		img.save(out_path, 'JPEG' ,quality=85)
	else:
		out_path=path.replace(".png","_x"+str(s)+".png")
		img.save(out_path, "PNG")

	log.stamp(com="end")
