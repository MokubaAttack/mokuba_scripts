import torch
from safetensors.torch import (
	load_file,
	save_file
)

from ..common.icon import (
	green_icon,
	red_icon
)

acc={
	"fp16" : torch.float16,
	"bf16" : torch.bfloat16,
	"fp8_e4m3" : torch.float8_e4m3fn,
	"fp8_e5m2" : torch.float8_e5m2,
}

choices=[
	"fp8_e4m3","fp8_e5m2","fp16","bf16"
]

eee="_accuracy"

def change_func(path,t,win=None):
	if win!=None:
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
	try:
		if not(t in choices):
			t="fp16"
		a=acc[t]
		sd=load_file(path)
		for k,w in sd.items():
			sd[k]=w.to(a)
		out_path=path.replace(".safetensors","_"+t+".safetensors")
		save_file(sd,out_path)
		if win!=None:
			win["info"+eee].update("fin")
			win.set_icon(pngbase64=green_icon)
			for k in win.key_dict:
				if k.startswith("RUN"):
					win[k].Update(disabled=False)
		else:
			print("fin")
	except:
		if win!=None:
			win["info"+eee].update("error")
			win.set_icon(pngbase64=green_icon)
			for k in win.key_dict:
				if k.startswith("RUN"):
					win[k].Update(disabled=False)
		else:
			print("error")
