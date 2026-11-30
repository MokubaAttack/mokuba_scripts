import torch
from safetensors.torch import (
	load_file,
	save_file
)

from ..common.icon import (
	green_icon,
	red_icon
)

eee="_get_vae"
	
def get_func(path,dtype,win=None):
	if win!=None:
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
	if path.endswith(".safetensors"):
		if dtype=="bf16":
			dtype=torch.bfloat16
		elif dtype=="fp16":
			dtype=torch.float16
		else:
			dtype=torch.float32
		key="first_stage_model."
		base_safe=path
		out=base_safe.replace(".safetensors","_vae.safetensors")
		try:
			state_dict=load_file(base_safe)
		except:
			if win==None:
				print("load error")
			else:
				win.set_icon(pngbase64=green_icon)
				win["info"+eee].update("load error")
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			return
		out_dict={}
		for k,w in state_dict.items():
			if k.startswith(key):
				k_out=k.replace(key,"")
				out_dict[k_out]=w.to(dtype)
		try:
			save_file(out_dict,out)
		except:
			if win==None:
				print("save error")
			else:
				win.set_icon(pngbase64=green_icon)
				win["info"+eee].update("save error")
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			return
		if win==None:
			print("fin")
		else:
			win.set_icon(pngbase64=green_icon)
			win["info"+eee].update("fin")
			for k in win.key_dict:
				if k.startswith("RUN"):
					win[k].Update(disabled=False)
	else:
		if win==None:
			print("support safetensors file only")
		else:
			win.set_icon(pngbase64=green_icon)
			win["info"+eee].update("support safetensors file only")
			for k in win.key_dict:
				if k.startswith("RUN"):
					win[k].Update(disabled=False)
