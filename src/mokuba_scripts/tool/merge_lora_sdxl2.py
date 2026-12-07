import torch
import os
from safetensors.torch import save_file
import re
import math

from ..common.diff2 import diff2sdxl
from ..common.dl import dlc
from ..common.icon import (
	green_icon,
	red_icon
)
from ..common.func import str_to_dtype
from .. import cache_dir

eee="_merge_lora_sdxl2"

def mergelora(
	loras=[],
	weights=[],
	precision="float",
	save_precision="fp16",
	device=None,
	save_to=None,
	meta_dict=None,
	dof=False,
	win=None,
	token="",
):
	if win!=None:
		win.set_icon(pngbase64=red_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=True)
	if len(loras) != len(weights):
		try:
			win["info"+eee].update("number of models must be equal to number of ratios.")
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
		except:
			print("number of models must be equal to number of ratios.")
		return

	merge_dtype = str_to_dtype(precision)
	save_dtype = str_to_dtype(save_precision)

	sds=[]
	keys=[]
	safe_folder=save_to.removesuffix(os.path.basename(save_to))
	box=diff2sdxl()
	for i in range(len(loras)):
		lora=str(loras[i])
		m=re.match(r"[0-9]+$",lora)
		if m!=None:
			ver_id=lora
			lora=safe_folder+lora+".safetensors"
			loras[i]=lora
			if token=="":
				try:
					win["info"+eee].update("civitai token doesn't input.")
					win.set_icon(pngbase64=green_icon)
					for k1 in win.key_dict:
						if k1.startswith("RUN"):
							win[k1].Update(disabled=False)
				except:
					print("civitai token doesn't input.")
				return
			dlc(ver_id,lora,token)
		sd=box.lora(lora)
		if sd=={}:
			try:
				win["info"+eee].update(os.path.basename(lora)+" isn't supported.")
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
			except:
				print(os.path.basename(lora)+" isn't supported.")
			return
		sds.append(sd)
		keys=keys+list(sd)

	keys=list(set(keys))
	key_sum=len(keys)
	key_count=0
	merged_lora_sd={}

	if win==None:
		print("merge")

	for k in keys:
		key_count=key_count+1
		try:
			if win!=None:
				win["info"+eee].update("merge : "+str(key_count)+"/"+str(key_sum))
			else:
				print("\r"+str(key_count)+"/"+str(key_sum),end="")
		except:
			print("\r"+str(key_count)+"/"+str(key_sum),end="")
		if not(k.endswith(".lora_down.weight")):
			continue
			
		d=[]
		for sd in sds:
			if k in sd:
				d.append(sd[k].size()[0])
		d=math.lcm(*d)
		alpha=torch.tensor(d).to(save_dtype)
		
		wa=None
		wb=None
		for sd,weight in zip(sds,weights):
			if not(k in sd):
				continue
			wa0=sd.pop(k)
			wb0=sd.pop(k.replace(".lora_down.weight",".lora_up.weight"))
			b=wa0.size()[0]
			if k.replace(".lora_down.weight",".alpha") in sd:
				a=sd[k.replace(".lora_A.weight",".alpha")].item()
			else:
				a=wa0.size()[0]
			wa0=a/b*wa0
			wb0=a/b*wb0
			
			for i in range(int(d/b)):
				if i==0:
					x=wa0
					y=wb0
				else:
					x=torch.cat([x,wa0],0)
					y=torch.cat([y,wb0],1)
			x=b/d*x
			y=b/d*y
			
			if wa==None:
				wa=weight*x
				wb=weight*y
			else:
				wa=wa+weight*x
				wb=wb+weight*y
				
		if type(wa) == torch.Tensor and wa.dtype.is_floating_point and wa.dtype != save_dtype:
			wa=wa.to(save_dtype)
		if type(wb) == torch.Tensor and wb.dtype.is_floating_point and wb.dtype != save_dtype:
			wb=wb.to(save_dtype)

		merged_lora_sd[k.replace(".lora_down.weight",".lora_up.weight")] = wb.to("cpu").contiguous()
		merged_lora_sd[k] = wa.to("cpu").contiguous()
		merged_lora_sd[k.replace(".lora_down.weight",".alpha")]=alpha.to("cpu").contiguous()

	if isinstance(meta_dict, dict):
		save_file(merged_lora_sd,save_to,metadata=meta_dict)
	else:
		save_file(merged_lora_sd,save_to)
	if dof:
		for lora in loras:
			os.remove(lora)
			path=lora.replace("\\","/")
			path=path.split("/")[-1]
			os.remove(cache_dir+"/"+path+".txt")
	try:
		win["info"+eee].update("fin")
		win.set_icon(pngbase64=green_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=False)
	except:
		print("")
		print("fin")
