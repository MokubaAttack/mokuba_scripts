import torch
import os
from safetensors.torch import save_file
import re
import math
import json

from ..common.diff2 import diff2sdxl
from ..common.dl import dlc
from ..common.func import (
	str_to_dtype,
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

eee="_merge_lora_sdxl2"

def mergelora2(
	loras=[],
	weights=[],
	precision="float",
	save_precision="fp16",
	device=None,
	save_to=None,
	meta_dict=None,
	dof=False,
	token="",
	win=0,
):
	log=log_time("merge_lora_sdxl")
	log.stamp(com="start")

	if len(loras) != len(weights):
		raise RuntimeError("number of models must be equal to number of ratios.")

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
				raise RuntimeError("civitai token doesn't input.")
			log.stamp(com="download lora : "+lora)
			if win==1:
				print("gui:download lora : "+os.path.basename(lora))
			dlc(ver_id,lora,token,win)
		if not(os.path.exists(lora)):
			raise RuntimeError(lora+" does not exist.")
		log.stamp(com="load lora : "+lora)
		if win==1:
			print("gui:load lora : "+lora)
		sd=box.lora(lora)
		if sd=={}:
			raise RuntimeError(lora+" isn't supported.")
		sds.append(sd)
		keys=keys+list(sd)

	keys=list(set(keys))
	key_sum=len(keys)
	key_count=0
	merged_lora_sd={}

	log.stamp("merge")
	if win==1:
		print("gui:merge")
	for k in keys:
		key_count=key_count+1
		log.stamp(str(key_count)+" / "+str(key_sum))
		if win==1:
			print("\ngui:merge : "+str(key_count)+" / "+str(key_sum))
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

	log.stamp("output")
	if win==1:
		print("gui:output")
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

	log.stamp("end")
	
def mergelora(
	loras=[],
	weights=[],
	precision="float",
	save_precision="fp16",
	device=None,
	save_to=None,
	meta_dict=None,
	dof=False,
	token="",
):
	token,_,_,_=get_token("","","","")
	params={
		"loras":loras,
		"weights":weights,
		"precision":precision,
		"save_precision":save_precision,
		"device":device,
		"save_to":save_to,
		"meta_dict":meta_dict,
		"dof":dof,
		"token":token,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	run_func("merge_lora_sdxl2",os.path.dirname(save_to))
