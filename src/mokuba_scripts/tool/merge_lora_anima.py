import torch
import os
from safetensors.torch import save_file
import re
import json

from ..common.diff2 import diff2anima
from ..common.dl import dlc
from ..common.func import (
	str_to_dtype,
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

CLAMP_QUANTILE=0.99
eee="_merge_lora_anima"

def mergelora2(
	loras=[],
	weights=[],
	precision="float",
	save_precision="fp16",
	new_rank=16,
	new_conv_rank=None,
	device=None,
	save_to=None,
	meta_dict=None,
	dof=False,
	token="",
	win=0,
):
	log=log_time("merge_lora_anima")
	log.stamp(com="start")

	if len(loras) != len(weights):
		raise RuntimeError("number of models must be equal to number of ratios.")

	merge_dtype = str_to_dtype(precision)
	save_dtype = str_to_dtype(save_precision)

	new_conv_rank = new_conv_rank if new_conv_rank is not None else new_rank
	sds=[]
	keys=[]
	safe_folder=save_to.removesuffix(os.path.basename(save_to))
	box=diff2anima()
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
			print("gui:load lora : "+os.path.basename(lora))
		sd=box.lora(lora)
		if sd=={}:
			raise RuntimeError(lora+" isn't supported.")
		sds.append(sd)
		keys=keys+list(sd)

	keys=list(set(keys))
	key_sum=len(keys)
	key_count=0
	merged_lora_sd={}

	log.stamp("svd")
	if win==1:
		print("gui:svd")
	for k in keys:
		key_count=key_count+1
		log.stamp(str(key_count)+" / "+str(key_sum))
		if win==1:
			print("\ngui:svd : "+str(key_count)+" / "+str(key_sum))
		if not(k.endswith(".lora_A.weight")):
			continue

		first_take=True
		for i in range(len(sds)):
			if not(k in sds[i]):
				continue
			wa=sds[i].pop(k)
			wb=sds[i].pop(k.replace(".lora_A.weight",".lora_B.weight"))

			network_dim = wa.size()[0]
			alpha=sds[i].pop(k.replace(".lora_A.weight",".alpha"),network_dim)
			in_dim = wa.size()[1]
			out_dim = wb.size()[0]
			conv2d = len(wa.size()) == 4
			kernel_size = None if not conv2d else wa.size()[2:4]
			scale = alpha / network_dim

			if first_take:
				mat = torch.zeros((out_dim, in_dim, *kernel_size) if conv2d else (out_dim, in_dim), dtype=merge_dtype)
				first_take=False

			if device:
				mat = mat.to(device)
				wb = wb.to(device)
				wa = wa.to(device)
				scale = scale.to(device)
				
			if not conv2d:
				mat = mat + weights[i] * (wb @ wa) * scale
			elif kernel_size == (1, 1):
				mat = (
					mat
					+ weights[i]
					* (wb.squeeze(3).squeeze(2) @ wa.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
					* scale
				)
			else:
				conved = torch.nn.functional.conv2d(wa.permute(1, 0, 2, 3), wb).permute(1, 0, 2, 3)
				mat = mat + weights[i] * conved * scale

		conv2d = len(mat.size()) == 4
		kernel_size = None if not conv2d else mat.size()[2:4]
		conv2d_3x3 = conv2d and kernel_size != (1, 1)
		out_dim, in_dim = mat.size()[0:2]

		if conv2d:
			if conv2d_3x3:
				mat = mat.flatten(start_dim=1)
			else:
				mat = mat.squeeze()

		module_new_rank = new_conv_rank if conv2d_3x3 else new_rank
		module_new_rank = min(module_new_rank, in_dim, out_dim)

		U, S, Vh = torch.linalg.svd(mat)

		U = U[:, :module_new_rank]
		S = S[:module_new_rank]
		U = U @ torch.diag(S)

		Vh = Vh[:module_new_rank, :]

		dist = torch.cat([U.flatten(), Vh.flatten()])
		hi_val = torch.quantile(dist, CLAMP_QUANTILE)
		low_val = -hi_val

		U = U.clamp(low_val, hi_val)
		Vh = Vh.clamp(low_val, hi_val)

		if conv2d:
			U = U.reshape(out_dim, module_new_rank, 1, 1)
			Vh = Vh.reshape(module_new_rank, in_dim, kernel_size[0], kernel_size[1])

		up_weight = U
		down_weight = Vh
		a=torch.tensor(module_new_rank).to(save_dtype)

		if type(up_weight) == torch.Tensor and up_weight.dtype.is_floating_point and up_weight.dtype != save_dtype:
			up_weight=up_weight.to(save_dtype)
		if type(down_weight) == torch.Tensor and down_weight.dtype.is_floating_point and down_weight.dtype != save_dtype:
			down_weight=down_weight.to(save_dtype)

		merged_lora_sd[k.replace(".lora_A.weight",".lora_B.weight")] = up_weight.to("cpu").contiguous()
		merged_lora_sd[k] = down_weight.to("cpu").contiguous()
		merged_lora_sd[k.replace(".lora_A.weight",".alpha")]=a.to("cpu").contiguous()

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
	new_rank=16,
	new_conv_rank=None,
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
		"new_rank":new_rank,
		"new_conv_rank":new_conv_rank,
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
	
	run_func("merge_lora_anima",os.path.dirname(save_to))