from safetensors.torch import (
	save_file,
	load_file
)
import torch
import safetensors
import os
import json

from ..common.func import (
	str_to_dtype,
	log_time,
	run_func
)
from .. import cache_dir

choices=[
	"fp32","fp16","bf16"
]

CLAMP_QUANTILE=0.99

eee="_change_dim"

def change_func2(
	path="",
	precision="float",
	save_precision="fp16",
	new_rank=16,
	new_conv_rank=None,
	device=None,
	win=0
):
	log=log_time("change_dim")
	log.stamp("start")

	merge_dtype = str_to_dtype(precision)
	save_dtype = str_to_dtype(save_precision)
	
	new_conv_rank = new_conv_rank if new_conv_rank is not None else new_rank
	save_to=path.replace(".safetensors","_cha.safetensors")
	log.stamp("load : "+path)
	if win==1:
		print("gui:load : "+os.path.basename(path))
	try:
		f=safetensors.safe_open(p, framework="pt", device="cpu")
		meta_dict=f.metadata()
	except:
		meta_dict={"format":"pt"}
	s=load_file(path)
			
	keys=list(s)
	for k in keys:
		if k.endswith(".lora_A.weight"):
			k2=k.replace(".lora_A.weight",".lora_down.weight")
			s[k2]=s[k]
			del s[k]
		elif k.endswith(".lora_B.weight"):
			k2=k.replace(".lora_B.weight",".lora_up.weight")
			s[k2]=s[k]
			del s[k]
		
	merged_lora_sd={}
	keys=list(s)
	key_count=0
	key_sum=len(keys)
	log.stamp("change")
	if win==1:
		print("gui:change")
	for k in keys:
		key_count=key_count+1
		log.stamp(str(key_count)+" / "+str(key_sum))
		if win==1:
			print("\ngui:change : "+str(key_count)+" / "+str(key_sum))
		if not(k.endswith(".lora_down.weight")):
			continue
		wa=s.pop(k)
		wb=s.pop(k.replace(".lora_down.weight",".lora_up.weight"))
		
		network_dim = wa.size()[0]
		alpha=s.pop(k.replace(".lora_down.weight",".alpha"),network_dim)
		in_dim = wa.size()[1]
		out_dim = wb.size()[0]
		conv2d = len(wa.size()) == 4
		kernel_size = None if not conv2d else wa.size()[2:4]
		scale = alpha / network_dim
		
		mat = torch.zeros((out_dim, in_dim, *kernel_size) if conv2d else (out_dim, in_dim), dtype=merge_dtype)
		if not conv2d:
			mat = mat + (wb @ wa) * scale
		elif kernel_size == (1, 1):
			mat = (
				mat
				+ (wb.squeeze(3).squeeze(2) @ wa.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
				* scale
			)
		else:
			conved = torch.nn.functional.conv2d(wa.permute(1, 0, 2, 3), wb).permute(1, 0, 2, 3)
			mat = mat + conved * scale
			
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
	
		merged_lora_sd[k.replace(".lora_down.weight",".lora_up.weight")] = up_weight.to("cpu").contiguous()
		merged_lora_sd[k] = down_weight.to("cpu").contiguous()
		merged_lora_sd[k.replace(".lora_down.weight",".alpha")]=a.to("cpu").contiguous()

	log.stamp("output")
	if win==1:
		print("gui:output")
	save_file(merged_lora_sd,save_to,metadata=meta_dict)
	log.stamp("end")

def change_func(
	path="",
	precision="float",
	save_precision="fp16",
	new_rank=16,
	new_conv_rank=None,
	device=None,
):
	params={
		"path":path,
		"precision":precision,
		"save_precision":save_precision,
		"new_rank":new_rank,
		"new_conv_rank":new_conv_rank,
		"device":device,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()

	run_func("change_dim",os.path.dirname(path))