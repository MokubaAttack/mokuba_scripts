import os
import torch
from safetensors.torch import save_file
import re
import json

from ..anima.animackpt2 import (
	safe2diff,
	folder2diff,
	check_anima_base1
)
from ..common.diff2 import diff2anima
from ..common.flush import flush
from ..common.dl import dlc
from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

CLAMP_QUANTILE=0.99
eee="_subtract_ckpt_anima"

def subtractckpt2(ckpts,dim,trans,teco,teen,out_path,token="",win=0):
	log=log_time("subtract_ckpt_anima")
	log.stamp("start")

	if not(out_path.endswith(".safetensors")):
		raise RuntimeError("the output path is needed to be a safetensors file.")
		
	safe_folder=out_path.removesuffix(os.path.basename(out_path))
	for ind,path in enumerate(ckpts):
		path=str(path)
		m=re.match(r"[0-9]+$",path)
		if m!=None:
			ver_id=path
			path=safe_folder+path+".safetensors"
			ckpts[ind]=path
			if token=="":
				raise RuntimeError("civitai token doesn't input.")
			log.stamp(com="download ckpt : "+path)
			if win==1:
				print("gui:download ckpt : "+os.path.basename(path))
			dlc(ver_id,path,token,win)
		if not(os.path.exists(path)):
			raise RuntimeError(path+" does not exist.")

	log.stamp("load ckpt : "+ckpts[0])
	if win==1:
		print("gui:load ckpt : "+os.path.basename(ckpts[0]))
	if not(os.path.exists(home_dir+"/AnimaBaseV1")):
		log.stamp(com="download anima base data : circlestone-labs/Anima-Base-v1.0-Diffusers")
		if win==1:
			print("gui:download anima base data : circlestone-labs/Anima-Base-v1.0-Diffusers")
	check_anima_base1()
	if ckpts[0].endswith(".safetensors"):
		try:
			sd10,sd11,sd12,sd13,n1=safe2diff(path=ckpts[0],trans=trans,teco=teco,teen=teen,vae=False)
		except:
			raise RuntimeError(ckpts[0]+" isn't supported.")
	else:
		try:
			sd10,sd11,sd12,sd13,n1=folder2diff(path=ckpts[0],trans=trans,teco=teco,teen=teen,vae=False)
		except:
			raise RuntimeError(ckpts[0]+" isn't supported.")
			
	log.stamp("load ckpt : "+ckpts[1])
	if win==1:
		print("gui:load ckpt : "+os.path.basename(ckpts[1]))
	if ckpts[1].endswith(".safetensors"):
		try:
			sd20,sd21,sd22,sd23,n2=safe2diff(path=ckpts[1],trans=trans,teco=teco,teen=teen,vae=False)
		except:
			raise RuntimeError(ckpts[1]+" isn't supported.")
	else:
		try:
			sd20,sd21,sd22,sd23,n2=folder2diff(path=ckpts[1],trans=trans,teco=teco,teen=teen,vae=False)
		except:
			raise RuntimeError(ckpts[1]+" isn't supported.")
	if n1!=n2:
		raise RuntimeError("The ckpts are models of different types.")

	keys0=list(sd10)
	keys1=list(sd11)
	keys2=list(sd12)
	keys3=list(sd13)
	dict_sum=len(keys0+keys1+keys2+keys3)
	key_count=0

	box=diff2anima()
	out_dict={}
	log.stamp("subtract")
	if win==1:
		print("gui:subtract")
	for k in keys0:
		key_count=key_count+1
		log.stamp(str(key_count)+" / "+str(dict_sum))
		if win==1:
			print("\ngui:subtract : "+str(key_count)+" / "+str(dict_sum))

		try:
			t1=sd10.pop(k).to(torch.float32)
			t2=sd20.pop(k).to(torch.float32)
		except:
			raise RuntimeError("Unsupported Anima checkpoint key: "+k)

		mat=t2-t1

		if torch.equal(t1,t2):
			continue
		if mat.dim()==1:
			continue
		if torch.any(torch.isnan(mat)):
			continue
		
		key=box.trans(k).removeprefix("model.diffusion_model.").removesuffix(".weight").replace(".","_")
		
		conv2d = len(mat.size()) == 4
		kernel_size = None if not conv2d else mat.size()[2:4]
		conv2d_3x3 = conv2d and kernel_size != (1, 1)
		out_dim, in_dim = mat.size()[0:2]

		if conv2d:
			if conv2d_3x3:
				mat = mat.flatten(start_dim=1)
			else:
				mat = mat.squeeze()

		module_new_rank = dim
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
		a=torch.tensor(module_new_rank)

		out_dict["lora_unet_"+key + ".lora_up.weight"] = up_weight.to(torch.bfloat16).contiguous()
		out_dict["lora_unet_"+key + ".lora_down.weight"] = down_weight.to(torch.bfloat16).contiguous()
		out_dict["lora_unet_"+key + ".alpha"] = a.to(torch.bfloat16)
		del t1,t2,mat,up_weight,down_weight,U,S,Vh,dist,hi_val,low_val,a
		flush()
	del sd10,sd20
		
	for k in keys1:
		key_count=key_count+1
		log.stamp(str(key_count)+" / "+str(dict_sum))
		if win==1:
			print("\ngui:subtract : "+str(key_count)+" / "+str(dict_sum))

		try:
			t1=sd11.pop(k).to(torch.float32)
			t2=sd21.pop(k).to(torch.float32)
		except:
			raise RuntimeError("Unsupported Anima checkpoint key: "+k)
			
		mat=t2-t1

		if torch.equal(t1,t2):
			continue
		if mat.dim()==1:
			continue
		if torch.any(torch.isnan(mat)):
			continue
		
		key=box.teco(k).removeprefix("model.diffusion_model.").removesuffix(".weight").replace(".","_")
		if not(key.startswith("llm_adapter_blocks")):
			continue
		
		conv2d = len(mat.size()) == 4
		kernel_size = None if not conv2d else mat.size()[2:4]
		conv2d_3x3 = conv2d and kernel_size != (1, 1)
		out_dim, in_dim = mat.size()[0:2]

		if conv2d:
			if conv2d_3x3:
				mat = mat.flatten(start_dim=1)
			else:
				mat = mat.squeeze()

		module_new_rank = dim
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
		a=torch.tensor(module_new_rank)

		out_dict["lora_unet_"+key + ".lora_up.weight"] = up_weight.to(torch.bfloat16).contiguous()
		out_dict["lora_unet_"+key + ".lora_down.weight"] = down_weight.to(torch.bfloat16).contiguous()
		out_dict["lora_unet_"+key + ".alpha"] = a.to(torch.bfloat16)
		del t1,t2,mat,up_weight,down_weight,U,S,Vh,dist,hi_val,low_val,a
		flush()
	del sd11,sd21
		
	for k in keys2:
		key_count=key_count+1
		log.stamp(str(key_count)+" / "+str(dict_sum))
		if win==1:
			print("\ngui:subtract : "+str(key_count)+" / "+str(dict_sum))

		try:
			t1=sd12.pop(k).to(torch.float32)
			t2=sd22.pop(k).to(torch.float32)
		except:
			raise RuntimeError("Unsupported Anima checkpoint key: "+k)
			
		mat=t2-t1

		if torch.equal(t1,t2):
			continue
		if mat.dim()==1:
			continue
		if torch.any(torch.isnan(mat)):
			continue
		
		key=box.teen(k).removeprefix("cond_stage_model.qwen3_06b.transformer.model.").removesuffix(".weight").replace(".","_")
		if not(key.startswith("layers")):
			continue
		
		conv2d = len(mat.size()) == 4
		kernel_size = None if not conv2d else mat.size()[2:4]
		conv2d_3x3 = conv2d and kernel_size != (1, 1)
		out_dim, in_dim = mat.size()[0:2]

		if conv2d:
			if conv2d_3x3:
				mat = mat.flatten(start_dim=1)
			else:
				mat = mat.squeeze()

		module_new_rank = dim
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
		a=torch.tensor(module_new_rank)

		out_dict["lora_te_"+key + ".lora_up.weight"] = up_weight.to(torch.bfloat16).contiguous()
		out_dict["lora_te_"+key + ".lora_down.weight"] = down_weight.to(torch.bfloat16).contiguous()
		out_dict["lora_te_"+key + ".alpha"] = a.to(torch.bfloat16)
		del t1,t2,mat,up_weight,down_weight,U,S,Vh,dist,hi_val,low_val,a
		flush()
	del sd12,sd22

	log.stamp("output")
	if win==1:
		print("gui:output")
	save_file(out_dict,out_path)

	log.stamp("end")
	
def subtractckpt(ckpts,dim,trans,teco,teen,out_path,token=""):
	token,_,_,_=get_token("","","","")
	params={
		"ckpts":ckpts,
		"dim":dim,
		"out_path":out_path,
		"trans":trans,
		"teco":teco,
		"teen":teen,
		"token":token,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	run_func("subtract_ckpt_anima",os.path.dirname(out_path))
	