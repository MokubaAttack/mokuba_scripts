import torch
import os
from safetensors.torch import (
	save_file,
	load_file
)
import re
import json

from ..common.diff2 import diff2sdxl
from ..common.flush import flush
from ..common.dl import dlc
from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

CLAMP_QUANTILE=0.99
eee="_subtract_ckpt_sdxl"

def subfunc(path,i):
	box=diff2sdxl()
	sd1=box.pipelora(path)
	for k in sd1:
		sd1[k]=sd1[k].to(torch.float16)
	out_path=cache_dir+"/"+str(i)+".safetensors"
	save_file(sd1,out_path)
	return list(sd1),out_path

def subtractckpt2(ckpts,dim,trans,teen1,teen2,out_path,token="",win=0):
	log=log_time("subtract_ckpt_sdxl")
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
	try:
		keys0,p0=subfunc(ckpts[0],0)
	except:
		raise RuntimeError(ckpts[0]+" isn't supported.")
		
	log.stamp("load ckpt : "+ckpts[1])
	if win==1:
		print("gui:load ckpt : "+os.path.basename(ckpts[0]))
	try:
		keys1,p1=subfunc(ckpts[1],1)
	except:
		raise RuntimeError(ckpts[1]+" isn't supported.")
		
	keys0=list(set(keys0+keys1))
		
	sd1=load_file(p0)
	sd2=load_file(p1)
	dict_sum=len(keys0)
	key_count=0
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
			t1=sd1.pop(k).to(torch.float32)
			t2=sd2.pop(k).to(torch.float32)
		except:
			os.remove(p1)
			os.remove(p0)
			raise RuntimeError("Unsupported Anima checkpoint key: "+k)
			
		mat=t2-t1

		if torch.equal(t1,t2):
			continue
		if mat.dim()==1:
			continue
		if torch.any(torch.isnan(mat)):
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

		out_dict[k + ".lora_up.weight"] = up_weight.to(torch.float16).contiguous()
		out_dict[k + ".lora_down.weight"] = down_weight.to(torch.float16).contiguous()
		out_dict[k + ".alpha"] = a.to(torch.float16)
		del t1,t2,mat,up_weight,down_weight,U,S,Vh,dist,hi_val,low_val,a
		flush()
	del sd1,sd2
	os.remove(p1)
	os.remove(p0)

	log.stamp("output")
	if win==1:
		print("gui:output")
	save_file(out_dict,out_path)

	log.stamp("end")
	
def subtractckpt(ckpts,dim,trans,teen1,teen2,out_path,token=""):
	token,_,_,_=get_token("","","","")
	params={
		"ckpts":ckpts,
		"dim":dim,
		"out_path":out_path,
		"trans":trans,
		"teen1":teen1,
		"teen2":teen2,
		"token":token,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	run_func("subtract_ckpt_sdxl",os.path.dirname(out_path))