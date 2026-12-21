import torch
from safetensors.torch import (
	load_file,
	save_file
)
import os
import json

from ..common.func import (
	log_time,
	str_to_dtype,
	run_func
)
from .. import cache_dir

eee="_get_vae"
	
def get_func2(path,dtype,win=0):
	dtype=str_to_dtype(dtype)
	log=log_time("get_vae")
	log.stamp(com="start")
	if path.endswith(".safetensors"):
		key="first_stage_model."
		out=path.replace(".safetensors","_vae.safetensors")

		log.stamp("load : "+path)
		if win==1:
			print("gui:load : "+os.path.baename(path))
		state_dict=load_file(path)
		out_dict={}
		log.stamp("get")
		if win==1:
			print("gui:get")
		for k,w in state_dict.items():
			if k.startswith(key):
				k_out=k.replace(key,"")
				out_dict[k_out]=w.to(dtype)
		log.stamp("output")
		if win==1:
			print("gui:output")
		save_file(out_dict,out)
		log.stamp(com="end")
	else:
		raise RuntimeError("support safetensors file only")
		
def get_func(path,dtype):
	params={
		"path":path,
		"dtype":dtype,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()

	run_func("get_vae",os.path.dirname(path))
