import torch
from safetensors.torch import (
	load_file,
	save_file
)
import os
import json

from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir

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

def change_func2(path,t,win=0):
	log=log_time("accuracy")
	log.stamp("start")

	if not(t in choices):
		t="fp16"
	a=acc[t]
	log.stamp("load : "+path)
	if win==1:
		print("gui:load : "+os.path.basename(path))
	sd=load_file(path)
	log.stamp("change")
	if win==1:
		print("gui:change")
	for k,w in sd.items():
		sd[k]=w.to(a)
	out_path=path.replace(".safetensors","_"+t+".safetensors")
	log.stamp("output")
	if win==1:
		print("gui:output")
	save_file(sd,out_path)

	log.stamp("end")
	
def change_func(path,t):
	params={
		"path":path,
		"t":t,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()

	run_func("accuracy",os.path.dirname(path))
