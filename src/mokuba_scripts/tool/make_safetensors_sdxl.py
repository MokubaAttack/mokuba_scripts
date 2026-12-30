import os
import shutil
import torch
from safetensors.torch import (
	save_file,
	load_file
)
import math
import re
import json

from ..sd.mokusdxlpipe import mokusdxlpipe
from ..common.diff2 import diff2sdxl
from ..common.save_safe import save_safe
from ..common.flush import flush
from ..common.dl import dlc
from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

eee="_make_safetensors_sdxl"

def zip_ckpt(sd1,sd2):
	keys=list(sd1)
	for k in keys :
		t=sd1.pop(k).to(torch.float32)
		if k in sd2:
			sum1=torch.sum(torch.abs(t)).item()
			sum2=torch.sum(torch.abs(sd2.pop(k).to(torch.float32))).item()
			n=not(math.isnan(sum1) or math.isnan(sum2))
			if n and sum1!=sum2:
				t=t*sum2/sum1

		osd={}
		osd[k]=t.to(torch.bfloat16)
		save_file(osd,cache_dir+"/safe_temp/"+k+".safetensors")
			
	return keys

def makesafe2(base_path,loras,ws,out_path,vae,token="",win=0):
	log=log_time("make_safetensors_sdxl")
	log.stamp(com="start")
		
	safe_folder=out_path.removesuffix(os.path.basename(out_path))
	base_path=str(base_path)
	m=re.match(r"[0-9]+$",base_path)
	if m!=None:
		ver_id=base_path
		base_path=safe_folder+base_path+".safetensors"
		if token=="":
			raise RuntimeError("civitai token doesn't input.")
		log.stamp(com="download ckpt : "+base_path)
		if win==1:
			print("gui:download ckpt : "+os.path.basename(base_path))
		dlc(ver_id,base_path,token,win)
	if not(os.path.exists(base_path)):
		raise RuntimeError(base_path+" does not exist.")
		
	vae=str(vae)
	m=re.match(r"[0-9]+$",vae)
	if m!=None:
		ver_id=vae
		vae=safe_folder+vae+".safetensors"
		if token=="":
			raise RuntimeError("civitai token doesn't input.")
		log.stamp(com="download vae : "+vae)
		if win==1:
			print("gui:download vae : "+os.path.basename(vae))
		dlc(ver_id,vae,token,win)
	if not(os.path.exists(vae)):
		raise RuntimeError(vae+" does not exist.")
		
	if len(loras) != len(ws):
		raise RuntimeError("number of models must be equal to number of ratios.")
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
	
	log.stamp("load ckpt : "+base_path)
	if win==1:
		print("gui:load ckpt : "+os.path.basename(base_path))
	try:
		pipe=mokusdxlpipe()
		if base_path.endswith(".safetensors"):
			pipe.from_safe(path=base_path)
		else:
			pipe.from_folder(path=base_path)
	except:
		raise RuntimeError("Unsupported sdxl checkpoint")
	flush()
	
	if vae!="":
		log.stamp(com="load vae : "+vae)
		if win==1:
			print("gui:load vae : "+os.path.basename(vae))
		try:
			pipe.load_vae(vae_path=vae)
		except:
			raise RuntimeError(vae+" isn't supported.")

	for i in range(len(loras)):
		log.stamp("load lora : "+loras[i])
		if win==1:
			print("gui:load lora : "+os.path.basename(loras[i]))
		try:
			pipe.load_lycoris(path=loras[i],weight=ws[i])
		except:
			raise RuntimeError(loras[i]+" isn't supported.")
	flush()

	if os.path.exists(cache_dir+"/safe_temp"):
		shutil.rmtree(cache_dir+"/safe_temp")
	os.mkdir(cache_dir+"/safe_temp")

	log.stamp("output")
	if win==1:
		print("gui:output")
	box=diff2sdxl()
	sd1=box.pipe(pipe.pipe)
	if base_path.endswith(".safetensors"):
		sd2=load_file(base_path)
	else:
		sd2=box.folder(base_path)
	flush()
	keys=zip_ckpt(sd1,sd2)
	save_safe(keys,out_path,cache_dir+"/safe_temp")

	log.stamp(com="end")

def makesafe(base_path,loras,ws,out_path,vae,token=""):
	token,_,_,_=get_token("","","","")
	params={
		"base_path":base_path,
		"loras":loras,
		"ws":ws,
		"out_path":out_path,
		"vae":vae,
		"token":token,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	run_func("make_safetensors_sdxl",os.path.dirname(out_path))