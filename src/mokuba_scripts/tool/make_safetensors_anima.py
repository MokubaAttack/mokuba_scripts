import os
import shutil
import torch
from safetensors.torch import save_file
import math
import re
import json

from ..anima.mokuanipipe import mokuanipipe
from ..anima.animackpt2 import (
	safe2diff,
	folder2diff
)
from ..common.diff2 import diff2anima
from ..common.save_safe import save_safe
from ..common.flush import flush
from ..common.dl import dlc
from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

eee="_make_safetensors_anima"

def zip_ckpt(pipe,transformer_sd,text_conditioner_sd,text_encoder_sd,vae_sd,full_file):
	box=diff2anima()
	keys=[]
	for k,p in pipe.transformer.named_parameters():
		t=p.data.to(torch.float32)
		if k in transformer_sd:
			sum1=torch.sum(torch.abs(t)).item()
			sum2=torch.sum(torch.abs(transformer_sd.pop(k).to(torch.float32))).item()
			n=not(math.isnan(sum1) or math.isnan(sum2))
			if n and sum1!=sum2:
				t=t*sum2/sum1

		k=box.trans(k)

		osd={}
		osd[k]=t.to(torch.bfloat16)
		save_file(osd,cache_dir+"/safe_temp/"+k+".safetensors")
		keys.append(k)
	del transformer_sd

	for k,p in pipe.text_conditioner.named_parameters():
		t=p.data.to(torch.float32)
		if k in text_conditioner_sd:
			sum1=torch.sum(torch.abs(t)).item()
			sum2=torch.sum(torch.abs(text_conditioner_sd.pop(k).to(torch.float32))).item()
			n=not(math.isnan(sum1) or math.isnan(sum2))
			if n and sum1!=sum2:
				t=t*sum2/sum1

		k=box.teco(k)

		osd={}
		osd[k]=t.to(torch.bfloat16)
		save_file(osd,cache_dir+"/safe_temp/"+k+".safetensors")
		keys.append(k)
	del text_conditioner_sd

	if full_file:
		for k,p in pipe.vae.named_parameters():
			t=p.data.to(torch.float32)
			if k in vae_sd:
				sum1=torch.sum(torch.abs(t)).item()
				sum2=torch.sum(torch.abs(vae_sd.pop(k).to(torch.float32))).item()
				n=not(math.isnan(sum1) or math.isnan(sum2))
				if n and sum1!=sum2:
					t=t*sum2/sum1

			k=box.vae(k)

			osd={}
			osd[k]=t.to(torch.bfloat16)
			save_file(osd,cache_dir+"/safe_temp/"+k+".safetensors")
			keys.append(k)
		del vae_sd
			
		for k,p in pipe.text_encoder.named_parameters():
			t=p.data.to(torch.float32)
			if k in text_encoder_sd:
				sum1=torch.sum(torch.abs(t)).item()
				sum2=torch.sum(torch.abs(text_encoder_sd.pop(k).to(torch.float32))).item()
				n=not(math.isnan(sum1) or math.isnan(sum2))
				if n and sum1!=sum2:
					t=t*sum2/sum1

			k=box.teen(k)

			osd={}
			osd[k]=t.to(torch.bfloat16)
			save_file(osd,cache_dir+"/safe_temp/"+k+".safetensors")
			keys.append(k)
		del text_encoder_sd
	else:
		del vae_sd,text_encoder_sd
			
	return keys

def makesafe2(base_path,loras,ws,out_path,ff,token="",win=0):
	log=log_time("make_safetensors_anima")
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
		pipe=mokuanipipe()
		if not(os.path.exists(home_dir+"/AnimaBaseV1")) and is_main_process:
			log.stamp(com="download anima base data : circlestone-labs/Anima-Base-v1.0-Diffusers")
			if win==1:
				print("gui:download anima base data : circlestone-labs/Anima-Base-v1.0-Diffusers")
		if base_path.endswith(".safetensors"):
			pipe.from_safe(base_path)
		else:
			pipe.from_folder(base_path)
	except:
		raise RuntimeError("Unsupported Anima checkpoint")
	flush()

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
	if base_path.endswith(".safetensors"):
		transformer_sd,text_conditioner_sd,text_encoder_sd,vae_sd,_=safe2diff(path=base_path)
	else:
		transformer_sd,text_conditioner_sd,text_encoder_sd,vae_sd,_=folder2diff(path=base_path)
	keys=zip_ckpt(pipe.pipe,transformer_sd,text_conditioner_sd,text_encoder_sd,vae_sd,ff)
	save_safe(keys,out_path,cache_dir+"/safe_temp")

	log.stamp("end")
	
def makesafe(base_path,loras,ws,out_path,ff,token=""):
	token,_,_,_=get_token("","","","")
	params={
		"base_path":base_path,
		"loras":loras,
		"ws":ws,
		"out_path":out_path,
		"ff":ff,
		"token":token,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	run_func("make_safetensors_anima",os.path.dirname(out_path))