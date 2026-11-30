import os
import shutil
import torch
from safetensors.torch import save_file
import math
import re

from ..anima.mokuanipipe import mokuanipipe
from ..anima.animackpt2 import (
	safe2diff,
	folder2diff
)
from..common.diff2 import diff2anima
from ..common.save_safe import save_safe
from ..common.flush import flush
from ..common.dl import dlc
from ..common.icon import (
	green_icon,
	red_icon
)
from .. import cache_dir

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

def makesafe(base_path,loras,ws,out_path,ff,token="",win=None):
	if win!=None:
		win.set_icon(pngbase64=red_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=True)
		
	if win!=None:
		win["info"+eee].update("make pipe")
	else:
		print("make pipe")
		
	safe_folder=out_path.removesuffix(os.path.basename(out_path))
	base_path=str(base_path)
	m=re.match(r"[0-9]+$",base_path)
	if m!=None:
		ver_id=base_path
		base_path=safe_folder+base_path+".safetensors"
		if token=="":
			if win==None:
				print("civitai token doesn't input.")
			else:
				win["info"+eee].update("civitai token doesn't input.")
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
			return
		dlc(ver_id,base_path,token)
	if not(os.path.exists(base_path)):
		if win==None:
			print(base_path+" does not exist.")
		else:
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
			win["info"+eee].update(base_path+" does not exist.")
		return
		
	if len(loras) != len(ws):
		if win==None:
			print("number of models must be equal to number of ratios.")
		else:
			win["info"+eee].update("number of models must be equal to number of ratios.")
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
		return
	for i in range(len(loras)):
		lora=str(loras[i])
		m=re.match(r"[0-9]+$",lora)
		if m!=None:
			ver_id=lora
			lora=safe_folder+lora+".safetensors"
			loras[i]=lora
			if token=="":
				if win==None:
					print("civitai token doesn't input.")
				else:
					win["info"+eee].update("civitai token doesn't input.")
					win.set_icon(pngbase64=green_icon)
					for k1 in win.key_dict:
						if k1.startswith("RUN"):
							win[k1].Update(disabled=False)
				return
			dlc(ver_id,lora,token)
		if not(os.path.exists(lora)):
			if win==None:
				print(lora+" does not exist.")
			else:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update(lora+" does not exist.")
			return
	
	try:
		pipe=mokuanipipe()
		if base_path.endswith(".safetensors"):
			pipe.from_safe(base_path)
		else:
			pipe.from_folder(base_path)
	except:
		if win!=None:
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
			win["info"+eee].update("Unsupported Anima checkpoint")
		else:
			print("Unsupported Anima checkpoint")
		return
	flush()

	if win!=None:
		win["info"+eee].update("merge lora")
	else:
		print("merge lora")

	for i in range(len(loras)):
		try:
			pipe.load_lycoris(path=loras[i],weight=ws[i])
		except:
			if win!=None:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update(loras[i]+" isn't supported.")
			else:
				print(loras[i]+" isn't supported.")
			return
	flush()

	if os.path.exists(cache_dir+"/safe_temp/"):
		shutil.rmtree(cache_dir+"/safe_temp/")
	os.mkdir(cache_dir+"/safe_temp/")

	if win!=None:
		win["info"+eee].update("output ckpt file")
	else:
		print("output ckpt file")
	if base_path.endswith(".safetensors"):
		transformer_sd,text_conditioner_sd,text_encoder_sd,vae_sd,_=safe2diff(path=base_path)
	else:
		transformer_sd,text_conditioner_sd,text_encoder_sd,vae_sd,_=folder2diff(path=base_path)
	keys=zip_ckpt(pipe.pipe,transformer_sd,text_conditioner_sd,text_encoder_sd,vae_sd,ff)
	save_safe(keys,out_path,cache_dir+"/safe_temp/")

	if win!=None:
		win.set_icon(pngbase64=green_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=False)
		win["info"+eee].update("fin")
	else:
		print("fin")
