import os
import shutil
import torch
from safetensors.torch import (
	save_file,
	load_file
)
import math
import re

from ..sd.mokusdxlpipe import mokusdxlpipe
from ..common.diff2 import diff2sdxl
from ..common.save_safe import save_safe
from ..common.flush import flush
from ..common.dl import dlc
from ..common.icon import (
	green_icon,
	red_icon
)
from .. import cache_dir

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

def makesafe(base_path,loras,ws,out_path,vae,token="",win=None):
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
		
	vae=str(vae)
	m=re.match(r"[0-9]+$",vae)
	if m!=None:
		ver_id=vae
		vae=safe_folder+vae+".safetensors"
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
		dlc(ver_id,vae,token)
	if not(os.path.exists(vae)):
		if win==None:
			print(vae+" does not exist.")
		else:
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
			win["info"+eee].update(vae+" does not exist.")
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
		pipe=mokusdxlpipe()
		if base_path.endswith(".safetensors"):
			pipe.from_safe(path=base_path,vae_path=vae)
		else:
			pipe.from_folder(path=base_path,vae_path=vae)
	except:
		if win!=None:
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
			win["info"+eee].update("Unsupported sdxl checkpoint")
		else:
			print("Unsupported sdxl checkpoint")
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

	box=diff2sdxl()
	sd1=box.pipe(pipe.pipe)
	if base_path.endswith(".safetensors"):
		sd2=load_file(base_path)
	else:
		sd2=box.folder(base_path)
	flush()
	keys=zip_ckpt(sd1,sd2)
	save_safe(keys,out_path,cache_dir+"/safe_temp/")

	if win!=None:
		win.set_icon(pngbase64=green_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=False)
		win["info"+eee].update("fin")
	else:
		print("fin")
