import os
import shutil
from safetensors.torch import (
	save_file,
	load_file
)
import torch
import random
import numpy
import re
import json

from ..common.sdxldata import sdxl_data
from ..common.flush import flush
from ..common.save_safe import save_safe
from ..common.dl import dlc
from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

eee="_merge_ckpt_sdxl"

def mergeckpt2(ckpts,weights,v,out_path,mode="normal",dp=0,seed=0,token="",win=0):
	log=log_time("merge_ckpt_sdxl")
	log.stamp(com="start")
		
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

	if mode=="dare":
		if dp<=0 or dp>0.5:
			raise RuntimeError("0 < Dropout probability <= 0.5")
	else:
		if not(mode in ["normal","mokuba","tensor1","tensor2"]):
			raise RuntimeError("You must choose one of normal or dare or mokuba or tensor1 or tensor2.")

	log.stamp("load ckpt : "+ckpts[0])
	if win==1:
		print("gui:load ckpt : "+os.path.basename(ckpts[0]))
	try:
		sd1=load_file(ckpts[0])
	except:
		raise RuntimeError(ckpts[0]+" isn't supported.")

	log.stamp("load ckpt : "+ckpts[1])
	if win==1:
		print("gui:load ckpt : "+os.path.basename(ckpts[1]))
	try:
		sd2=load_file(ckpts[1])
	except:
		raise RuntimeError(ckpts[1]+" isn't supported.")

	if os.path.exists(cache_dir+"/safe_temp"):
		shutil.rmtree(cache_dir+"/safe_temp")
	os.mkdir(cache_dir+"/safe_temp")
	dict_sum=len(list(sdxl_data))
	key_count=0

	if mode=="dare":
		try:
			seed=int(seed)
		except:
			seed=0
		if seed==0:
			seed=random.randint(1,2**31-1)
		numpy.random.seed(seed)
	log.stamp("merge")
	if win==1:
		print("gui:merge")
	for k in sdxl_data:
		key_count=key_count+1
		log.stamp(str(key_count)+" / "+str(dict_sum))
		if win==1:
			print("\ngui:merge : "+str(key_count)+" / "+str(dict_sum))

		out_dict={}
		if k in sd1:
			t1=sd1.pop(k)
			t1=t1.to(torch.float32)
		else:
			t1=torch.zeros(sdxl_data[k]).to(torch.float32)

		if k in sd2:
			t2=sd2.pop(k)
			t2=t2.to(torch.float32)
		else:
			t2=torch.zeros(sdxl_data[k]).to(torch.float32)

		if k.startswith("model.diffusion_model.middle_block."):
			w=weights[10]
		elif k.startswith("model.diffusion_model.input_blocks."):
			j=int(k.split(".")[3])
			w=weights[1+j]
		elif k.startswith("model.diffusion_model.output_blocks."):
			j=int(k.split(".")[3])
			w=weights[11+j]
		elif k.startswith("model.diffusion_model.label_emb.") or k.startswith("model.diffusion_model.time_embed."):
			w=weights[1]
		elif k.startswith("model.diffusion_model.out."):
			w=weights[19]
		else:
			if k.startswith("first_stage_model."):
				if v==0:
					out_dict[k]=t1.to(torch.float16)
					save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
					del out_dict
					flush()
					continue
				elif v==1:
					out_dict[k]=t2.to(torch.float16)
					save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
					del out_dict
					flush()
					continue
				else:
					w=weights[0]
			else:
				w=weights[0]

		if t1.dim() in (1, 2):
			dw = t2.shape[-1] - t1.shape[-1]
			if dw > 0:
				t1 = torch.nn.functional.pad(t1, (0, dw, 0, 0))
			elif dw < 0: 
				t2 = torch.nn.functional.pad(t2, (0, -dw, 0, 0))
			dh = t2.shape[0] - t1.shape[0]
			if dh > 0:
				t1 = torch.nn.functional.pad(t1, (0, 0, 0, dh))
			elif dh < 0:
				t2 = torch.nn.functional.pad(t2, (0, 0, 0, -dh))
			del dw,dh

		if mode=="dare":
			dt=t2-t1
			m = torch.from_numpy(numpy.random.binomial(1, dp, dt.shape)).to(torch.float32)
			out_dict[k] = (t1 + w * m * dt / (1 - dp)).to(torch.float16)
			del dt,m

		elif mode=="normal":
			out_dict[k]=((1-w)*t1+w*t2).to(torch.float16)

		elif mode=="mokuba":
			dt=t2-t1
			dt_mean=torch.mean(dt).item()
			dt_std=torch.std(dt).item()
			dt[dt>dt_mean+2*w*dt_std]=dt_mean+2*w*dt_std
			dt[dt<dt_mean-2*w*dt_std]=dt_mean-2*w*dt_std
			out_dict[k] = (t1 + w * dt).to(torch.float16)
			del dt,dt_mean,dt_std

		elif "tensor" in mode:
			w1=(1-w)/2
			w2=w
			w1=round(t1.size()[0]*w1)
			w2=round(t1.size()[0]*(w1+w2))
			if w1==0:
				out_dict[k]=t2.to(torch.float16)
				save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
				del w,out_dict,t1,t2,w1,w1
				flush()
				continue
			elif w2==0:
				out_dict[k]=t1.to(torch.float16)
				save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
				del w,out_dict,t1,t2,w1,w1
				flush()
				continue
			if mode=="tensor1":
				if t1.dim()==1:
					t1[w1:w2]=t2[w1:w2]
				elif t1.dim()==2:
					t1[w1:w2,:]=t2[w1:w2,:]
				elif t1.dim()==3:
					t1[w1:w2,:,:]=t2[w1:w2,:,:]
				elif t1.dim()==4:
					t1[w1:w2,:,:,:]=t2[w1:w2,:,:,:]
			else:
				if t1.dim()==1:
					t1[w1:w2]=t2[w1:w2]
				elif t1.dim()==2:
					t1[:,w1:w2]=t2[:,w1:w2]
				elif t1.dim()==3:
					t1[:,w1:w2,:]=t2[:,w1:w2,:]
				elif t1.dim()==4:
					t1[:,w1:w2,:,:]=t2[:,w1:w2,:,:]
			out_dict[k]=t1.to(torch.float16)
			del w1,w2

		save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
		del w,out_dict,t1,t2
		flush()
	del sd1,sd2

	if type(v) is str:
		if os.path.exists(v):
			log.stamp("bake vae : "+v)
			if win==1:
				print("gui:bake vae : "+os.path.basename(v))

			try:
				vae_dict=load_file(v)
			except:
				if os.path.exists(cache_dir+"/safe_temp"):
					shutil.rmtree(cache_dir+"/safe_temp")
				raise RuntimeError(v+" isn't supported.")
			for k in vae_dict:
				out_dict={}
				out_dict["first_stage_model."+k]=vae_dict[k].to(torch.float16)
				save_file(out_dict,cache_dir+"/safe_temp/first_stage_model."+k+".safetensors")
				del out_dict
			del vae_dict
			flush()
		else:
			if os.path.exists(cache_dir+"/safe_temp"):
				shutil.rmtree(cache_dir+"/safe_temp")
			raise RuntimeError(v+" does not exist.")
		
	log.stamp("output")
	if win==1:
		print("gui:output")
	save_safe(list(sdxl_data),out_path,cache_dir+"/safe_temp")
		
	path=out_path.replace("\\","/")
	path=path.split("/")[-1]
	f=open(cache_dir+"/"+path+".txt","w")
	for i in range(len(ckpts)):
		f.write("ckpt"+str(i+1)+" : "+ckpts[i]+"\n")
	if type(v) is str:
		f.write("vae : "+v+"\n")
	else:
		if v!=-1:
			f.write("vae : "+ckpts[v]+"\n")
		else:
			f.write("vae : None\n")
	f.write("weight : "+str(weights)+"\n")
	if mode=="dare":
		f.write("Dropout probability : "+str(dp)+"\n")
		f.write("seed : "+str(seed)+"\n")
	f.close()
	
	log.stamp("end")

def mergeckpt(ckpts,weights,v,out_path,mode="normal",dp=0,seed=0,token=""):
	token,_,_,_=get_token("","","","")
	params={
		"ckpts":ckpts,
		"weights":weights,
		"v":v,
		"out_path":out_path,
		"mode":mode,
		"dp":dp,
		"seed":seed,
		"token":token,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	run_func("merge_ckpt_anima",os.path.dirname(out_path))