import json
import os
import subprocess
import sys
import shutil

from ..common.yaml import (
	mk_yaml,
	get_dev
)
from .. import (
	cache_dir,
	acc_path,
	py_path
)
from ..common.func import (
	log_time,
	SomeError
)

def mokuani2(
	loras=[],
	lora_weights=[],
	prompt = "",
	n_prompt = "",
	pic_number=10,
	gs=7,
	step=30,
	sample="",
	sgm="",
	seed=0,
	out_folder="data",
	base_safe="base.safetensors",
	url="",
	dtype="fp32",
	x=1024,
	y=1024,
	mode=0,
	up=1.5,
	Interpolation="BILINEAR",
	step2=15,
	ss=0.5,
	token="",
	gpu_num=1,
	shift=3.0,
	clip_skip=1,
	gui=False,
):
	params={
	"loras":loras,
	"lora_weights":lora_weights,
	"prompt":prompt,
	"n_prompt":n_prompt,
	"pic_number":pic_number,
	"gs":gs,
	"step":step,
	"sample":sample,
	"sgm":sgm,
	"seed":seed,
	"out_folder":out_folder,
	"base_safe":base_safe,
	"url":url,
	"dtype":dtype,
	"x":x,
	"y":y,
	"mode":mode,
	"up":up,
	"Interpolation":Interpolation,
	"step2":step2,
	"ss":ss,
	"token":token,
	"shift":shift,
	"clip_skip":clip_skip,
	}
	log=log_time("mokuani")
	start=os.path.basename(out_folder)
	if gpu_num==1:
		params["device"]=get_dev()
	else:
		params["device"]=None
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	path2=mk_yaml(gpu_num)
	exe_path=sys.executable
	if gpu_num==1:
		args=[exe_path,py_path,"mokuani"]
	else:
		args=[exe_path,acc_path,"launch","--config_file",path2,"--main_process_port","0",py_path,"mokuani"]
	fe=open(cache_dir+"/error_"+start+".txt","w")
	fo=open(cache_dir+"/log_"+start+".txt","w")
	fo.write("input parameters\n")
	for k in params:
		fo.write(k+" : "+str(params[k])+"\n")
	fo.close()
	res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env=os.environ.copy())
	code=0
	while True:
		line=res.stdout.readline()
		line=line.strip()
		if line=="end_mokuba_scripts":
			code+=1
			continue
		elif line.startswith("Tile "):
			continue
		elif line!="":
			lines=log.run_stamp(line)
			for l in lines:
				fo=open(cache_dir+"/log_"+start+".txt","a")
				fo.write(l+"\n")
				fo.close()
		if not line and res.poll() is not None:
			break
	fe.close()
	if os.path.exists(cache_dir+"/params.json"):
		os.remove(cache_dir+"/params.json")
	if os.path.exists(path2):
		os.remove(path2)
	if code!=gpu_num:
		if gui:
			shutil.copy(cache_dir+"/error_"+start+".txt",out_folder+"/error_"+start+".txt")
			os.remove(cache_dir+"/error_"+start+".txt")
			log.error("SomeError: look at "+out_folder+"/error_"+start+".txt")
		else:
			raise SomeError(cache_dir+"/error_"+start+".txt",out_folder)
	else:
		os.remove(cache_dir+"/error_"+start+".txt")

def mokusdxl2(
	loras=[],
	lora_weights=[],
	prompt = "",
	n_prompt = "",
	pic_number=10,
	gs=7,
	step=30,
	sample="",
	sgm="",
	seed=0,
	out_folder="data",
	base_safe="base.safetensors",
	url="",
	dtype="fp32",
	x=1024,
	y=1024,
	mode=0,
	up=1.5,
	Interpolation="BILINEAR",
	step2=15,
	ss=0.5,
	pos_emb=[],
	neg_emb=[],
	vae_safe="",
	step3=20,
	up2=1.5,
	ccs=0,
	gpulowmem=False,
	freezeunet=False,
	cs=2,
	qprompt="masterpiece, best quality, ultra detailed",
	qn_prompt="worst quality, low quality, normal quality",
	token="",
	gpu_num=1,
	gui=False,
):
	params={
	"loras":loras,
	"lora_weights":lora_weights,
	"prompt":prompt,
	"n_prompt":n_prompt,
	"pic_number":pic_number,
	"gs":gs,
	"step":step,
	"sample":sample,
	"sgm":sgm,
	"seed":seed,
	"out_folder":out_folder,
	"base_safe":base_safe,
	"url":url,
	"dtype":dtype,
	"x":x,
	"y":y,
	"mode":mode,
	"up":up,
	"Interpolation":Interpolation,
	"step2":step2,
	"ss":ss,
	"token":token,
	"pos_emb":pos_emb,
	"neg_emb":neg_emb,
	"vae_safe":vae_safe,
	"step3":step3,
	"up2":up2,
	"ccs":ccs,
	"gpulowmem":gpulowmem,
	"freezeunet":freezeunet,
	"cs":cs,
	"qprompt":qprompt,
	"qn_prompt":qn_prompt,
	}
	log=log_time("mokusdxl")
	start=os.path.basename(out_folder)
	if gpu_num==1:
		params["device"]=get_dev()
	else:
		params["device"]=None
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	path2=mk_yaml(gpu_num)
	exe_path=sys.executable
	if gpu_num==1:
		args=[exe_path,py_path,"mokusdxl"]
	else:
		args=[exe_path,acc_path,"launch","--config_file",path2,"--main_process_port","0",py_path,"mokusdxl"]
	fe=open(cache_dir+"/error_"+start+".txt","w")
	fo=open(cache_dir+"/log_"+start+".txt","w")
	fo.write("input parameters\n")
	for k in params:
		fo.write(k+" : "+str(params[k])+"\n")
	fo.close()
	res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env=os.environ.copy())
	code=0
	while True:
		line=res.stdout.readline()
		line=line.strip()
		if line=="end_mokuba_scripts":
			code+=1
			continue
		elif line.startswith("Tile "):
			continue
		elif line!="":
			lines=log.run_stamp(line)
			for l in lines:
				fo=open(cache_dir+"/log_"+start+".txt","a")
				fo.write(l+"\n")
				fo.close()
		if not line and res.poll() is not None:
			break
	fe.close()
	if os.path.exists(cache_dir+"/params.json"):
		os.remove(cache_dir+"/params.json")
	if os.path.exists(path2):
		os.remove(path2)
	if code!=gpu_num:
		if gui:
			shutil.copy(cache_dir+"/error_"+start+".txt",out_folder+"/error_"+start+".txt")
			os.remove(cache_dir+"/error_"+start+".txt")
			log.error("SomeError: look at "+out_folder+"/error_"+start+".txt")
		else:
			raise SomeError(cache_dir+"/error_"+start+".txt",out_folder)
	else:
		os.remove(cache_dir+"/error_"+start+".txt")

def mokusd2(
	loras=[],
	lora_weights=[],
	prompt = "",
	n_prompt = "",
	pic_number=10,
	gs=7,
	step=30,
	sample="",
	sgm="",
	seed=0,
	out_folder="data",
	base_safe="base.safetensors",
	url="",
	dtype="fp32",
	x=1024,
	y=1024,
	mode=0,
	up=1.5,
	Interpolation="BILINEAR",
	step2=15,
	ss=0.5,
	pos_emb=[],
	neg_emb=[],
	vae_safe="",
	step3=20,
	up2=1.5,
	ccs=0,
	gpulowmem=False,
	freezeunet=False,
	cs=2,
	qprompt="masterpiece, best quality, ultra detailed",
	qn_prompt="worst quality, low quality, normal quality",
	token="",
	gpu_num=1,
	gui=False,
):
	params={
	"loras":loras,
	"lora_weights":lora_weights,
	"prompt":prompt,
	"n_prompt":n_prompt,
	"pic_number":pic_number,
	"gs":gs,
	"step":step,
	"sample":sample,
	"sgm":sgm,
	"seed":seed,
	"out_folder":out_folder,
	"base_safe":base_safe,
	"url":url,
	"dtype":dtype,
	"x":x,
	"y":y,
	"mode":mode,
	"up":up,
	"Interpolation":Interpolation,
	"step2":step2,
	"ss":ss,
	"token":token,
	"pos_emb":pos_emb,
	"neg_emb":neg_emb,
	"vae_safe":vae_safe,
	"step3":step3,
	"up2":up2,
	"ccs":ccs,
	"gpulowmem":gpulowmem,
	"freezeunet":freezeunet,
	"cs":cs,
	"qprompt":qprompt,
	"qn_prompt":qn_prompt,
	}
	log=log_time("mokusd")
	start=os.path.basename(out_folder)
	if gpu_num==1:
		params["device"]=get_dev()
	else:
		params["device"]=None
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	path2=mk_yaml(gpu_num)
	exe_path=sys.executable
	if gpu_num==1:
		args=[exe_path,py_path,"mokusd"]
	else:
		args=[exe_path,acc_path,"launch","--config_file",path2,"--main_process_port","0",py_path,"mokusd"]
	fe=open(cache_dir+"/error_"+start+".txt","w")
	fo=open(cache_dir+"/log_"+start+".txt","w")
	fo.write("input parameters\n")
	for k in params:
		fo.write(k+" : "+str(params[k])+"\n")
	fo.close()
	res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env=os.environ.copy())
	code=0
	while True:
		line=res.stdout.readline()
		line=line.strip()
		if line=="end_mokuba_scripts":
			code+=1
			continue
		elif line.startswith("Tile "):
			continue
		elif line!="":
			lines=log.run_stamp(line)
			for l in lines:
				fo=open(cache_dir+"/log_"+start+".txt","a")
				fo.write(l+"\n")
				fo.close()
		if not line and res.poll() is not None:
			break
	fe.close()
	if os.path.exists(cache_dir+"/params.json"):
		os.remove(cache_dir+"/params.json")
	if os.path.exists(path2):
		os.remove(path2)
	if code!=gpu_num:
		if gui:
			shutil.copy(cache_dir+"/error_"+start+".txt",out_folder+"/error_"+start+".txt")
			os.remove(cache_dir+"/error_"+start+".txt")
			log.error("SomeError: look at "+out_folder+"/error_"+start+".txt")
		else:
			raise SomeError(cache_dir+"/error_"+start+".txt",out_folder)
	else:
		os.remove(cache_dir+"/error_"+start+".txt")

