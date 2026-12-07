import json
import os
import datetime
import subprocess
import sys
from accelerate.commands import accelerate_cli

from ..common.yaml import (
	mk_yaml,
	get_dev
)
from .. import cache_dir
from ..common.func import log_time

path=__file__.replace("\\","/")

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
	start_log=log_time(True)
	start=start_log[1]
	print(start_log[0]+"start")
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
	"clip_skip":clip_skip
	}
	if gpu_num==1:
		params["device"]=get_dev()
	else:
		params["device"]=None
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	path1=path.replace("tool/run.py","run/anima_run.py")
	path2=mk_yaml(gpu_num)
	exe_path=sys.executable
	if gpu_num==1:
		args=[exe_path,path1]
	else:
		acc_path=accelerate_cli.__file__
		args=[exe_path,acc_path,"launch","--config_file",path2,"--main_process_port","0",path1]
	fe=open(cache_dir+"/error_"+str(start)+".txt","w")
	fo=open(cache_dir+"/log_"+str(start)+".txt","w")
	fo.write("input parameters\n")
	for k in params:
		fo.write(k+" : "+str(params[k])+"\n")
	fo.write(start_log[0]+"start\n")
	fo.close()
	res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env=os.environ.copy())
	code=0
	for line in res.stdout:
		line=line.strip()
		if line=="end_mokuba_scripts":
			code+=1
			continue
		elif line.startswith("Tile "):
			continue
		print(line)
		fo=open(cache_dir+"/log_"+str(start)+".txt","a")
		fo.write(line+"\n")
		fo.close()
	res.wait()
	fe.close()
	if code!=gpu_num:
		if gui:
			print(log_time()+"error : look at "+cache_dir+"/error_"+str(start)+".txt")
		else:
			raise RuntimeError("look at "+cache_dir+"/error_"+str(start)+".txt")
	else:
		os.remove(cache_dir+"/error_"+str(start)+".txt")

	if os.path.exists(cache_dir+"/params.json"):
		os.remove(cache_dir+"/params.json")
	if os.path.exists(path2):
		os.remove(path2)

	end_log=log_time(True)
	end=end_log[1]
	print(end_log[0]+"fin "+str(datetime.timedelta(seconds=end-start)))
	fo=open(cache_dir+"/log_"+str(start)+".txt","a")
	fo.write(end_log[0]+"fin "+str(datetime.timedelta(seconds=end-start)))
	fo.close()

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
	start_log=log_time(True)
	start=start_log[1]
	print(start_log[0]+"start")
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
	if gpu_num==1:
		params["device"]=get_dev()
	else:
		params["device"]=None
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	path1=path.replace("tool/run.py","run/sdxl_run.py")
	path2=mk_yaml(gpu_num)
	exe_path=sys.executable
	if gpu_num==1:
		args=[exe_path,path1]
	else:
		acc_path=accelerate_cli.__file__
		args=[exe_path,acc_path,"launch","--config_file",path2,"--main_process_port","0",path1]
	fe=open(cache_dir+"/error_"+str(start)+".txt","w")
	fo=open(cache_dir+"/log_"+str(start)+".txt","w")
	fo.write("input parameters\n")
	for k in params:
		fo.write(k+" : "+str(params[k])+"\n")
	fo.write(start_log[0]+"start\n")
	fo.close()
	res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env=os.environ.copy())
	code=0
	for line in res.stdout:
		line=line.strip()
		if line=="end_mokuba_scripts":
			code+=1
			continue
		elif line.startswith("Tile "):
			continue
		print(line)
		fo=open(cache_dir+"/log_"+str(start)+".txt","a")
		fo.write(line+"\n")
		fo.close()
	res.wait()
	fe.close()
	if code!=gpu_num:
		if gui:
			print(log_time()+"error : look at "+cache_dir+"/error_"+str(start)+".txt")
		else:
			raise RuntimeError("look at "+cache_dir+"/error_"+str(start)+".txt")
	else:
		os.remove(cache_dir+"/error_"+str(start)+".txt")

	if os.path.exists(cache_dir+"/params.json"):
		os.remove(cache_dir+"/params.json")
	if os.path.exists(path2):
		os.remove(path2)

	end_log=log_time(True)
	end=end_log[1]
	print(end_log[0]+"fin "+str(datetime.timedelta(seconds=end-start)))
	fo=open(cache_dir+"/log_"+str(start)+".txt","a")
	fo.write(end_log[0]+"fin "+str(datetime.timedelta(seconds=end-start)))
	fo.close()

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
	start_log=log_time(True)
	start=start_log[1]
	print(start_log[0]+"start")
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
	if gpu_num==1:
		params["device"]=get_dev()
	else:
		params["device"]=None
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
	
	path1=path.replace("tool/run.py","run/sd_run.py")
	path2=mk_yaml(gpu_num)
	exe_path=sys.executable
	if gpu_num==1:
		args=[exe_path,path1]
	else:
		acc_path=accelerate_cli.__file__
		args=[exe_path,acc_path,"launch","--config_file",path2,"--main_process_port","0",path1]
	fe=open(cache_dir+"/error_"+str(start)+".txt","w")
	fo=open(cache_dir+"/log_"+str(start)+".txt","w")
	fo.write("input parameters\n")
	for k in params:
		fo.write(k+" : "+str(params[k])+"\n")
	fo.write(start_log[0]+"start\n")
	fo.close()
	res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env=os.environ.copy())
	code=0
	for line in res.stdout:
		line=line.strip()
		if line=="end_mokuba_scripts":
			code+=1
			continue
		elif line.startswith("Tile "):
			continue
		print(line)
		fo=open(cache_dir+"/log_"+str(start)+".txt","a")
		fo.write(line+"\n")
		fo.close()
	res.wait()
	fe.close()
	if code!=gpu_num:
		if gui:
			print(log_time()+"error : look at "+cache_dir+"/error_"+str(start)+".txt")
		else:
			raise RuntimeError("look at "+cache_dir+"/error_"+str(start)+".txt")
	else:
		os.remove(cache_dir+"/error_"+str(start)+".txt")

	if os.path.exists(cache_dir+"/params.json"):
		os.remove(cache_dir+"/params.json")
	if os.path.exists(path2):
		os.remove(path2)

	end_log=log_time(True)
	end=end_log[1]
	print(end_log[0]+"fin "+str(datetime.timedelta(seconds=end-start)))
	fo=open(cache_dir+"/log_"+str(start)+".txt","a")
	fo.write(end_log[0]+"fin "+str(datetime.timedelta(seconds=end-start)))
	fo.close()
