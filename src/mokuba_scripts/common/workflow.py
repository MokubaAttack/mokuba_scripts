import os
import shutil
import re
from accelerate import PartialState
from lycoris import logger
from lycoris.logging import ColoredFormatter

from ..anima.mokuanipipe import mokuanipipe
from ..sd.mokusdxlpipe import (
	mokusdxlpipe,
	check_control_sdxl
)
from ..sd.mokusdpipe import (
	mokusdpipe,
	check_control_sd
)
from .discord import up_drop
from .flush import flush
from .metadata import plus_meta
from .seed import make_seed
from .dl import dlc
from .. import (
	home_dir,
	cache_dir
)
from .func import (
	log_time,
	str_to_dtype
)

def mokuani(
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
	shift=3.0,
	clip_skip=1,
	device=None,
):
	if not(isinstance(url, list)):
		url=[]
	if len(url)!=3:
		url=[]

	dtype=str_to_dtype(dtype)

	if device==None:
		distributed_state = PartialState()
		dev=distributed_state.device
		process_ind=distributed_state.process_index
		count=distributed_state.num_processes
		is_main_process=distributed_state.is_main_process
	else:
		distributed_state=device
		dev=device
		process_ind=0
		count=1
		is_main_process=True
	log=log_time("mokuani:"+str(process_ind))
	log.stamp(com="start")
	logger.name="lycoris:"+str(process_ind)
	for k in ColoredFormatter.COLORS:
		ColoredFormatter.COLORS[k]=""
	seed,pic_number=make_seed(seed,pic_number,process_ind,count)
	
	safe_folder=out_folder.removesuffix(os.path.basename(out_folder))
	base_safe=str(base_safe)
	m=re.match(r"[0-9]+$",base_safe)
	if m!=None:
		ver_id=base_safe
		base_safe=safe_folder+"ckpt/"+base_safe+".safetensors"
		if not(os.path.exists(base_safe)) and is_main_process:
			if token=="":
				raise RuntimeError("civitai token doesn't input.")
			if not(os.path.exists(safe_folder+"ckpt")):
				os.makedirs(safe_folder+"ckpt")
			log.stamp(com="download ckpt : "+base_safe)
			dlc(ver_id,base_safe,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	if len(loras)!=len(lora_weights):
		raise RuntimeError("the number of lora does not equal the number of lora weight.")
	for i,line in enumerate(loras):
		line=str(line)
		m=re.match(r"[0-9]+$",line)
		if m!=None:
			ver_id=line
			line=safe_folder+"lora/"+line+".safetensors"
			loras[i]=line
			if not(os.path.exists(line)) and is_main_process:
				if token=="":
					raise RuntimeError("civitai token doesn't input.")
				if not(os.path.exists(safe_folder+"lora")):
					os.makedirs(safe_folder+"lora")
				log.stamp(com="download lora : "+line)
				dlc(ver_id,line,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return
		
	if device==None:
		distributed_state.wait_for_everyone()
	pipe=mokuanipipe()
	log.stamp(com="load ckpt : "+base_safe)
	if not(os.path.exists(home_dir+"/AnimaBaseV1")) and is_main_process:
		log.stamp(com="download anima base data : circlestone-labs/Anima-Base-v1.0-Diffusers")
	if base_safe.endswith(".safetensors"):
		pipe.from_safe(path=base_safe,torch_dtype=dtype,device=distributed_state)
	else:
		pipe.from_folder(path=base_safe,torch_dtype=dtype,device=distributed_state)

	pipe.set_scheduler(sample,sgm)

	for line,w in zip(loras,lora_weights):
		if not(line.endswith(".safetensors")):
			line=line+".safetensors"
		log.stamp(com="load lora : "+line+" - "+str(w))
		pipe.load_lycoris(path=line,weight=w)

	if not(os.path.exists(out_folder+"/0")) and is_main_process:
		os.makedirs(out_folder+"/0")
	ut=out_folder.replace("\\","/").split("/")[-1]
	
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	imgs=[]
	for i,s in enumerate(seed):
		log.stamp(com="txt2img : "+str(count*i+process_ind)+"_"+str(s))
		img,meta=pipe.txt2img(
			prompt=prompt,
			n_prompt=n_prompt,
			gs=gs,
			step=step,
			x=x,
			y=y,
			seed=s,
			shift=shift,
			clip_skip=clip_skip,
		)
		imgs.append(img)

		meta["input"]=out_folder+"/0/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
		plus_meta(meta,img)
		if url!=[]:
			drop_path=ut+"/0/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
			up_drop(meta["input"],drop_path,url)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
		flush()	
	
	if mode==0:
		if device==None:
			distributed_state.wait_for_everyone()
		if url!=[] and is_main_process:
			shutil.make_archive('archive_shutil', format='zip', root_dir=out_folder)
			drop_path=ut+".zip"
			up_drop("archive_shutil.zip",drop_path,url)
			os.remove("archive_shutil.zip")
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return
	
	if not(os.path.exists(out_folder+"/1")) and is_main_process:
		os.makedirs(out_folder+"/1")
	
	log.stamp(com="load upscaler : "+Interpolation)
	pipe.make_upscaler(Interpolation,dev)
	x=round(x*up/8)*8
	y=round(y*up/8)*8
	for i,img in enumerate(imgs):
		log.stamp(com="upscale : "+str(count*i+process_ind)+"_"+str(seed[i]))
		imgs[i]=pipe.upscale(img,x,y)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
	pipe.delete_upscaler()

	for i,s in enumerate(seed):
		log.stamp(com="img2img : "+str(count*i+process_ind)+"_"+str(s))
		img,meta=pipe.img2img(
			prompt=prompt,
			n_prompt=n_prompt,
			gs=gs,
			step=step2,
			img=imgs[i],
			seed=s,
			ss=ss,
			hiresfix=True,
			shift=shift,
			clip_skip=clip_skip,
		)
		imgs[i]=img

		meta["input"]=out_folder+"/1/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
		plus_meta(meta,img)
		if url!=[]:
			drop_path=ut+"/1/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
			up_drop(meta["input"],drop_path,url)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
		flush()

	if device==None:
		distributed_state.wait_for_everyone()
	if url!=[] and is_main_process:
		shutil.make_archive('archive_shutil', format='zip', root_dir=out_folder)
		drop_path=ut+".zip"
		up_drop("archive_shutil.zip",drop_path,url)
		os.remove("archive_shutil.zip")
	if device==None:
		distributed_state.wait_for_everyone()
		distributed_state.destroy_process_group()
	log.stamp(com="end")
		
def mokusdxl(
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
	device=None,
):
	if not(isinstance(url, list)):
		url=[]
	if len(url)!=3:
		url=[]

	dtype=str_to_dtype(dtype)

	if device==None:
		distributed_state = PartialState()
		dev=distributed_state.device
		process_ind=distributed_state.process_index
		count=distributed_state.num_processes
		is_main_process=distributed_state.is_main_process
	else:
		distributed_state=device
		dev=device
		process_ind=0
		count=1
		is_main_process=True
	log=log_time("mokusdxl:"+str(process_ind))
	log.stamp(com="start")
	logger.name="lycoris:"+str(process_ind)
	for k in ColoredFormatter.COLORS:
		ColoredFormatter.COLORS[k]=""
	seed,pic_number=make_seed(seed,pic_number,process_ind,count)
	
	safe_folder=out_folder.removesuffix(os.path.basename(out_folder))
	base_safe=str(base_safe)
	m=re.match(r"[0-9]+$",base_safe)
	if m!=None:
		ver_id=base_safe
		base_safe=safe_folder+"ckpt/"+base_safe+".safetensors"
		if not(os.path.exists(base_safe)) and is_main_process:
			if token=="":
				raise RuntimeError("civitai token doesn't input.")
			if not(os.path.exists(safe_folder+"ckpt")):
				os.makedirs(safe_folder+"ckpt")
			log.stamp(com="download ckpt : "+base_safe)
			dlc(ver_id,base_safe,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	vae_safe=str(vae_safe)
	m=re.match(r"[0-9]+$",vae_safe)
	if m!=None:
		ver_id=vae_safe
		vae_safe=safe_folder+"vae/"+vae_safe+".safetensors"
		if not(os.path.exists(vae_safe)) and is_main_process:
			if token=="":
				raise RuntimeError("civitai token doesn't input.")
			if not(os.path.exists(safe_folder+"vae")):
				os.makedirs(safe_folder+"vae")
			log.stamp(com="download vae : "+vae_safe)
			dlc(ver_id,vae_safe,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	if len(loras)!=len(lora_weights):
		raise RuntimeError("the number of lora does not equal the number of lora weight.")
	for i,line in enumerate(loras):
		line=str(line)
		m=re.match(r"[0-9]+$",line)
		if m!=None:
			ver_id=line
			line=safe_folder+"lora/"+line+".safetensors"
			loras[i]=line
			if not(os.path.exists(line)) and is_main_process:
				if token=="":
					raise RuntimeError("civitai token doesn't input.")
				if not(os.path.exists(safe_folder+"lora")):
					os.makedirs(safe_folder+"lora")
				log.stamp(com="download lora : "+line)
				dlc(ver_id,line,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	for i,line in enumerate(pos_emb):
		line=str(line)
		m=re.match(r"[0-9]+$",line)
		if m!=None:
			ver_id=line
			line=safe_folder+"embed/"+line+".safetensors"
			pos_emb[i]=line
			if not(os.path.exists(line)) and is_main_process:
				if token=="":
					raise RuntimeError("civitai token doesn't input.")
				if not(os.path.exists(safe_folder+"embed")):
					os.makedirs(safe_folder+"embed")
				log.stamp(com="download pos_embed : "+line)
				dlc(ver_id,line,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	for i,line in enumerate(neg_emb):
		line=str(line)
		m=re.match(r"[0-9]+$",line)
		if m!=None:
			ver_id=line
			line=safe_folder+"embed/"+line+".safetensors"
			neg_emb[i]=line
			if not(os.path.exists(line)) and is_main_process:
				if token=="":
					raise RuntimeError("civitai token doesn't input.")
				if not(os.path.exists(safe_folder+"embed")):
					os.makedirs(safe_folder+"embed")
				log.stamp(com="download neg_embed : "+line)
				dlc(ver_id,line,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return
				
	if mode!=0 and mode!=1 and ccs!=0 and is_main_process:
		log.stamp(com="download controlnet : OzzyGT/SDXL_Controlnet_Tile_Realistic")
		check_control_sdxl()
		
	if device==None:
		distributed_state.wait_for_everyone()
	pipe=mokusdxlpipe()
	log.stamp(com="load ckpt : "+base_safe)
	if base_safe.endswith(".safetensors"):
		pipe.from_safe(path=base_safe,torch_dtype=dtype,device=distributed_state)
	else:
		pipe.from_folder(path=base_safe,torch_dtype=dtype,device=distributed_state)
		
	if vae_safe!="":
		log.stamp(com="load vae : "+vae_safe)
		pipe.load_vae(vae_path=vae_safe)

	pipe.set_scheduler(sample,sgm)

	for line,w in zip(loras,lora_weights):
		if not(line.endswith(".safetensors")):
			line=line+".safetensors"
		log.stamp(com="load lora : "+line+" - "+str(w))
		pipe.load_lycoris(path=line,weight=w)

	for line in pos_emb:
		if not(line.endswith(".safetensors")):
			line=line+".safetensors"
		log.stamp(com="load pos_embed : "+line)
		pipe.load_pos_embed(line)

	for line in neg_emb:
		if not(line.endswith(".safetensors")):
			line=line+".safetensors"
		log.stamp(com="load neg_embed : "+line)
		pipe.load_neg_embed(line)

	if gpulowmem:
		pipe.set_gpu_lowmem()
	if freezeunet:
		pipe.set_freeze_unet()

	if not(os.path.exists(out_folder+"/0")) and is_main_process:
		os.makedirs(out_folder+"/0")
	ut=out_folder.replace("\\","/").split("/")[-1]
	
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	imgs=[]
	for i,s in enumerate(seed):
		log.stamp(com="txt2img : "+str(count*i+process_ind)+"_"+str(s))
		img,meta=pipe.txt2img(
			prompt=prompt,
			n_prompt=n_prompt,
			gs=gs,
			step=step,
			x=x,
			y=y,
			seed=s,
			cs=cs
		)
		imgs.append(img)

		meta["input"]=out_folder+"/0/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
		plus_meta(meta,img)
		if url!=[]:
			drop_path=ut+"/0/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
			up_drop(meta["input"],drop_path,url)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
		flush()

	if mode==0:
		if device==None:
			distributed_state.wait_for_everyone()
		if url!=[] and is_main_process:
			shutil.make_archive('archive_shutil', format='zip', root_dir=out_folder)
			drop_path=ut+".zip"
			up_drop("archive_shutil.zip",drop_path,url)
			os.remove("archive_shutil.zip")
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	if not(os.path.exists(out_folder+"/1")) and is_main_process:
		os.makedirs(out_folder+"/1")

	log.stamp(com="load upscaler : "+Interpolation)
	pipe.make_upscaler(Interpolation,dev)
	x=round(x*up/8)*8
	y=round(y*up/8)*8
	for i,img in enumerate(imgs):
		log.stamp(com="upscale : "+str(count*i+process_ind)+"_"+str(seed[i]))
		imgs[i]=pipe.upscale(img,x,y)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
	pipe.delete_upscaler()

	for i,s in enumerate(seed):
		log.stamp(com="img2img : "+str(count*i+process_ind)+"_"+str(s))
		img,meta=pipe.img2img(
			prompt=prompt,
			n_prompt=n_prompt,
			gs=gs,
			step=step2,
			img=imgs[i],
			seed=s,
			ss=ss,
			cs=cs,
			hiresfix=True
		)
		imgs[i]=img

		meta["input"]=out_folder+"/1/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
		plus_meta(meta,img)
		if url!=[]:
			drop_path=ut+"/1/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
			up_drop(meta["input"],drop_path,url)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
		flush()

	if mode==1:
		if device==None:
			distributed_state.wait_for_everyone()
		if url!=[] and is_main_process:
			shutil.make_archive('archive_shutil', format='zip', root_dir=out_folder)
			drop_path=ut+".zip"
			up_drop("archive_shutil.zip",drop_path,url)
			os.remove("archive_shutil.zip")
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	if not(os.path.exists(out_folder+"/2")) and is_main_process:
		os.makedirs(out_folder+"/2")

	log.stamp(com="load upscaler : "+Interpolation)
	pipe.make_upscaler(Interpolation,dev)
	if ccs==0:
		x=round(x*up2/8)*8
		y=round(y*up2/8)*8
	else:
		x=round(x*up2/64)*64
		y=round(y*up2/64)*64
	for i,img in enumerate(imgs):
		log.stamp(com="upscale : "+str(count*i+process_ind)+"_"+str(seed[i]))
		imgs[i]=pipe.upscale(img,x,y)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
	pipe.delete_upscaler()
	
	if ccs!=0:
		log.stamp(com="load controlnet : OzzyGT/SDXL_Controlnet_Tile_Realistic")
		pipe.load_cont()

	for i,s in enumerate(seed):
		log.stamp(com="tileup : "+str(count*i+process_ind)+"_"+str(s))
		img,meta=pipe.tileup(
			prompt=qprompt,
			n_prompt=qn_prompt,
			gs=gs,
			step=step3,
			img=imgs[i],
			seed=s,
			ss=ss,
			ccs=ccs,
			cs=cs
		)
		imgs[i]=img
	
		meta["input"]=out_folder+"/2/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
		plus_meta(meta,img)
		if url!=[]:
			drop_path=ut+"/2/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
			up_drop(meta["input"],drop_path,url)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
		flush()

	if device==None:
		distributed_state.wait_for_everyone()
	if url!=[] and is_main_process:
		shutil.make_archive('archive_shutil', format='zip', root_dir=out_folder)
		drop_path=ut+".zip"
		up_drop("archive_shutil.zip",drop_path,url)
		os.remove("archive_shutil.zip")
	if device==None:
		distributed_state.wait_for_everyone()
		distributed_state.destroy_process_group()
	log.stamp(com="end")
	
def mokusd(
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
	device=None,
):
	if not(isinstance(url, list)):
		url=[]
	if len(url)!=3:
		url=[]

	dtype=str_to_dtype(dtype)

	if device==None:
		distributed_state = PartialState()
		dev=distributed_state.device
		process_ind=distributed_state.process_index
		count=distributed_state.num_processes
		is_main_process=distributed_state.is_main_process
	else:
		distributed_state=device
		dev=device
		process_ind=0
		count=1
		is_main_process=True
	log=log_time("mokusd:"+str(process_ind))
	log.stamp(com="start")
	logger.name="lycoris:"+str(process_ind)
	for k in ColoredFormatter.COLORS:
		ColoredFormatter.COLORS[k]=""
	seed,pic_number=make_seed(seed,pic_number,process_ind,count)
	
	safe_folder=out_folder.removesuffix(os.path.basename(out_folder))
	base_safe=str(base_safe)
	m=re.match(r"[0-9]+$",base_safe)
	if m!=None:
		ver_id=base_safe
		base_safe=safe_folder+"ckpt/"+base_safe+".safetensors"
		if not(os.path.exists(base_safe)) and is_main_process:
			if token=="":
				raise RuntimeError("civitai token doesn't input.")
			if not(os.path.exists(safe_folder+"ckpt")):
				os.makedirs(safe_folder+"ckpt")
			log.stamp(com="download ckpt : "+base_safe)
			dlc(ver_id,base_safe,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	vae_safe=str(vae_safe)
	m=re.match(r"[0-9]+$",vae_safe)
	if m!=None:
		ver_id=vae_safe
		vae_safe=safe_folder+"vae/"+vae_safe+".safetensors"
		if not(os.path.exists(vae_safe)) and is_main_process:
			if token=="":
				raise RuntimeError("civitai token doesn't input.")
			if not(os.path.exists(safe_folder+"vae")):
				os.makedirs(safe_folder+"vae")
			log.stamp(com="download vae : "+line)
			dlc(ver_id,vae_safe,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return
	
	if len(loras)!=len(lora_weights):
		raise RuntimeError("the number of lora does not equal the number of lora weight.")
	for i,line in enumerate(loras):
		line=str(line)
		m=re.match(r"[0-9]+$",line)
		if m!=None:
			ver_id=line
			line=safe_folder+"lora/"+line+".safetensors"
			loras[i]=line
			if not(os.path.exists(line)) and is_main_process:
				if token=="":
					raise RuntimeError("civitai token doesn't input.")
				if not(os.path.exists(safe_folder+"lora")):
					os.makedirs(safe_folder+"lora")
				log.stamp(com="download lora : "+line)
				dlc(ver_id,line,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	for i,line in enumerate(pos_emb):
		line=str(line)
		m=re.match(r"[0-9]+$",line)
		if m!=None:
			ver_id=line
			line=safe_folder+"embed/"+line+".safetensors"
			pos_emb[i]=line
			if not(os.path.exists(line)) and is_main_process:
				if token=="":
					raise RuntimeError("civitai token doesn't input.")
				if not(os.path.exists(safe_folder+"embed")):
					os.makedirs(safe_folder+"embed")
				log.stamp(com="download pos_embed : "+line)
				dlc(ver_id,line,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	for i,line in enumerate(neg_emb):
		line=str(line)
		m=re.match(r"[0-9]+$",line)
		if m!=None:
			ver_id=line
			line=safe_folder+"embed/"+line+".safetensors"
			neg_emb[i]=line
			if not(os.path.exists(line)) and is_main_process:
				if token=="":
					raise RuntimeError("civitai token doesn't input.")
				if not(os.path.exists(safe_folder+"embed")):
					os.makedirs(safe_folder+"embed")
				log.stamp(com="download neg_embed : "+line)
				dlc(ver_id,line,token)
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return
				
	if mode!=0 and mode!=1 and ccs!=0 and is_main_process:
		log.stamp(com="download controlnet : lllyasviel/control_v11f1e_sd15_tile")
		check_control_sd()

	if device==None:
		distributed_state.wait_for_everyone()
	pipe=mokusdpipe()
	log.stamp(com="load ckpt : "+base_safe)
	if base_safe.endswith(".safetensors"):
		pipe.from_safe(path=base_safe,torch_dtype=dtype,device=distributed_state)
	else:
		pipe.from_folder(path=base_safe,torch_dtype=dtype,device=distributed_state)
		
	if vae_safe!="":
		log.stamp(com="load vae : "+vae_safe)
		pipe.load_vae(vae_path=vae_safe)

	pipe.set_scheduler(sample,sgm)

	for line,w in zip(loras,lora_weights):
		if not(line.endswith(".safetensors")):
			line=line+".safetensors"
		log.stamp(com="load lora : "+line+" - "+str(w))
		pipe.load_lycoris(path=line,weight=w)

	for line in pos_emb:
		if not(line.endswith(".safetensors")):
			line=line+".safetensors"
		log.stamp(com="load pos_embed : "+line)
		pipe.load_pos_embed(line)

	for line in neg_emb:
		if not(line.endswith(".safetensors")):
			line=line+".safetensors"
		log.stamp(com="load neg_embed : "+line)
		pipe.load_neg_embed(line)

	if gpulowmem:
		pipe.set_gpu_lowmem()
	if freezeunet:
		pipe.set_freeze_unet()

	if not(os.path.exists(out_folder+"/0")) and is_main_process:
		os.makedirs(out_folder+"/0")
	ut=out_folder.replace("\\","/").split("/")[-1]
	
	if os.path.exists(cache_dir+"/stop_thread"):
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	imgs=[]
	for i,s in enumerate(seed):
		log.stamp(com="txt2img : "+str(count*i+process_ind)+"_"+str(s))
		img,meta=pipe.txt2img(
			prompt=prompt,
			n_prompt=n_prompt,
			gs=gs,
			step=step,
			x=x,
			y=y,
			seed=s,
			cs=cs
		)
		imgs.append(img)

		meta["input"]=out_folder+"/0/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
		plus_meta(meta,img)
		if url!=[]:
			drop_path=ut+"/0/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
			up_drop(meta["input"],drop_path,url)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
		flush()

	if mode==0:
		if device==None:
			distributed_state.wait_for_everyone()
		if url!=[] and is_main_process:
			shutil.make_archive('archive_shutil', format='zip', root_dir=out_folder)
			drop_path=ut+".zip"
			up_drop("archive_shutil.zip",drop_path,url)
			os.remove("archive_shutil.zip")
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	if not(os.path.exists(out_folder+"/1")) and is_main_process:
		os.makedirs(out_folder+"/1")

	log.stamp(com="load upscaler : "+Interpolation)
	pipe.make_upscaler(Interpolation,dev)
	x=round(x*up/8)*8
	y=round(y*up/8)*8
	for i,img in enumerate(imgs):
		log.stamp(com="upscale : "+str(count*i+process_ind)+"_"+str(seed[i]))
		imgs[i]=pipe.upscale(img,x,y)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
	pipe.delete_upscaler()

	for i,s in enumerate(seed):
		log.stamp(com="img2img : "+str(count*i+process_ind)+"_"+str(s))
		img,meta=pipe.img2img(
			prompt=prompt,
			n_prompt=n_prompt,
			gs=gs,
			step=step2,
			img=imgs[i],
			seed=s,
			ss=ss,
			cs=cs,
			hiresfix=True
		)
		imgs[i]=img

		meta["input"]=out_folder+"/1/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
		plus_meta(meta,img)
		if url!=[]:
			drop_path=ut+"/1/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
			up_drop(meta["input"],drop_path,url)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
		flush()

	if mode==1:
		if device==None:
			distributed_state.wait_for_everyone()
		if url!=[] and is_main_process:
			shutil.make_archive('archive_shutil', format='zip', root_dir=out_folder)
			drop_path=ut+".zip"
			up_drop("archive_shutil.zip",drop_path,url)
			os.remove("archive_shutil.zip")
		if device==None:
			distributed_state.wait_for_everyone()
			distributed_state.destroy_process_group()
		log.stamp(com="end")
		return

	if not(os.path.exists(out_folder+"/2")) and is_main_process:
		os.makedirs(out_folder+"/2")

	log.stamp(com="load upscaler : "+Interpolation)
	pipe.make_upscaler(Interpolation,dev)
	if ccs==0:
		x=round(x*up2/8)*8
		y=round(y*up2/8)*8
	else:
		x=round(x*up2/64)*64
		y=round(y*up2/64)*64
	for i,img in enumerate(imgs):
		log.stamp(com="upscale : "+str(count*i+process_ind)+"_"+str(seed[i]))
		imgs[i]=pipe.upscale(img,x,y)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
	pipe.delete_upscaler()
	
	if ccs!=0:
		log.stamp(com="load controlnet : lllyasviel/control_v11f1e_sd15_tile")
		pipe.load_cont()

	for i,s in enumerate(seed):
		log.stamp(com="tileup : "+str(count*i+process_ind)+"_"+str(s))
		img,meta=pipe.tileup(
			prompt=qprompt,
			n_prompt=qn_prompt,
			gs=gs,
			step=step3,
			img=imgs[i],
			seed=s,
			ss=ss,
			ccs=ccs,
			cs=cs
		)
		imgs.append(img)

		meta["input"]=out_folder+"/2/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
		plus_meta(meta,img)
		if url!=[]:
			drop_path=ut+"/2/"+str(count*i+process_ind)+"_"+str(s)+".jpg"
			up_drop(meta["input"],drop_path,url)
		if os.path.exists(cache_dir+"/stop_thread"):
			if device==None:
				distributed_state.wait_for_everyone()
				distributed_state.destroy_process_group()
			log.stamp(com="end")
			return
		flush()

	if device==None:
		distributed_state.wait_for_everyone()
	if url!=[] and is_main_process:
		shutil.make_archive('archive_shutil', format='zip', root_dir=out_folder)
		drop_path=ut+".zip"
		up_drop("archive_shutil.zip",drop_path,url)
		os.remove("archive_shutil.zip")
	if device==None:
		distributed_state.wait_for_everyone()
		distributed_state.destroy_process_group()
	log.stamp(com="end")
