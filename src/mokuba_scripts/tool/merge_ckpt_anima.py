import os
import shutil
from safetensors.torch import save_file
import torch
import re

from ..anima.animackpt2 import (
	safe2diff,
	folder2diff
)
from ..common.diff2 import diff2anima
from ..common.flush import flush
from ..common.save_safe import save_safe
from ..common.dl import dlc
from ..common.icon import (
	green_icon,
	red_icon
)
from .. import cache_dir

eee="_merge_ckpt_anima"

def mergeckpt(ckpts,ws,out_path,mode="normal",ff=True,v=0,win=None,token=""):
	if win!=None:
		win.set_icon(pngbase64=red_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=True)
		
	if not(out_path.endswith(".safetensors")):
		try:
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
			win["info"+eee].update("the output path is needed to be a safetensors file.")
		except:
			print("the output path is needed to be a safetensors file.")
		return

	safe_folder=out_path.removesuffix(os.path.basename(out_path))
	for ind,path in enumerate(ckpts):
		path=str(path)
		m=re.match(r"[0-9]+$",path)
		if m!=None:
			ver_id=path
			path=safe_folder+path+".safetensors"
			ckpts[ind]=path
			if token=="":
				try:
					win["info"+eee].update("civitai token doesn't input.")
					win.set_icon(pngbase64=green_icon)
					for k1 in win.key_dict:
						if k1.startswith("RUN"):
							win[k1].Update(disabled=False)
				except:
					print("civitai token doesn't input.")
				return
			dlc(ver_id,path,token)
		if not(os.path.exists(path)):
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update(path+" does not exist.")
			except:
				print(path+" does not exist.")
			return

	if not(mode in ["normal","tensor1","tensor2"]):
		mode="normal"

	if os.path.exists(cache_dir+"/safe_temp"):
		shutil.rmtree(cache_dir+"/safe_temp")
	os.mkdir(cache_dir+"/safe_temp")

	if ff:
		ff=(True,True,True,True)
	else:
		ff=(True,True,False,False)

	try:
		win["info"+eee].update("loading "+os.path.basename(ckpts[0]))
	except:
		print("loading "+os.path.basename(ckpts[0]))
	if ckpts[0].endswith(".safetensors"):
		try:
			sd10,sd11,sd12,sd13,n1=safe2diff(path=ckpts[0],trans=ff[0],teco=ff[1],teen=ff[2],vae=ff[3])
		except:
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update("I couldn't load "+os.path.basename(ckpts[0])+".")
			except:
				print("I couldn't load "+os.path.basename(ckpts[0])+".")
			shutil.rmtree(cache_dir+"/safe_temp")
			return
	else:
		try:
			sd10,sd11,sd12,sd13,n1=folder2diff(path=ckpts[0],trans=ff[0],teco=ff[1],teen=ff[2],vae=ff[3])
		except:
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update("I couldn't load "+ckpts[0].replace("\\","/").split("/")[-1]+".")
			except:
				print("I couldn't load "+ckpts[0].replace("\\","/").split("/")[-1]+".")
			shutil.rmtree(cache_dir+"/safe_temp")
			return

	try:
		win["info"+eee].update("loading "+os.path.basename(ckpts[1]))
	except:
		print("loading "+os.path.basename(ckpts[1]))
	if ckpts[1].endswith(".safetensors"):
		try:
			sd20,sd21,sd22,sd23,n2=safe2diff(path=ckpts[1],trans=ff[0],teco=ff[1],teen=ff[2],vae=ff[3])
		except:
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update("I couldn't load "+os.path.basename(ckpts[1])+".")
			except:
				print("I couldn't load "+os.path.basename(ckpts[1])+".")
			shutil.rmtree(cache_dir+"/safe_temp")
			return
	else:
		try:
			sd20,sd21,sd22,sd23,n2=folder2diff(path=ckpts[1],trans=ff[0],teco=ff[1],teen=ff[2],vae=ff[3])
		except:
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update("I couldn't load "+ckpts[1].replace("\\","/").split("/")[-1]+".")
			except:
				print("I couldn't load "+ckpts[1].replace("\\","/").split("/")[-1]+".")
			shutil.rmtree(cache_dir+"/safe_temp")
			return
	if n1!=n2:
		try:
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
			win["info"+eee].update("The ckpts are models of different types.")
		except:
			print("The ckpts are models of different types.")
		shutil.rmtree(cache_dir+"/safe_temp")
		return

	keys0=list(sd10)
	keys1=list(sd11)
	keys2=list(sd12)
	keys3=list(sd13)
	data_dict=[]
	dict_sum=len(keys0+keys1+keys2+keys3)
	key_count=0

	box=diff2anima()

	for k in keys0:
		key_count=key_count+1
		try:
			if win!=None:
				win["info"+eee].update("merging "+str(key_count)+"/"+str(dict_sum))
			else:
				print("\rmerging "+str(key_count)+"/"+str(dict_sum),end="")
		except:
			print("\rmerging "+str(key_count)+"/"+str(dict_sum),end="")

		out_dict={}
		try:
			t1=sd10.pop(k).to(torch.float32)
			t2=sd20.pop(k).to(torch.float32)
		except:
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update("Unsupported Anima checkpoint key: "+k)
			except:
				print("Unsupported Anima checkpoint key: "+k)
			shutil.rmtree(cache_dir+"/safe_temp")
			return

		k=box.trans(k)

		if k.startswith("model.diffusion_model.blocks."):
			ind=int(k.split(".")[3])
			w=ws[ind+1]
		else:
			w=ws[0]

		if mode=="normal":
			out_dict[k]=((1-w)*t1+w*t2).to(torch.bfloat16)

		elif "tensor" in mode:
			w1=(1-w)/2
			w2=w
			w1=round(t1.size()[0]*w1)
			w2=round(t1.size()[0]*(w1+w2))
			if w1==0:
				out_dict[k]=t2.to(torch.bfloat16)
				save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
				del w,out_dict,t1,t2,w1,w1
				continue
			elif w2==0:
				out_dict[k]=t1.to(torch.bfloat16)
				save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
				del w,out_dict,t1,t2,w1,w1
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
				elif t1.dim()==5:
					t1[w1:w2,:,:,:,:]=t2[w1:w2,:,:,:,:]
			else:
				if t1.dim()==1:
					t1[w1:w2]=t2[w1:w2]
				elif t1.dim()==2:
					t1[:,w1:w2]=t2[:,w1:w2]
				elif t1.dim()==3:
					t1[:,w1:w2,:]=t2[:,w1:w2,:]
				elif t1.dim()==4:
					t1[:,w1:w2,:,:]=t2[:,w1:w2,:,:]
				elif t1.dim()==5:
					t1[:,w1:w2,:,:,:]=t2[:,w1:w2,:,:,:]
			out_dict[k]=t1.to(torch.bfloat16)
			del w1,w2

		save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
		data_dict.append(k)
		del w,out_dict,t1,t2
	del sd10,sd20
	flush()

	for k in keys1:
		key_count=key_count+1
		try:
			if win!=None:
				win["info"+eee].update("merging "+str(key_count)+"/"+str(dict_sum))
			else:
				print("\rmerging "+str(key_count)+"/"+str(dict_sum),end="")
		except:
			print("\rmerging "+str(key_count)+"/"+str(dict_sum),end="")

		out_dict={}
		try:
			t1=sd11.pop(k).to(torch.float32)
			t2=sd21.pop(k).to(torch.float32)
		except:
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update("Unsupported Anima checkpoint key: "+k)
			except:
				print("Unsupported Anima checkpoint key: "+k)
			shutil.rmtree(cache_dir+"/safe_temp")
			return

		k=box.teco(k)
		w=ws[29]

		if mode=="normal":
			out_dict[k]=((1-w)*t1+w*t2).to(torch.bfloat16)

		elif "tensor" in mode:
			w1=(1-w)/2
			w2=w
			w1=round(t1.size()[0]*w1)
			w2=round(t1.size()[0]*(w1+w2))
			if w1==0:
				out_dict[k]=t2.to(torch.bfloat16)
				save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
				del w,out_dict,t1,t2,w1,w1
				continue
			elif w2==0:
				out_dict[k]=t1.to(torch.bfloat16)
				save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
				del w,out_dict,t1,t2,w1,w1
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
				elif t1.dim()==5:
					t1[w1:w2,:,:,:,:]=t2[w1:w2,:,:,:,:]
			else:
				if t1.dim()==1:
					t1[w1:w2]=t2[w1:w2]
				elif t1.dim()==2:
					t1[:,w1:w2]=t2[:,w1:w2]
				elif t1.dim()==3:
					t1[:,w1:w2,:]=t2[:,w1:w2,:]
				elif t1.dim()==4:
					t1[:,w1:w2,:,:]=t2[:,w1:w2,:,:]
				elif t1.dim()==5:
					t1[:,w1:w2,:,:,:]=t2[:,w1:w2,:,:,:]
			out_dict[k]=t1.to(torch.bfloat16)
			del w1,w2

		save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
		data_dict.append(k)
		del w,out_dict,t1,t2
	del sd11,sd21
	flush()

	for k in keys2:
		key_count=key_count+1
		try:
			if win!=None:
				win["info"+eee].update("merging "+str(key_count)+"/"+str(dict_sum))
			else:
				print("\rmerging "+str(key_count)+"/"+str(dict_sum),end="")
		except:
			print("\rmerging "+str(key_count)+"/"+str(dict_sum),end="")

		out_dict={}
		try:
			t1=sd12.pop(k).to(torch.float32)
			t2=sd22.pop(k).to(torch.float32)
		except:
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update("Unsupported Anima checkpoint key: "+k)
			except:
				print("Unsupported Anima checkpoint key: "+k)
			shutil.rmtree(cache_dir+"/safe_temp")
			return

		k=box.teen(k)
		w=ws[0]

		if mode=="normal":
			out_dict[k]=((1-w)*t1+w*t2).to(torch.bfloat16)

		elif "tensor" in mode:
			w1=(1-w)/2
			w2=w
			w1=round(t1.size()[0]*w1)
			w2=round(t1.size()[0]*(w1+w2))
			if w1==0:
				out_dict[k]=t2.to(torch.bfloat16)
				save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
				del w,out_dict,t1,t2,w1,w1
				continue
			elif w2==0:
				out_dict[k]=t1.to(torch.bfloat16)
				save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
				del w,out_dict,t1,t2,w1,w1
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
				elif t1.dim()==5:
					t1[w1:w2,:,:,:,:]=t2[w1:w2,:,:,:,:]
			else:
				if t1.dim()==1:
					t1[w1:w2]=t2[w1:w2]
				elif t1.dim()==2:
					t1[:,w1:w2]=t2[:,w1:w2]
				elif t1.dim()==3:
					t1[:,w1:w2,:]=t2[:,w1:w2,:]
				elif t1.dim()==4:
					t1[:,w1:w2,:,:]=t2[:,w1:w2,:,:]
				elif t1.dim()==5:
					t1[:,w1:w2,:,:,:]=t2[:,w1:w2,:,:,:]
			out_dict[k]=t1.to(torch.bfloat16)
			del w1,w2

		save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
		data_dict.append(k)
		del w,out_dict,t1,t2
	del sd12,sd22
	flush()

	for k in keys3:
		key_count=key_count+1
		try:
			if win!=None:
				win["info"+eee].update("merging "+str(key_count)+"/"+str(dict_sum))
			else:
				print("\rmerging "+str(key_count)+"/"+str(dict_sum),end="")
		except:
			print("\rmerging "+str(key_count)+"/"+str(dict_sum),end="")

		out_dict={}
		try:
			t1=sd13.pop(k).to(torch.float32)
			t2=sd23.pop(k).to(torch.float32)
		except:
			try:
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
				win["info"+eee].update("Unsupported Anima checkpoint key: "+k)
			except:
				print("")
				print("Unsupported Anima checkpoint key: "+k)
			shutil.rmtree(cache_dir+"/safe_temp")
			return

		k=box.vae(k)
		w=ws[0]

		if v==1:
			out_dict[k]=t1.to(torch.bfloat16)
		elif v==2:
			out_dict[k]=t2.to(torch.bfloat16)
		else:
			if mode=="normal":
				out_dict[k]=((1-w)*t1+w*t2).to(torch.bfloat16)

			elif "tensor" in mode:
				w1=(1-w)/2
				w2=w
				w1=round(t1.size()[0]*w1)
				w2=round(t1.size()[0]*(w1+w2))
				if w1==0:
					out_dict[k]=t2.to(torch.bfloat16)
					save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
					del w,out_dict,t1,t2,w1,w1
					continue
				elif w2==0:
					out_dict[k]=t1.to(torch.bfloat16)
					save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
					del w,out_dict,t1,t2,w1,w1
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
					elif t1.dim()==5:
						t1[w1:w2,:,:,:,:]=t2[w1:w2,:,:,:,:]
				else:
					if t1.dim()==1:
						t1[w1:w2]=t2[w1:w2]
					elif t1.dim()==2:
						t1[:,w1:w2]=t2[:,w1:w2]
					elif t1.dim()==3:
						t1[:,w1:w2,:]=t2[:,w1:w2,:]
					elif t1.dim()==4:
						t1[:,w1:w2,:,:]=t2[:,w1:w2,:,:]
					elif t1.dim()==5:
						t1[:,w1:w2,:,:,:]=t2[:,w1:w2,:,:,:]
				out_dict[k]=t1.to(torch.bfloat16)
				del w1,w2
		save_file(out_dict,cache_dir+"/safe_temp/"+k+".safetensors")
		data_dict.append(k)
		del w,out_dict,t1,t2
	del sd13,sd23
	flush()

	try:
		win["info"+eee].update("making output")
	except:
		print("")
		print("making output")

	save_safe(data_dict,out_path,cache_dir+"/safe_temp")
		
	path=out_path.replace("\\","/")
	path=path.split("/")[-1]
	f=open(cache_dir+"/"+path+".txt","w")
	for i in range(len(ckpts)):
		f.write("ckpt"+str(i+1)+" : "+ckpts[i]+"\n")
	f.write("weight : "+str(ws)+"\n")
	f.close()

	
	try:
		win.set_icon(pngbase64=green_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=False)
		win["info"+eee].update("fin")
	except:
		print(out_path)
