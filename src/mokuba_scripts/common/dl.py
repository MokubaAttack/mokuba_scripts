import requests
import os
import json
from safetensors.torch import save_file
import torch
import zipfile

from .. import cache_dir
from .func import log_time

def dlc(ver_id,path,token,win=0):
	log=log_time("civitai_dl")
	log.stamp("start")
	if win==1:
		print("gui:download")
	url = "https://civitai.com/api/download/models/"+str(ver_id)+"?token="+str(token)
	data = requests.get(url,stream=True)
	meta_dict={}
	meta_dict["id"]=str(ver_id)
	meta_dict["weight"]=str(1)
	sum=0
	if path.endswith(".safetensors"):
		with open(path, "wb") as fh:
			limit=1024*1024*1024*1024
			dummy_data=b""
			step1=True
			step2=True
			for chunk in data.iter_content(chunk_size=8*1024*1024):
				if step2:
					dummy_data+=chunk
				else:
					fh.write(chunk)
				if len(dummy_data)>8 and step1:
					limit=int.from_bytes(dummy_data[:8],byteorder="little")
					dummy_data=dummy_data[8:]
					step1=False
				if len(dummy_data)>limit and step2:
					head=dummy_data[:limit].decode()
					head_dict=json.loads(head)
					head_dict["__metadata__"]=meta_dict
					head=str(head_dict)
					head=head.replace("'",'"')
					b_data=head.encode()
					b_len=len(b_data).to_bytes(8,byteorder="little")
					fh.write(b_len)
					fh.write(b_data)
					dummy_data=dummy_data[limit:]
					fh.write(dummy_data)
					step2=False
				sum=sum+len(chunk)
				print(f"\rdownload : {sum:,}byte",end="")
				if win==1:
					print(f"\ngui:download : {sum:,}byte")
	else:
		with open(path, "wb") as fh:
			for chunk in data.iter_content(chunk_size=8*1024*1024):
				fh.write(chunk)
				sum=sum+len(chunk)
				print(f"\rdownload : {sum:,}byte",end="")
				if win==1:
					print(f"\ngui:download : {sum:,}byte")

		model = torch.load(path)
		while True:
			i=0
			for k in model:
				if isinstance(model[k],torch.Tensor):
					i+=1
			if i==0:
				model=model[list(model.keys())[0]]
			else:
				break
			if not(isinstance(model,dict)):
				model={}
				break
		for k in model:
			if not(isinstance(model[k],torch.Tensor)):
				del model[k]
		k="."+path.split(".")[-1]
		path=path.replace(k,".safetensors")
		save_file(model,path,metadata=meta_dict)
	print()
	log.stamp("end")

def dlk(ownername,dataname,username,token,path,win=0):
	win=str_to_int(win)
	log=log_time("kaggle_dl")
	log.stamp("start")
	if win==1:
		print("gui:download")
	url="https://www.kaggle.com/api/v1/datasets/download/"+ownername+"/"+dataname

	if token.startswith("KGAT_"):
		res = requests.get(url,stream=True,headers={'Authorization': 'Bearer '+token})
	else:
		res = requests.get(url,stream=True,auth=(username,token))

	sum=0
	with open(cache_dir+'/hogehoge.zip', 'wb') as f:
		for chunk in res.iter_content(chunk_size=8*1024*1024):
			f.write(chunk)
			sum=sum+len(chunk)
			print(f"\rdownload : {sum:,}byte",end="")
			if win==1:
				print(f"\ngui:download : {sum:,}byte")

	with zipfile.ZipFile(cache_dir+'/hogehoge.zip') as myzip:
		myzip.extractall(path)
	os.remove(cache_dir+'/hogehoge.zip')
	print()
	log.stamp("end")
