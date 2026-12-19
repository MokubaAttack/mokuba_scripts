from datetime import datetime
from colorama import Fore
import re

class log_time:
	def __init__(self,tool):
		self.tool=tool
		self.printend="\n"
	def stamp(self,com):
		s=""
		n=datetime.now()
		m1=re.match(r"^([0-9]+)\s/\s([0-9]+)$",com)
		if m1==None:
			if com=="start":
				self.start=round(n.timestamp())
			elif com=="end":
				self.end=round(n.timestamp())
				need=self.end-self.start
				need_min=int(need/60)
				need_sec=need-60*need_min
				com="end"+" "+str(need_min)+"min"+str(need_sec)+"sec"
			if self.printend=="":
				s="\n"
				self.printend="\n"
		else:
			self.printend=""
			s="\r"
		output=s+n.strftime("%Y/%m/%d %H:%M:%S")+"|["+self.tool+"] "+com
		print(output,flush=True,end=self.printend)
	def run_stamp(self,com):
		s=""
		m1=re.match(r"([0-9]+/[0-9]+/[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|\[.+\]\s)(.+)",com)
		m3=re.match(r"([0-9]+-[0-9]+-[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|\[lycoris\])-INFO:\s(.+)",com)
		if m1!=None:
			m2=re.match(r"(.+)\s:\s(.+)",m1.group(2))
			m4=re.match(r"^([0-9]+)\s/\s([0-9]+)$",m1.group(2))
			if m4==None:
				if m2!=None:
					com=m1.group(1)+Fore.GREEN+m2.group(1)+Fore.RESET+" : "+m2.group(2)
				elif m1.group(2).startswith("start") or m1.group(2).startswith("end"):
					com=m1.group(1)+Fore.CYAN+m1.group(2)+Fore.RESET
				else:
					com=m1.group(1)+Fore.GREEN+m1.group(2)+Fore.RESET
				if self.printend=="":
					s="\n"
					self.printend="\n"
			else:
				self.printend=""
				s="\r"
		elif m3!=None:
			com=m3.group(1).replace("-","/")+" "+Fore.GREEN+"INFO"+Fore.RESET+" : "+m3.group(2)
			if self.printend=="":
				s="\n"
				self.printend="\n"
		output=s+com
		print(output,end=self.printend,flush=True)
		
	def error(self,com):
		s=""
		n=datetime.now()
		if self.printend=="":
			s="\n"
			self.printend="\n"
		output=s+n.strftime("%Y/%m/%d %H:%M:%S")+"|["+self.tool+"] "+Fore.RED+com+Fore.RESET
		print(output,flush=True,end=self.printend)
		
import torch

def str_to_dtype(p):
	if p == "bf16":
		return torch.bfloat16
	elif p == "fp16":
		return torch.float16
	else:
		return torch.float
		
class SomeError(Exception):
    def __init__(self, msg):
        file=msg.removeprefix("look at ")
        f=open(file,"r")
        for line in f:
        	line=line.strip()
        	print(line)
        f.close()

import os
import sys
import subprocess

from .. import (
	cache_dir,
	py_path
)
from mokuba_scripts.common.icon import (
	green_icon,
	red_icon
)

def run_func(tool):
	log=log_time(tool)
	exe_path=sys.executable
	args=[exe_path,py_path,tool]
	fe=open(cache_dir+"/error_"+tool+".txt","w")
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
			log.run_stamp(line)
		if not line and res.poll() is not None:
			break
	fe.close()
	if os.path.exists(cache_dir+"/params.json"):
		os.remove(cache_dir+"/params.json")
	if code!=1:
		raise SomeError("look at "+cache_dir+"/error_"+tool+".txt")
		
def gui_func(tool,win):
	log=log_time(tool)
	win.set_icon(pngbase64=red_icon)
	for k in win.key_dict:
		if k.startswith("RUN"):
			win[k].Update(disabled=True)
			
	exe_path=sys.executable
	args=[exe_path,py_path,tool]
	fe=open(cache_dir+"/error_"+tool+".txt","w")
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
			if line.startswith("gui:"):
				try:
					win["info_"+tool].update(line.removeprefix("gui:"))
				except:
					pass
			else:
				log.run_stamp(line)
		if not line and res.poll() is not None:
			break
	fe.close()
	if code!=1:
		log.error("SomeError: look at "+cache_dir+"/error"+tool+".txt")
		try:
			win["info_"+tool].update("error")
			win.set_icon(pngbase64=green_icon)
			for k in win.key_dict:
				if k.startswith("RUN"):
					win[k].Update(disabled=False)
		except:
			pass
	else:
		try:
			win["info_"+tool].update("fin")
			win.set_icon(pngbase64=green_icon)
			for k in win.key_dict:
				if k.startswith("RUN"):
					win[k].Update(disabled=False)
		except:
			pass
	if os.path.exists(cache_dir+"/params.json"):
		os.remove(cache_dir+"/params.json")
		
