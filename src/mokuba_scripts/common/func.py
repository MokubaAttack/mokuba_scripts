from datetime import datetime
from colorama import Fore
import re
import os
import sys
import subprocess
import shutil
import torch

from .. import (
	cache_dir,
	py_path
)
from mokuba_scripts.common.icon import (
	green_icon,
	red_icon
)

def ipython_except(exc_tuple=None, filename=None, tb_offset=None, exception_only=False, running_compiled_code=False):
	new_exc_tuple = exc_tuple or sys.exc_info()
	m=re.match(r"<class '.*SomeError'>",str(new_exc_tuple[0]))
	if m!=None:
		return print(new_exc_tuple[1])
	else:
		return __showtraceback__(exc_tuple, filename, tb_offset, exception_only, running_compiled_code)
		
def python_except(etype, value, tb):
	m=re.match(r"<class '.*SomeError'>",str(etype))
	if m!=None:
		return print(value)
	else:
		return sys.__excepthook__(etype, value, tb)
		
try:
	ip = get_ipython()
	try:
		__showtraceback__==None
	except:
		__showtraceback__=ip.showtraceback
	ip.showtraceback=ipython_except
except:
	sys.excepthook=python_except

class log_time:
	def __init__(self,tool):
		self.tool=tool
		self.printend="\n"
	def stamp(self,com):
		s=""
		n=datetime.now()
		m1=re.match(r"^([0-9]+)\s/\s([0-9]+)$",com)
		if m1==None:
			if com.startswith("start"):
				self.start=round(n.timestamp())
			elif com=="end":
				self.end=round(n.timestamp())
				need=self.end-self.start
				need_min=int(need/60)
				need_sec=need-60*need_min
				com="end"+" : "+str(need_min)+"min"+str(need_sec)+"sec"
			if self.printend=="":
				s="\n"
				self.printend="\n"
		else:
			self.printend=""
			s="\r"
		output=s+n.strftime("%Y/%m/%d %H:%M:%S")+"|["+self.tool+"] "+com
		print(output,flush=True,end=self.printend)
	def run_stamp(self,com):
		result = re.findall(r'[0-9]+-[0-9]+-[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|', com)
		for r in result:
			r1=r.replace("-","/")
			com=com.replace(r,r1)
		result = list(re.finditer(r'[0-9]+/[0-9]+/[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|', com))
		l=len(result)
		lines=[]
		for i in range(l):
			r=result.pop(-1)
			line=com[r.span()[0]:]
			lines=[line]+lines
			com=com.removesuffix(line)
		for com in lines:
			s=""
			m1=re.match(r"([0-9]+/[0-9]+/[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|\[.+\]\s)(.+)",com)
			m3=re.match(r"([0-9]+/[0-9]+/[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|\[lycoris\])-INFO:\s(.+)",com)
			if m1!=None:
				m2=re.match(r"(.+)\s:\s(.+)",m1.group(2))
				m4=re.match(r"^([0-9]+)\s/\s([0-9]+)$",m1.group(2))
				if m4==None:
					if m2!=None:
						if m2.group(1)=="start" or m2.group(1)=="end":
							com=m1.group(1)+Fore.CYAN+m2.group(1)+Fore.RESET+" : "+m2.group(2)
						else:
							com=m1.group(1)+Fore.GREEN+m2.group(1)+Fore.RESET+" : "+m2.group(2)
					elif m1.group(2)=="start" or m1.group(2)=="end":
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
				com=m3.group(1)+" "+Fore.GREEN+"INFO"+Fore.RESET+" : "+m3.group(2)
				if self.printend=="":
					s="\n"
					self.printend="\n"
			output=s+com
			print(output,end=self.printend,flush=True)
		return lines
		
	def error(self,com):
		s=""
		n=datetime.now()
		if self.printend=="":
			s="\n"
			self.printend="\n"
		output=s+n.strftime("%Y/%m/%d %H:%M:%S")+"|["+self.tool+"] "+Fore.RED+com+Fore.RESET
		print(output,flush=True,end=self.printend)
		
def str_to_dtype(p):
	if p == "bf16":
		return torch.bfloat16
	elif p == "fp16":
		return torch.float16
	else:
		return torch.float

class SomeError(Exception):
	def __init__(self, msg,out):
		self.file=out+"/"+os.path.basename(msg)
		if not(os.path.exists(out)):
			os.makedirs(out)
		shutil.copy(msg,self.file)
		os.remove(msg)
	def __str__(self):
		f=open(self.file,"r")
		out=f.read()+Fore.RED+"save error log in "+self.file+Fore.RESET
		f.close()
		return out
	def gui_msg(self):
		return "SomeError: save error log in "+self.file

def run_func(tool,out):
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
		raise SomeError(cache_dir+"/error_"+tool+".txt",out)
		
def gui_func(tool,win,out):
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
		err=SomeError(cache_dir+"/error_"+tool+".txt",out)
		log.error(err.gui_msg())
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
		
