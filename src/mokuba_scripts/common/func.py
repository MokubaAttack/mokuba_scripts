from datetime import datetime
from colorama import Fore
import re
import os

class log_time:
	def __init__(self,tool):
		self.tool=tool
		self.printend="\n"
		
		value=os.environ.get("stamp_color","1")
		if value=="1":
			self.color={
				"red":Fore.RED,
				"green":Fore.GREEN,
				"reset":Fore.RESET,
				"cyan":Fore.CYAN,
			}
		else:
			self.color={
				"red":"",
				"green":"",
				"reset":"",
				"cyan":"",
			}
	def stamp(self,com):
		s=""
		n=datetime.now()
		m2=re.match(r"(.+)\s:\s(.+)",com)
		m1=re.match(r"^([0-9]+)\s/\s([0-9]+)$",com)
		if m1==None:
			if m2!=None:
				if m2.group(1)=="error":
					com=self.color["red"]+m2.group(2)+self.color["reset"]
				else:
					com=self.color["green"]+m2.group(1)+self.color["reset"]+" : "+m2.group(2)
			elif com=="start":
				self.start=round(n.timestamp())
				com=self.color["cyan"]+"start"+self.color["reset"]
			elif com=="end":
				self.end=round(n.timestamp())
				need=self.end-self.start
				need_min=int(need/60)
				need_sec=need-60*need_min
				com=self.color["cyan"]+"end"+" "+str(need_min)+"min"+str(need_sec)+"sec"+self.color["reset"]
			else:
				com=self.color["green"]+com+self.color["reset"]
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
		m3=re.match(r"([0-9]+-[0-9]+-[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|\[lycoris:[0-9]+\])-INFO:\s(.+)",com)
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
		
import torch

def str_to_dtype(p):
	if p == "bf16":
		return torch.bfloat16
	elif p == "fp16":
		return torch.float16
	else:
		return torch.float
		
def get_error(file):
	f=open(file,"r")
	lines=[]
	for line in f:
		lines+=[line.strip()]
	f.close()
	return lines[-1]
