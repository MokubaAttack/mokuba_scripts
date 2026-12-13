from datetime import datetime
from colorama import (
	init,
	Fore
)
import re

init(autoreset=True)

class log_time:
	def __init__(self,tool):
		self.tool=tool
		self.printend="\n"
	def stamp(self,com):
		s=""
		n=datetime.now()
		m2=re.match(r"(.+)\s:\s(.+)",com)
		if m2!=None:
			if m2.group(1)=="error":
				com=Fore.RED+m2.group(2)
			else:
				com=Fore.GREEN+m2.group(1)+Fore.RESET+" : "+m2.group(2)
		elif com=="start":
			self.start=round(n.timestamp())
			com=Fore.CYAN+"start"
		elif com=="end":
			self.end=round(n.timestamp())
			need=self.end-self.start
			need_min=int(need/60)
			need_sec=need-60*need_min
			com=Fore.CYAN+"end"+" "+str(need_min)+"min"+str(need_sec)+"sec"
		else:
			com=Fore.GREEN+com
		if self.printend=="":
			s="\n"
		print(s+n.strftime("%Y/%m/%d %H:%M:%S")+"|["+self.tool+"] "+com)
	def run_stamp(self,com):
		s=""
		m1=re.match(r"([0-9]+/[0-9]+/[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|\[.+\]\s)(.+)",com)
		if m1!=None:
			m2=re.match(r"(.+)\s:\s(.+)",m1.group(2))
			if m2!=None:
				com=m1.group(1)+Fore.GREEN+m2.group(1)+Fore.RESET+" : "+m2.group(2)
			elif m1.group(2).startswith("start") or m1.group(2).startswith("end"):
				com=m1.group(1)+Fore.CYAN+m1.group(2)
			else:
				com=m1.group(1)+Fore.GREEN+m1.group(2)
		m1=re.match(r"^.+\s:\s[0-9,]+byte$",com)
		m2=re.match(r"^.+\s:\s[0-9]+\s/\s[0-9]+$",com)
		if m1!=None or m2!=None:
			s="\r"
			self.printend=""
		elif self.printend=="":
			self.printend="\n"
			s="\n"
		print(s+com,end=self.printend)
	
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
