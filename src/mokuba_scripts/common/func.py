from datetime import datetime
from colorama import init, Fore
import re

init(autoreset=True)

class log_time:
	def __init__(self,tool):
		self.tool=tool
	def stamp(self,com):
		n=datetime.now()
		if com=="start":
			self.start=round(n.timestamp())
		elif com=="end":
			self.end=round(n.timestamp())
			need=self.end-self.start
			need_min=int(need/60)
			need_sec=need-60*need_min
			com="end "+str(need_min)+"min"+str(need_sec)+"sec"
		print(n.strftime("%Y/%m/%d %H:%M:%S")+"|["+self.tool+"] "+com)
	
import torch

def str_to_dtype(p):
	if p == "bf16":
		return torch.bfloat16
	elif p == "fp16":
		return torch.float16
	else:
		return torch.float
		
def color_stamp(com):
	m1=re.match(r"([0-9]+/[0-9]+/[0-9]+\s[0-9]+:[0-9]+:[0-9]+\|\[.+\]\s)(.+)",com)
	if m1!=None:
		if m1.group(2).startswith("start") or m1.group(2).startswith("end"):
			com=m1.group(1)+Fore.CYAN+m1.group(2)
		m2=re.match(r"(.+)\s:\s(.+)",m1.group(2))
		if m2!=None:
			com=m1.group(1)+Fore.GREEN+m2.group(1)+Fore.RESET+" : "+m2.group(2)
	elif com.startswith("error : look at"):
		com=Fore.RED+com
	print(com)