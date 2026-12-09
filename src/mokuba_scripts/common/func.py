import functools
print = functools.partial(print, flush=True)
from datetime import datetime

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
			com=com+" "+str(need_min)+"min"+str(need_sec)+"sec"
		print(n.strftime("%Y/%m/%d %H:%M:%S")+"|["+self.tool+"] "+com)
	
import torch

def str_to_dtype(p):
	if p == "bf16":
		return torch.bfloat16
	elif p == "fp16":
		return torch.float16
	else:
		return torch.float