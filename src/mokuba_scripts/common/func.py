from datetime import datetime

def log_time(need_epoch=False):
	n=datetime.now()
	n1=n.strftime("%Y/%m/%d %H:%M:%S")+"|[mokuba] "
	n2=round(n.timestamp())
	if need_epoch:
		return (n1,n2)
	return n1
	
import torch

def str_to_dtype(p):
	if p == "bf16":
		return torch.bfloat16
	elif p == "fp16":
		return torch.float16
	else:
		return torch.float