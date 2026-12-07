import torch
import os
from safetensors.torch import save_file
import re

from ..common.diff2 import diff2sdxl
from ..common.dl import dlc
from ..common.icon import (
	green_icon,
	red_icon
)
from ..common.func import str_to_dtype
from .. import cache_dir

CLAMP_QUANTILE=0.99
eee="_merge_lora_sdxl"

def mergelora(
	loras=[],
	weights=[],
	precision="float",
	save_precision="fp16",
	new_rank=16,
	new_conv_rank=None,
	device=None,
	save_to=None,
	meta_dict=None,
	dof=False,
	win=None,
	token="",
):
	if win!=None:
		win.set_icon(pngbase64=red_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=True)
	if len(loras) != len(weights):
		try:
			win["info"+eee].update("number of models must be equal to number of ratios.")
			win.set_icon(pngbase64=green_icon)
			for k1 in win.key_dict:
				if k1.startswith("RUN"):
					win[k1].Update(disabled=False)
		except:
			print("number of models must be equal to number of ratios.")
		return

	merge_dtype = str_to_dtype(precision)
	save_dtype = str_to_dtype(save_precision)

	new_conv_rank = new_conv_rank if new_conv_rank is not None else new_rank
	sds=[]
	keys=[]
	safe_folder=save_to.removesuffix(os.path.basename(save_to))
	box=diff2sdxl()
	for i in range(len(loras)):
		lora=str(loras[i])
		m=re.match(r"[0-9]+$",lora)
		if m!=None:
			ver_id=lora
			lora=safe_folder+lora+".safetensors"
			loras[i]=lora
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
			dlc(ver_id,lora,token)
		sd=box.lora(lora)
		if sd=={}:
			try:
				win["info"+eee].update(os.path.basename(lora)+" isn't supported.")
				win.set_icon(pngbase64=green_icon)
				for k1 in win.key_dict:
					if k1.startswith("RUN"):
						win[k1].Update(disabled=False)
			except:
				print(os.path.basename(lora)+" isn't supported.")
			return
		sds.append(sd)
		keys=keys+list(sd)

	keys=list(set(keys))
	key_sum=len(keys)
	key_count=0
	merged_lora_sd={}

	if win==None:
		print("svd")

	for k in keys:
		key_count=key_count+1
		try:
			if win!=None:
				win["info"+eee].update("svd : "+str(key_count)+"/"+str(key_sum))
			else:
				print("\r"+str(key_count)+"/"+str(key_sum),end="")
		except:
			print("\r"+str(key_count)+"/"+str(key_sum),end="")
		if not(k.endswith(".lora_down.weight")):
			continue

		first_take=True
		for i in range(len(sds)):
			if not(k in sds[i]):
				continue
			wa=sds[i].pop(k)
			wb=sds[i].pop(k.replace(".lora_down.weight",".lora_up.weight"))
			if torch.any(torch.isnan(wa)) or torch.any(torch.isnan(wb)):
				try:
					win["info"+eee].update(os.path.basename(loras[i])+" has nan.")
					win.set_icon(pngbase64=green_icon)
					for k1 in win.key_dict:
						if k1.startswith("RUN"):
							win[k1].Update(disabled=False)
				except:
					print("")
					print(os.path.basename(loras[i])+" has nan.")
				return

			network_dim = wa.size()[0]
			alpha=sds[i].pop(k.replace(".lora_down.weight",".alpha"),network_dim)
			in_dim = wa.size()[1]
			out_dim = wb.size()[0]
			conv2d = len(wa.size()) == 4
			kernel_size = None if not conv2d else wa.size()[2:4]
			scale = alpha / network_dim

			if first_take:
				mat = torch.zeros((out_dim, in_dim, *kernel_size) if conv2d else (out_dim, in_dim), dtype=merge_dtype)
				first_take=False

			if device:
				mat = mat.to(device)
				wb = wb.to(device)
				wa = wa.to(device)
				scale = scale.to(device)
				
			if not conv2d:
				mat = mat + weights[i] * (wb @ wa) * scale
			elif kernel_size == (1, 1):
				mat = (
					mat
					+ weights[i]
					* (wb.squeeze(3).squeeze(2) @ wa.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
					* scale
				)
			else:
				conved = torch.nn.functional.conv2d(wa.permute(1, 0, 2, 3), wb).permute(1, 0, 2, 3)
				mat = mat + weights[i] * conved * scale

		conv2d = len(mat.size()) == 4
		kernel_size = None if not conv2d else mat.size()[2:4]
		conv2d_3x3 = conv2d and kernel_size != (1, 1)
		out_dim, in_dim = mat.size()[0:2]

		if conv2d:
			if conv2d_3x3:
				mat = mat.flatten(start_dim=1)
			else:
				mat = mat.squeeze()

		module_new_rank = new_conv_rank if conv2d_3x3 else new_rank
		module_new_rank = min(module_new_rank, in_dim, out_dim)

		U, S, Vh = torch.linalg.svd(mat)

		U = U[:, :module_new_rank]
		S = S[:module_new_rank]
		U = U @ torch.diag(S)

		Vh = Vh[:module_new_rank, :]

		dist = torch.cat([U.flatten(), Vh.flatten()])
		hi_val = torch.quantile(dist, CLAMP_QUANTILE)
		low_val = -hi_val

		U = U.clamp(low_val, hi_val)
		Vh = Vh.clamp(low_val, hi_val)

		if conv2d:
			U = U.reshape(out_dim, module_new_rank, 1, 1)
			Vh = Vh.reshape(module_new_rank, in_dim, kernel_size[0], kernel_size[1])

		up_weight = U
		down_weight = Vh
		a=torch.tensor(module_new_rank).to(save_dtype)

		if type(up_weight) == torch.Tensor and up_weight.dtype.is_floating_point and up_weight.dtype != save_dtype:
			up_weight=up_weight.to(save_dtype)
		if type(down_weight) == torch.Tensor and down_weight.dtype.is_floating_point and down_weight.dtype != save_dtype:
			down_weight=down_weight.to(save_dtype)

		merged_lora_sd[k.replace(".lora_down.weight",".lora_up.weight")] = up_weight.to("cpu").contiguous()
		merged_lora_sd[k] = down_weight.to("cpu").contiguous()
		merged_lora_sd[k.replace(".lora_down.weight",".alpha")]=a.to("cpu").contiguous()

	if isinstance(meta_dict, dict):
		save_file(merged_lora_sd,save_to,metadata=meta_dict)
	else:
		save_file(merged_lora_sd,save_to)
	if dof:
		for lora in loras:
			os.remove(lora)
			path=lora.replace("\\","/")
			path=path.split("/")[-1]
			os.remove(cache_dir+"/"+path+".txt")
	try:
		win["info"+eee].update("fin")
		win.set_icon(pngbase64=green_icon)
		for k1 in win.key_dict:
			if k1.startswith("RUN"):
				win[k1].Update(disabled=False)
	except:
		print("")
		print("fin")
