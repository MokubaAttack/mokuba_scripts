if __name__ == '__main__':
	from mokuba_scripts.common.workflow import (
		mokuani,
		mokusd,
		mokusdxl
	)
	from mokuba_scripts.tool import (
		imgup,
		accuracy,
		get_vae,
		change_dim,
		merge_lora_anima,
		merge_lora_anima2,
		merge_lora_sdxl,
		merge_lora_sdxl2,
		make_safetensors_anima,
		make_safetensors_sdxl,
		merge_ckpt_anima,
		merge_ckpt_sdxl,
		subtract_ckpt_anima,
		subtract_ckpt_sdxl
	)
	from mokuba_scripts.common.dl import (
		dlc,
		dlk
	)
	from mokuba_scripts.common.discord import (
		up_drop,
		down_drop
	)
	import sys
	import json
	from mokuba_scripts import cache_dir
	
	args=sys.argv
	f=open(cache_dir+'/params.json','r')
	sd=json.load(f)
	f.close()
	if args[1]=="mokuani":
		mokuani(
			base_safe=sd['base_safe'],
			loras=sd['loras'],
			lora_weights=sd['lora_weights'],
			prompt=sd['prompt'],
			n_prompt=sd['n_prompt'],
			step=sd['step'],
			gs=sd['gs'],
			sample=sd['sample'],
			sgm=sd['sgm'],
			pic_number=sd['pic_number'],
			seed=sd['seed'],
			out_folder=sd['out_folder'],
			url=sd['url'],
			x=sd['x'],
			y=sd['y'],
			dtype=sd['dtype'],
			up=sd['up'],
			mode=sd['mode'],
			Interpolation=sd['Interpolation'],
			step2=sd['step2'],
			ss=sd['ss'],
			token=sd['token'],
			shift=sd['shift'],
			clip_skip=sd['clip_skip'],
			device=sd['device'],
		)
	elif args[1]=="mokusd":
		mokusd(
			base_safe=sd['base_safe'],
			loras=sd['loras'],
			lora_weights=sd['lora_weights'],
			prompt=sd['prompt'],
			n_prompt=sd['n_prompt'],
			step=sd['step'],
			gs=sd['gs'],
			sample=sd['sample'],
			sgm=sd['sgm'],
			pic_number=sd['pic_number'],
			seed=sd['seed'],
			out_folder=sd['out_folder'],
			url=sd['url'],
			x=sd['x'],
			y=sd['y'],
			dtype=sd['dtype'],
			up=sd['up'],
			mode=sd['mode'],
			Interpolation=sd['Interpolation'],
			step2=sd['step2'],
			ss=sd['ss'],
			token=sd['token'],
			pos_emb=sd['pos_emb'],
			neg_emb=sd['neg_emb'],
			vae_safe=sd['vae_safe'],
			step3=sd['step3'],
			up2=sd['up2'],
			ccs=sd['ccs'],
			gpulowmem=sd['gpulowmem'],
			freezeunet=sd['freezeunet'],
			cs=sd['cs'],
			qprompt=sd['qprompt'],
			qn_prompt=sd['qn_prompt'],
			device=sd['device'],
		)
	elif args[1]=="mokusdxl":
		mokusdxl(
			base_safe=sd['base_safe'],
			loras=sd['loras'],
			lora_weights=sd['lora_weights'],
			prompt=sd['prompt'],
			n_prompt=sd['n_prompt'],
			step=sd['step'],
			gs=sd['gs'],
			sample=sd['sample'],
			sgm=sd['sgm'],
			pic_number=sd['pic_number'],
			seed=sd['seed'],
			out_folder=sd['out_folder'],
			url=sd['url'],
			x=sd['x'],
			y=sd['y'],
			dtype=sd['dtype'],
			up=sd['up'],
			mode=sd['mode'],
			Interpolation=sd['Interpolation'],
			step2=sd['step2'],
			ss=sd['ss'],
			token=sd['token'],
			pos_emb=sd['pos_emb'],
			neg_emb=sd['neg_emb'],
			vae_safe=sd['vae_safe'],
			step3=sd['step3'],
			up2=sd['up2'],
			ccs=sd['ccs'],
			gpulowmem=sd['gpulowmem'],
			freezeunet=sd['freezeunet'],
			cs=sd['cs'],
			qprompt=sd['qprompt'],
			qn_prompt=sd['qn_prompt'],
			device=sd['device'],
		)
	elif args[1]=="accuracy":
		accuracy.change_func2(path=sd["path"],t=sd["t"],win=sd["win"])
	elif args[1]=="civitai_dl":
		dlc(ver_id=sd["ver_id"],path=sd["path"],token=sd["token"],win=sd["win"])
	elif args[1]=="kaggle_dl":
		dlk(ownername=sd["ownername"],dataname=sd["dataname"],username=sd["username"],token=sd["token"],path=sd["path"],win=sd["win"])
	elif args[1]=="change_dim":
		change_dim.change_func2(
			path=sd["path"],
			precision=sd["precision"],
			save_precision=sd["save_precision"],
			new_rank=sd["new_rank"],
			new_conv_rank=sd["new_conv_rank"],
			device=sd["device"],
			win=sd["win"],
		)
	elif args[1]=="get_vae":
		get_vae.get_func2(path=sd["path"],dtype=sd["dtype"],win=sd["win"])
	elif args[1]=="imgup":
		imgup.up_func2(path=sd["path"],up_path=sd["up_path"],win=sd["win"])
	elif args[1]=="make_safetensors_anima":
		make_safetensors_anima.makesafe2(
			base_path=sd["base_path"],
			loras=sd["loras"],
			ws=sd["ws"],
			out_path=sd["out_path"],
			ff=sd["ff"],
			token=sd["token"],
			win=sd["win"],
		)
	elif args[1]=="make_safetensors_sdxl":
		make_safetensors_sdxl.makesafe2(
			base_path=sd["base_path"],
			loras=sd["loras"],
			ws=sd["ws"],
			out_path=sd["out_path"],
			vae=sd["vae"],
			token=sd["token"],
			win=sd["win"],
		)
	elif args[1]=="merge_ckpt_anima":
		merge_ckpt_anima.mergeckpt2(
			ckpts=sd["ckpts"],
			ws=sd["ws"],
			out_path=sd["out_path"],
			mode=sd["mode"],
			ff=sd["ff"],
			v=sd["v"],
			token=sd["token"],
			win=sd["win"],
		)
	elif args[1]=="merge_ckpt_sdxl":
		merge_ckpt_sdxl.mergeckpt2(
			ckpts=sd['ckpts'],
			weights=sd['weights'],
			v=sd['v'],
			out_path=sd['out_path'],
			mode=sd['mode'],
			dp=sd['dp'],
			seed=sd['seed'],
			token=sd['token'],
			win=sd['win'],
		)
	elif args[1]=="merge_lora_anima":
		merge_lora_anima.mergelora2(
			loras=sd['loras'],
			weights=sd['weights'],
			precision=sd['precision'],
			save_precision=sd['save_precision'],
			new_rank=sd['new_rank'],
			new_conv_rank=sd['new_conv_rank'],
			device=sd['device'],
			save_to=sd['save_to'],
			meta_dict=sd['meta_dict'],
			dof=sd['dof'],
			token=sd['token'],
			win=sd['win'],
		)
	elif args[1]=="merge_lora_anima2":
		merge_lora_anima2.mergelora2(
			loras=sd['loras'],
			weights=sd['weights'],
			precision=sd['precision'],
			save_precision=sd['save_precision'],
			device=sd['device'],
			save_to=sd['save_to'],
			meta_dict=sd['meta_dict'],
			dof=sd['dof'],
			token=sd['token'],
			win=sd['win'],
		)
	elif args[1]=="merge_lora_sdxl":
		merge_lora_sdxl.mergelora2(
			loras=sd['loras'],
			weights=sd['weights'],
			precision=sd['precision'],
			save_precision=sd['save_precision'],
			new_rank=sd['new_rank'],
			new_conv_rank=sd['new_conv_rank'],
			device=sd['device'],
			save_to=sd['save_to'],
			meta_dict=sd['meta_dict'],
			dof=sd['dof'],
			token=sd['token'],
			win=sd['win'],
		)
	elif args[1]=="merge_lora_sdxl2":
		merge_lora_sdxl2.mergelora2(
			loras=sd['loras'],
			weights=sd['weights'],
			precision=sd['precision'],
			save_precision=sd['save_precision'],
			device=sd['device'],
			save_to=sd['save_to'],
			meta_dict=sd['meta_dict'],
			dof=sd['dof'],
			token=sd['token'],
			win=sd['win'],
		)
	elif args[1]=="subtract_ckpt_anima":
		subtract_ckpt_anima.subtractckpt2(
			ckpts=sd['ckpts'],
			dim=sd['dim'],
			out_path=sd['out_path'],
			trans=sd['trans'],
			teco=sd['teco'],
			teen=sd['teen'],
			token=sd['token'],
			win=sd['win'],
		)
	elif args[1]=="subtract_ckpt_sdxl":
		subtract_ckpt_sdxl.subtractckpt2(
			ckpts=sd['ckpts'],
			dim=sd['dim'],
			out_path=sd['out_path'],
			trans=sd['trans'],
			teen1=sd['teen1'],
			teen2=sd['teen2'],
			token=sd['token'],
			win=sd['win'],
		)
	elif args[1]=="dropbox_upload":
		up_drop(path=sd["path"],path2=sd["path2"],url=sd["url"])
	elif args[1]=="dropbox_download":
		down_drop(path=sd["path"],path2=sd["path2"],url=sd["url"])

	print("end_mokuba_scripts")