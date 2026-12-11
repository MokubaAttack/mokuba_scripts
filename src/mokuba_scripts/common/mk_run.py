from .. import cache_dir
import os

con={}
con["anima"]="""from mokuba_scripts.common.workflow import mokuani
import json
from mokuba_scripts import cache_dir

if __name__ == '__main__':
	f=open(cache_dir+'/params.json','r')
	sd=json.load(f)
	f.close()
	
	pipe=mokuani(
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

	print('end_mokuba_scripts')"""

con["sdxl"]="""from mokuba_scripts.common.workflow import mokusdxl
import json
from mokuba_scripts import cache_dir

if __name__ == '__main__':
	f=open(cache_dir+'/params.json','r')
	sd=json.load(f)
	f.close()
	
	pipe=mokusdxl(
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

	print('end_mokuba_scripts')"""
	
con["sd"]="""from mokuba_scripts.common.workflow import mokusd
import json
from mokuba_scripts import cache_dir

if __name__ == '__main__':
	f=open(cache_dir+'/params.json','r')
	sd=json.load(f)
	f.close()
	
	pipe=mokusd(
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

	print('end_mokuba_scripts')"""

def mk_run(tool):
	path=cache_dir+"/run_"+tool+".py"
		
	if not(os.path.exists(path)):
		f=open(path,"w")
		f.write(con[tool])
		f.close()
	else:
		f=open(path,"r")
		con2=f.read()
		f.close()
		if con[tool]!=con2:
			f=open(path,"w")
			f.write(con[tool])
			f.close()
	return path