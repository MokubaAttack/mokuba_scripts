import threading
import FreeSimpleGUI as sg
import json
import os
import subprocess
import sys

from ..tool.subtract_ckpt_anima import eee
from ..common.icon import (
	green_icon,
	red_icon
)
from .. import (
	home_dir,
	cache_dir,
	config_dir,
	py_path
)
from ..common.func import (
	log_time,
	get_error
)

class subtract_ckpt_anima:
	def run(self,ckpts,dim,trans,teco,teen,out_path,token,win):
		log=log_time("subtract_ckpt_anima")
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
		params={
			"ckpts":ckpts,
			"dim":dim,
			"out_path":out_path,
			"trans":trans,
			"teco":teco,
			"teen":teen,
			"token":token,
			"win":1,
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
		
		exe_path=sys.executable
		args=[exe_path,py_path,"subtract_ckpt_anima"]
		fe=open(cache_dir+"/error"+eee+".txt","w")
		res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env={**os.environ.copy(), **{"stamp_color":"0"}})
		code=0
		while True:
			line=res.stdout.readline()
			line=line.strip()
			if line=="end_mokuba_scripts":
				code+=1
				continue
			if line!="":
				if line.startswith("gui:"):
					try:
						win["info"+eee].update(line.removeprefix("gui:"))
					except:
						pass
				else:
					log.run_stamp(line)
			if not line and res.poll() is not None:
				break
		fe.close()
		if code!=1:
			log.stamp("error : "+get_error(cache_dir+"/error"+eee+".txt"))
			try:
				win["info"+eee].update("error")
				win.set_icon(pngbase64=green_icon)
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			except:
				pass
		else:
			try:
				win["info"+eee].update("fin")
				win.set_icon(pngbase64=green_icon)
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			except:
				pass
		if os.path.exists(cache_dir+"/params.json"):
			os.remove(cache_dir+"/params.json")
	def layout(self):
		keys=["ckpt1","ckpt2","out","dim"]
	
		grp_rclick_menu={}
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]
	
		layout=[
			[
				sg.Text("model_org"), sg.Input(key="ckpt1"+eee,right_click_menu=grp_rclick_menu["ckpt1"+eee]),
				sg.FileBrowse('select ckpt file', file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),
				sg.FolderBrowse("select ckpt folder",initial_folder=home_dir,target="ckpt1"+eee)
			],
			[
				sg.Text("model_tuned"), sg.Input(key="ckpt2"+eee,right_click_menu=grp_rclick_menu["ckpt2"+eee]),
				sg.FileBrowse('select ckpt file', file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),
				sg.FolderBrowse("select ckpt folder",initial_folder=home_dir,target="ckpt2"+eee)
			],
			[sg.Text("dim"), sg.Input(key="dim"+eee,right_click_menu=grp_rclick_menu["dim"+eee])],
			[sg.Text("output path"), sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Checkbox('transformer', default=True, key='unet'+eee),sg.Checkbox('text_conditioner', default=True, key='text2'+eee),sg.Checkbox('text_encoder', default=True, key='text1'+eee)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('subtract_ckpt_anima', layout,key='subtract_ckpt_anima')
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["out"+eee]!="" and values["ckpt1"+eee]!="" and values["ckpt2"+eee]!="":
				if values["dim"]=="":
					dim=8
				else:
					try:
						dim=abs(int(values["dim"+eee]))
					except:
						dim=8
				window["dim"+eee].update(str(dim))
				out_path=values["out"+eee]
				paths=[
					values["ckpt1"+eee],values["ckpt2"+eee]
				]

				trans_out=values["unet"+eee]
				teen_out=values["text1"+eee]
				teco_out=values["text2"+eee]

				try:
					with open(config_dir+"/token.json","r") as f:
						d = json.load(f)
					token=d["civitai_token"]
				except:
					token=""
				
				self.thread1 = threading.Thread(target=self.run,args=(paths,dim,trans_out,teco_out,teen_out,out_path,window,token))
				self.thread1.start()
		return self,False
		
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
		