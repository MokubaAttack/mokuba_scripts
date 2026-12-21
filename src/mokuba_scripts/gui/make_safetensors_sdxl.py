import FreeSimpleGUI as sg
import threading
import json
import os

from ..tool.make_safetensors_sdxl import eee
from .. import (
	home_dir,
	cache_dir,
	config_dir
)
from ..common.func import gui_func

class make_safetensors_sdxl:
	def run(self,base_path,loras,ws,out_path,vae,token,win):
		log=log_time("make_safetensors_sdxl")
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
		params={
			"base_path":base_path,
			"loras":loras,
			"ws":ws,
			"out_path":out_path,
			"vae":vae,
			"token":token,
			"win":1,
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
		
		gui_func("make_safetensors_sdxl",win,os.path.dirname(out_path))
	def layout(self):
		keys=[
			'ckpt','vae','lora1','lora2','lora3',"out",'w1','w2','w3'
		]
		grp_rclick_menu={}
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]
		layout =[
			[sg.Text("checkpoint file")],
			[sg.InputText(key='ckpt'+eee,right_click_menu=grp_rclick_menu["ckpt"+eee]),sg.FileBrowse('select ckpt', file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("vae file")],
			[sg.InputText(key='vae'+eee,right_click_menu=grp_rclick_menu["vae"+eee]),sg.FileBrowse('select vae', file_types=(('vae file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("lora1 file")],
			[sg.InputText(key='lora1'+eee,right_click_menu=grp_rclick_menu["lora1"+eee]),sg.FileBrowse('select lora', file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.InputText("1.0",key='w1'+eee,right_click_menu=grp_rclick_menu["w1"+eee])],
			[sg.Text("lora2 file")],
			[sg.InputText(key='lora2'+eee,right_click_menu=grp_rclick_menu["lora2"+eee]),sg.FileBrowse('select lora', file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.InputText("1.0",key='w2'+eee,right_click_menu=grp_rclick_menu["w2"+eee])],
			[sg.Text("lora3 file")],
			[sg.InputText(key='lora3'+eee,right_click_menu=grp_rclick_menu["lora3"+eee]),sg.FileBrowse('select lora', file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.InputText("1.0",key='w3'+eee,right_click_menu=grp_rclick_menu["w3"+eee])],
			[sg.Text("out file")],
			[sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('make_safetensors_sdxl', layout,key='make_safetensors_sdxl')
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			base_safe=values["ckpt"+eee]
			loras=[]
			weights=[]
			out_safe=values["out"+eee]
			vae_safe=values["vae"+eee]
			if values["lora1"+eee]!="":
				loras.append(values["lora1"+eee])
				try:
					weights.append(float(values["w1"+eee]))
					window["w1"+eee].update(str(float(values["w1"+eee])))
				except:
					weights.append(1.0)
					window["w1"+eee].update("1.0")
					
			if values["lora2"+eee]!="":
				loras.append(values["lora2"+eee])
				try:
					weights.append(float(values["w2"+eee]))
					window["w2"+eee].update(str(float(values["w2"+eee])))
				except:
					weights.append(1.0)
					window["w2"+eee].update("1.0")
					
			if values["lora3"+eee]!="":
				loras.append(values["lora3"+eee])
				try:
					weights.append(float(values["w3"+eee]))
					window["w3"].update(str(float(values["w3"+eee])))
				except:
					weights.append(1.0)
					window["w3"+eee].update("1.0")
					
			try:
				with open(config_dir+"/token.json","r") as f:
					d = json.load(f)
				t=d["civitai_token"]
			except:
				t=""

			if base_safe!="" and out_safe!="":
				self.thread1 = threading.Thread(target=self.run,args=(base_safe,loras,weights,out_safe,vae_safe,t,window))
				self.thread1.start()
		return self,False
					
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
