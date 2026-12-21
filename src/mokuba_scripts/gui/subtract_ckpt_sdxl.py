import threading
import FreeSimpleGUI as sg
import json
import os

from ..tool.subtract_ckpt_sdxl import eee
from .. import (
	home_dir,
	cache_dir,
	config_dir
)
from ..common.func import gui_func

class subtract_ckpt_sdxl:
	def run(self,ckpts,dim,trans,teen1,teen2,out_path,token,win):
		params={
			"ckpts":ckpts,
			"dim":dim,
			"out_path":out_path,
			"trans":trans,
			"teen1":teen1,
			"teen2":teen2,
			"token":token,
			"win":1,
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
		
		gui_func("subtract_ckpt_sdxl",win,os.path.dirname(out_path))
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
			],
			[
				sg.Text("model_tuned"), sg.Input(key="ckpt2"+eee,right_click_menu=grp_rclick_menu["ckpt2"+eee]),
				sg.FileBrowse('select ckpt file', file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),
			],
			[sg.Text("dim"), sg.Input(key="dim"+eee,right_click_menu=grp_rclick_menu["dim"+eee])],
			[sg.Text("output path"), sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Checkbox('unet', default=True, key='unet'+eee),sg.Checkbox('text_encoder', default=True, key='text1'+eee),sg.Checkbox('text_encoder_2', default=True, key='text2'+eee)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('subtract_ckpt_sdxl', layout,key='subtract_ckpt_sdxl')
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["out"+eee]!="" and values["ckpt1"+eee]!="" and values["ckpt2"+eee]!="":
				if values["dim"+eee]=="":
					dim=16
				else:
					try:
						dim=abs(int(values["dim"+eee]))
					except:
						dim=16
				window["dim"+eee].update(str(dim))
				out_path=values["out"+eee]
				paths=[
					values["ckpt1"+eee],values["ckpt2"+eee]
				]

				trans_out=values["unet"+eee]
				teen1_out=values["text1"+eee]
				teen2_out=values["text2"+eee]

				try:
					with open(config_dir+"/token.json","r") as f:
						d = json.load(f)
					token=d["civitai_token"]
				except:
					token=""
				
				self.thread1 = threading.Thread(target=self.run,args=(paths,dim,trans_out,teen1_out,teen2_out,out_path,token,window))
				self.thread1.start()
		return self,False
		
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
	
