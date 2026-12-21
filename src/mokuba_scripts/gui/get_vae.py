import FreeSimpleGUI as sg
import threading
import json
import os

from ..tool.get_vae import eee
from .. import (
	home_dir,
	cache_dir
)
from ..common.func import gui_func
	
class get_vae:
	def run(self,path,dtype,win):
		params={
			"path":path,
			"dtype":dtype,
			"win":1
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()

		gui_func("get_vae",win,os.path.dirname(path))
	def layout(self):
		keys=['ckpt']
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
			[
				sg.InputText(key='ckpt'+eee,right_click_menu=grp_rclick_menu["ckpt"+eee]),
				sg.FileBrowse('select ckpt file', file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),
			],
			[
					sg.Text("dtype"), sg.Combo(default_value="f16",values=["fp32","fp16","bf16"],key="dtype"+eee),
			],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
		
		return sg.Frame('get_vae', layout,key="get_vae")
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["ckpt"]!="":
				self.thread1 = threading.Thread(target=self.run,args=(values["ckpt"+eee],values["dtype"+eee],window))
				self.thread1.start()
		return self,False
		
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
