import FreeSimpleGUI as sg
import threading
import json
import os

from ..tool.change_dim import (
	choices,
	eee
)
from .. import (
	home_dir,
	cache_dir
)
from ..common.func import gui_func

class change_dim:
	def run(self,path,precision,save_precision,new_rank,new_conv_rank,device,win):
		params={
			"path":path,
			"precision":precision,
			"save_precision":save_precision,
			"new_rank":new_rank,
			"new_conv_rank":new_conv_rank,
			"device":device,
			"win":1
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()

		gui_func("change_dim",win,os.path.dirname(path))
	def layout(self):
		keys=['ckpt',"dim"]
		grp_rclick_menu={}
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]
			
		layout =[
			[
				sg.Text("lora"),
				sg.InputText(key='ckpt'+eee,right_click_menu=grp_rclick_menu["ckpt"+eee]),
				sg.FileBrowse('select file', file_types=(('safetensors file', '.safetensors'),),initial_folder=home_dir),
			],
			[
					sg.Text("dim"), sg.InputText(key='dim'+eee,right_click_menu=grp_rclick_menu["dim"+eee]),
			],
			[
					sg.Text("dtype"), sg.Combo(default_value="fp16",values=choices,key="dtype"+eee),
			],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
		
		return sg.Frame('change_dim', layout,key="change_dim")
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["ckpt"+eee]!="" and values["dim"+eee]!="":
				try:
					dim=int(values["dim"+eee])
					if dim<=0:
						dim=8
				except:
					dim=8
				self.thread1 = threading.Thread(target=self.run,args=(values["ckpt"+eee],"fp32",values["dtype"+eee],dim,None,None,window))
				self.thread1.start()
		return self,False
		
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass