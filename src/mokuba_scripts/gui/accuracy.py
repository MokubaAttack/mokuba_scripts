import FreeSimpleGUI as sg
import threading
import json
import os

from .. import home_dir
from ..tool.accuracy import (
	choices,
	eee
)
from ..common.func import gui_func

class accuracy:
	def run(self,path,dtype,win):
		params={
			"path":path,
			"t":dtype,
			"win":1
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()

		gui_func("accuracy",win,os.path.dirname(path))
				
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
			[
				sg.InputText(key='ckpt'+eee,right_click_menu=grp_rclick_menu["ckpt"+eee]),
				sg.FileBrowse('select file', file_types=(('safetensors file', '.safetensors'),),initial_folder=home_dir),
			],
			[
					sg.Text("dtype"), sg.Combo(default_value="fp16",values=choices,key="dtype"+eee),
			],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
		
		return sg.Frame('accuracy', layout,key="accuracy")
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["ckpt"+eee]!="":
				self.thread1 = threading.Thread(target=self.run,args=(values["ckpt"+eee],values["dtype"+eee],window))
				self.thread1.start()
		return self,False

	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass