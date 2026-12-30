import FreeSimpleGUI as sg
import threading
import json
import os

from .. import (
	home_dir,
	cache_dir
)
from ..common.func import gui_func
from ..common.get_token import get_token

eee="_civitai_dl"

class civitai_dl:
	def run(self,i,path,win):
		token,_,_,_=get_token("","","","")
		params={
			"ver_id":i,
			"path":path,
			"token":token,
			"win":1
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
			
		gui_func("civitai_dl",win,os.path.dirname(path))
	
	def layout(self):
		keys=['output','id']
		grp_rclick_menu={}
		for k in keys:
			grp_rclick_menu[k+eee]=[
				"",
				[
					"-copy-::"+k+eee,"-cut-::"+k+eee,"-paste-::"+k+eee
				]
			]
	
		layout=[
			[sg.Text("output"), sg.Input(key="output"+eee,right_click_menu=grp_rclick_menu["output"+eee]),sg.FileSaveAs(file_types=(('model file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("version id"), sg.Input(key="id"+eee,right_click_menu=grp_rclick_menu["id"+eee])],
			[sg.Text("information",key="info"+eee)],
			[sg.Button('RUN', key='RUN'+eee),sg.Button('EXIT', key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('civitai_dl', layout,key="civitai_dl")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["output"+eee]!="" and values["id"+eee]!="":
				path=values["output"+eee]
				i=values["id"+eee]
				self.thread1 = threading.Thread(target=self.run,args=(i,path,window))
				self.thread1.start()
		return self,False
	
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass