import FreeSimpleGUI as sg
import threading
import json
import os

from ..common.dl import dlc
from ..common.icon import (
	green_icon,
	red_icon
)
from .. import (
	home_dir,
	cache_dir
)

eee="_civitai_dl"

class civitai_dl:
	def run(self,i,path,win):
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
		win["info"+eee].update("downloading")
		try:
			with open(home_dir+"/token.json","r") as f:
				d = json.load(f)
			t=d["civitai_token"]
		except:
			try:
				win["info"+eee].update("error")
				win.set_icon(pngbase64=green_icon)
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			except:
				pass
			return
		try:
			dlc(i,path,t)
			try:
				win["info"+eee].update("fin")
				win.set_icon(pngbase64=green_icon)
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			except:
				pass
		except:
			try:
				win["info"+eee].update("error")
				win.set_icon(pngbase64=green_icon)
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			except:
				pass
			return
	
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