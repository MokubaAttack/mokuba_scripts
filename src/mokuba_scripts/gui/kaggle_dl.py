import FreeSimpleGUI as sg
import threading
import json

from .. import (
	home_dir,
	cache_dir,
	config_dir
)
from ..common.func import gui_func

eee="_kaggle_dl"

class kaggle_dl:
	def run(self,ownername,dataname,path,win):
		try:
			with open(config_dir+"/token.json","r") as f:
				d = json.load(f)
			t=d["kaggle_token"]
			username=d["kaggle_username"]
		except:
			t=""
			username=""
			
		params={
			"ownername":ownername,
			"dataname":dataname,
			"username":username,
			"token":t,
			"path":path,
			"win":1
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
			
		gui_func("kaggle_dl",win,path)
	
	def layout(self):
		keys=['output','id',"owner"]
		grp_rclick_menu={}
		for k in keys:
			grp_rclick_menu[k+eee]=[
				"",
				[
					"-copy-::"+k+eee,"-cut-::"+k+eee,"-paste-::"+k+eee
				]
			]
	
		layout=[
			[sg.Text("output"), sg.Input(key="output"+eee,right_click_menu=grp_rclick_menu["output"+eee]),sg.FolderBrowse(initial_folder=home_dir)],
			[sg.Text("owner name"), sg.Input(key="owner"+eee,right_click_menu=grp_rclick_menu["owner"+eee])],
			[sg.Text("dataset title"), sg.Input(key="id"+eee,right_click_menu=grp_rclick_menu["id"+eee])],
			[sg.Text("information",key="info"+eee)],
			[sg.Button('RUN', key='RUN'+eee),sg.Button('EXIT', key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame("kaggle_dl",layout,key="kaggle_dl")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["output"+eee]!="" and values["id"+eee]!="":
				path=values["output"+eee]
				ownername=values["owner"+eee]
				dataname=values["id"+eee]
				self.thread1 = threading.Thread(target=self.run,args=(ownername,dataname,path,window))
				self.thread1.start()
		return self,False 
	
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass