import json
import FreeSimpleGUI as sg
import os
import glob
import shutil

from .. import (
	config_dir,
	cache_dir
)

eee="_token_setting"

class token_setting:
	dv={
		"civitai_token":"",
		"kaggle_token":"",
		"kaggle_username":"",
		"huggingface_token":"",
	}
	def del_cache(self):
		l=glob.glob(cache_dir+"/*")
		for line in l:
			if os.path.isdir(line):
				shutil.rmtree(line)
			else:
				os.remove(line)
	def load_token(self,window):
		if os.path.exists(config_dir+"/token.json"):
			f=open(config_dir+"/token.json","r")
			sd=json.load(f)
			f.close()
		else:
			sd={}
		for k in self.dv:
			if k in sd:
				window[k+eee].update(sd[k])
			else:
				window[k+eee].update(self.dv[k])
	
	def save_token(self,vs):
		out_sd={}
		for key in self.dv:
			if vs[key+eee]!="":
				out_sd[key]=vs[key+eee]
		f=open(config_dir+"/token.json","w")
		json.dump(out_sd,f,indent=2)
		f.close()
	
	def layout(self):
		grp_rclick_menu={}
		for key in self.dv:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]
	
		layout=[
			[sg.Text("civitai_token"), sg.Input(default_text="",key="civitai_token"+eee,right_click_menu=grp_rclick_menu["civitai_token"+eee])],
			[sg.Text("kaggle_username"), sg.Input(default_text="",key="kaggle_username"+eee,right_click_menu=grp_rclick_menu["kaggle_username"+eee])],
			[sg.Text("kaggle_token"), sg.Input(default_text="",key="kaggle_token"+eee,right_click_menu=grp_rclick_menu["kaggle_token"+eee])],
			[sg.Text("huggingface_token"), sg.Input(default_text="",key="huggingface_token"+eee,right_click_menu=grp_rclick_menu["huggingface_token"+eee])],
			[sg.Button('Delete Cache', key='del_cache'+eee)],
			[sg.Button('SAVE', key='SAVE'+eee),sg.Button('EXIT', key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('token_setting', layout,key="token_setting")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="SAVE"+eee:
			self.save_token(values)
		elif event=='del_cache'+eee:
			self.del_cache()
		return self,False
	
	def fin_func(self):
		pass