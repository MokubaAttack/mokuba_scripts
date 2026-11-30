import json
import pyperclip
import FreeSimpleGUI as sg
import os
import tkinter as tk
from ..common.icon import green_icon
from .. import (
	home_dir,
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
	def load_token(self,window):
		if os.path.exists(home_dir+"/token.json"):
			f=open(home_dir+"/token.json","r")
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
		f=open(home_dir+"/token.json","w")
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
			[sg.Button('SAVE', key='SAVE'+eee),sg.Button('EXIT', key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('token_setting', layout,key="token_setting")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="SAVE":
			save_token(values)
			return self,"menu"
		elif "-copy-" in event:
			try:
				key=event.replace("-copy-::","")
				selected = window[key].widget.selection_get()
				pyperclip.copy(selected)
			except:
				pass
		elif "-cut-" in event:
			try:
				key=event.replace("-cut-::","")
				selected = window[key].widget.selection_get()
				pyperclip.copy(selected)
				window[key].widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
			except:
				pass
		elif "-paste-" in event:
			try:
				key=event.replace("-paste-::","")
				selected = pyperclip.paste()
				insert_pos = window[key].widget.index("insert")
				window[key].Widget.insert(insert_pos, selected)
				window[key].widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
			except:
				pass
		elif event=='MENU'+eee:
			return self,"menu"
		return self,False
	
	def fin_func(self):
		pass