import json
import os
import FreeSimpleGUI as sg
import pyperclip
import tkinter as tk

from .. import (
	home_dir,
	cache_dir
)

tools=[
	"mokugui",
	"mokuani",
	"mokusd",
	"mokusdxl",
	"merge_ckpt_anima",
	"merge_ckpt_sdxl",
	"make_safetensors_anima",
	"make_safetensors_sdxl",
	"merge_lora_anima",
	"merge_lora_anima2",
	"merge_lora_sdxl",
	"merge_lora_sdxl2",
	"subtract_ckpt_anima",
	"subtract_ckpt_sdxl",
	"change_dim",
	"get_vae",
	"accuracy",
	"plus_metadata",
	"civitai_dl",
	"kaggle_dl",
	"imgup",
	"token_setting",
	"check_civitai",
	"check_kaggle",
]

def change_window(window,show,ini=False):
	for tool in tools:
		if tool==show:
			window[tool].unhide_row()
		else:
			window[tool].hide_row()
	window["fix_mokugui"].hide_row()
	window["fix_mokugui"].unhide_row()
	if ini:
		window.move(x=0,y=0)
	else:
		if not(show in ["merge_ckpt_anima","merge_ckpt_sdxl"]):
			f=open(cache_dir+"/window_size.json","r")
			window_size=json.load(f)
			f.close()
			window.set_size(window_size[show])
	
eee1="_check_civitai"
eee2="_check_kaggle"
			
class check_civitai:
	def check(self):
		if not(os.path.exists(home_dir+"/token.json")):
			return False
		with open(home_dir+"/token.json","r") as f:
			d = json.load(f)
		if not("civitai_token" in d):
			return False
		if d["civitai_token"]=="":
			return False
		return True
		
	def layout(self):
		keys=['token']
		grp_rclick_menu={}
		for k in keys:
			grp_rclick_menu[k+eee1]=[
				"",
				[
					"-copy-::"+k+eee1,"-cut-::"+k+eee1,"-paste-::"+k+eee1
				]
			]
	
		layout=[
			[sg.Text("Civitai Token"), sg.Input(key="token"+eee1,right_click_menu=grp_rclick_menu["token"+eee1])],
			[sg.Button('SAVE', key='SAVE'+eee1),sg.Button('EXIT', key='EXIT'+eee1)]
		]
	
		return sg.Frame("input_civitai_config",layout,key="check_civitai")
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee1:
			return self,True
		elif event=="SAVE"+eee1:
			if not(os.path.exists(home_dir+"/token.json")):
				d={"civitai_token":values["token"+eee1]}
			else:
				with open(home_dir+"/token.json","r") as f:
					d = json.load(f)
				d["civitai_token"]=values["token"+eee1]
			with open(home_dir+"/token.json", 'w') as f:
				json.dump(d, f, indent=2)
			return self,values["token"+eee1]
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
		return self,False
		
	def fin_func(self):
		pass

class check_kaggle:
	def check(self):
		if not(os.path.exists(home_dir+"/token.json")):
			return False
		with open(home_dir+"/token.json","r") as f:
			d = json.load(f)
		if not("kaggle_token" in d) or not("kaggle_username" in d):
			return False
		if d["kaggle_token"]=="" or d["kaggle_username"]=="":
			return False
		return True
		
	def layout(self):
		keys=['token',"Username"]
		grp_rclick_menu={}
		for k in keys:
			grp_rclick_menu[k+eee2]=[
				"",
				[
					"-copy-::"+k+eee2,"-cut-::"+k+eee2,"-paste-::"+k+eee2
				]
			]
	
		layout=[
			[sg.Text("Kaggle Username"), sg.Input(key="Username"+eee2,right_click_menu=grp_rclick_menu["Username"+eee2])],
			[sg.Text("Kaggle Token"), sg.Input(key="token"+eee2,right_click_menu=grp_rclick_menu["token"+eee2])],
			[sg.Button('SAVE', key='SAVE'+eee2),sg.Button('EXIT', key='EXIT'+eee2)]
		]
	
		return sg.Frame("input_kaggle_config",layout,key="check_kaggle")
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee2:
			return self,True
		elif event=="SAVE"+eee2:
			if not(os.path.exists(home_dir+"/token.json")):
				d={
					"kaggle_token":values["token"+eee2],
					"kaggle_username":values["Username"+eee2],
				}
			else:
				with open(home_dir+"/token.json","r") as f:
					d = json.load(f)
				d["kaggle_token"]=values["token"+eee2]
				d["kaggle_username"]=values["Username"+eee2]
			with open(home_dir+"/token.json", 'w') as f:
				json.dump(d, f, indent=2)
			return self,(values["token"+eee2],values["Username"+eee2])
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
		return self,False
		
	def fin_func(self):
		pass