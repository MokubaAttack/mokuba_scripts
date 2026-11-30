import FreeSimpleGUI as sg
import tkinter as tk
import threading
import pyperclip
import json

from ..tool.make_safetensors_sdxl import (
	makesafe,
	eee
)
from .. import home_dir

class make_safetensors_sdxl:
	def layout(self):
		keys=[
			'ckpt','vae','lora1','lora2','lora3',"out",'w1','w2','w3'
		]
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
			[sg.InputText(key='ckpt'+eee,right_click_menu=grp_rclick_menu["ckpt"+eee]),sg.FileBrowse('select ckpt', file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("vae file")],
			[sg.InputText(key='vae'+eee,right_click_menu=grp_rclick_menu["vae"+eee]),sg.FileBrowse('select vae', file_types=(('vae file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("lora1 file")],
			[sg.InputText(key='lora1'+eee,right_click_menu=grp_rclick_menu["lora1"+eee]),sg.FileBrowse('select lora', file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.InputText("1.0",key='w1'+eee,right_click_menu=grp_rclick_menu["w1"+eee])],
			[sg.Text("lora2 file")],
			[sg.InputText(key='lora2'+eee,right_click_menu=grp_rclick_menu["lora2"+eee]),sg.FileBrowse('select lora', file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.InputText("1.0",key='w2'+eee,right_click_menu=grp_rclick_menu["w2"+eee])],
			[sg.Text("lora3 file")],
			[sg.InputText(key='lora3'+eee,right_click_menu=grp_rclick_menu["lora3"+eee]),sg.FileBrowse('select lora', file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.InputText("1.0",key='w3'+eee,right_click_menu=grp_rclick_menu["w3"+eee])],
			[sg.Text("out file")],
			[sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('make_safetensors_sdxl', layout,key='make_safetensors_sdxl')
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=='MENU'+eee:
			return self,"menu"
		elif event=="RUN"+eee:
			base_safe=values["ckpt"+eee]
			loras=[]
			weights=[]
			out_safe=values["out"+eee]
			vae_safe=values["vae"+eee]
			if values["lora1"+eee]!="":
				loras.append(values["lora1"+eee])
				try:
					weights.append(float(values["w1"+eee]))
					window["w1"+eee].update(str(float(values["w1"+eee])))
				except:
					weights.append(1.0)
					window["w1"+eee].update("1.0")
					
			if values["lora2"+eee]!="":
				loras.append(values["lora2"+eee])
				try:
					weights.append(float(values["w2"+eee]))
					window["w2"+eee].update(str(float(values["w2"+eee])))
				except:
					weights.append(1.0)
					window["w2"+eee].update("1.0")
					
			if values["lora3"+eee]!="":
				loras.append(values["lora3"+eee])
				try:
					weights.append(float(values["w3"+eee]))
					window["w3"].update(str(float(values["w3"+eee])))
				except:
					weights.append(1.0)
					window["w3"+eee].update("1.0")
					
			try:
				with open(home_dir+"/token.json","r") as f:
					d = json.load(f)
				t=d["civitai_token"]
			except:
				t=""

			if base_safe!="" and out_safe!="":
				self.thread1 = threading.Thread(target=makesafe,args=(base_safe,loras,weights,out_safe,vae_safe,t,window))
				self.thread1.start()
					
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
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
