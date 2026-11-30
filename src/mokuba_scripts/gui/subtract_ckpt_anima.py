import tkinter as tk
import pyperclip
import threading
import FreeSimpleGUI as sg
import json

from ..tool.subtract_ckpt_anima import (
	subtractckpt,
	eee
)
from .. import home_dir

class subtract_ckpt_anima:
	def layout(self):
		keys=["ckpt1","ckpt2","out","dim"]
	
		grp_rclick_menu={}
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]
	
		layout=[
			[
				sg.Text("model_org"), sg.Input(key="ckpt1"+eee,right_click_menu=grp_rclick_menu["ckpt1"+eee]),
				sg.FileBrowse('select ckpt file', file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),
				sg.FolderBrowse("select ckpt folder",initial_folder=home_dir,target="ckpt1"+eee)
			],
			[
				sg.Text("model_tuned"), sg.Input(key="ckpt2"+eee,right_click_menu=grp_rclick_menu["ckpt2"+eee]),
				sg.FileBrowse('select ckpt file', file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),
				sg.FolderBrowse("select ckpt folder",initial_folder=home_dir,target="ckpt2"+eee)
			],
			[sg.Text("dim"), sg.Input(key="dim"+eee,right_click_menu=grp_rclick_menu["dim"+eee])],
			[sg.Text("output path"), sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Checkbox('transformer', default=True, key='unet'+eee),sg.Checkbox('text_conditioner', default=True, key='text2'+eee),sg.Checkbox('text_encoder', default=True, key='text1'+eee)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('subtract_ckpt_anima', layout,key='subtract_ckpt_anima')
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=='MENU'+eee:
			return self,"menu"
		elif event=="RUN"+eee:
			if values["out"+eee]!="" and values["ckpt1"+eee]!="" and values["ckpt2"+eee]!="":
				if values["dim"]=="":
					dim=8
				else:
					try:
						dim=abs(int(values["dim"+eee]))
					except:
						dim=8
				window["dim"+eee].update(str(dim))
				out_path=values["out"+eee]
				paths=[
					values["ckpt1"+eee],values["ckpt2"+eee]
				]

				trans_out=values["unet"+eee]
				teen_out=values["text1"+eee]
				teco_out=values["text2"+eee]

				try:
					with open(home_dir+"/token.json","r") as f:
						d = json.load(f)
					token=d["civitai_token"]
				except:
					token=""
				
				self.thread1 = threading.Thread(target=subtractckpt,args=(paths,dim,trans_out,teco_out,teen_out,out_path,window,token))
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
		