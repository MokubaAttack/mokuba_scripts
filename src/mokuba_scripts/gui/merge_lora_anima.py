import threading
import tkinter as tk
import pyperclip
import FreeSimpleGUI as sg
import json
import os

from ..tool.merge_lora_anima import (
	mergelora,
	eee
)
from .. import home_dir

class merge_lora_anima:
	def layout(self):
		grp_rclick_menu={}
		keys=["ckpt1","ckpt2","ckpt3","ckpt4","w1","w2","w3","w4","id1","id2","id3","id4","out","d"]
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]		
				
		layout=[
			[sg.Text("lora1"), sg.Input(key="ckpt1"+eee,right_click_menu=grp_rclick_menu["ckpt1"+eee]),sg.FileBrowse( file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.Input("0.7",key="w1"+eee,right_click_menu=grp_rclick_menu["w1"+eee], size=(10, 1)),sg.Text("id"),sg.Input("",key="id1"+eee,right_click_menu=grp_rclick_menu["id1"+eee], size=(20, 1))],
			[sg.Text("lora2"), sg.Input(key="ckpt2"+eee,right_click_menu=grp_rclick_menu["ckpt2"+eee]),sg.FileBrowse( file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.Input("0.7",key="w2"+eee,right_click_menu=grp_rclick_menu["w2"+eee], size=(10, 1)),sg.Text("id"),sg.Input("",key="id2"+eee,right_click_menu=grp_rclick_menu["id2"+eee], size=(20, 1))],
			[sg.Text("lora3"), sg.Input(key="ckpt3"+eee,right_click_menu=grp_rclick_menu["ckpt3"+eee]),sg.FileBrowse( file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.Input("0.7",key="w3"+eee,right_click_menu=grp_rclick_menu["w3"+eee], size=(10, 1)),sg.Text("id"),sg.Input("",key="id3"+eee,right_click_menu=grp_rclick_menu["id3"+eee], size=(20, 1))],
			[sg.Text("lora4"), sg.Input(key="ckpt4"+eee,right_click_menu=grp_rclick_menu["ckpt4"+eee]),sg.FileBrowse( file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.Input("0.7",key="w4"+eee,right_click_menu=grp_rclick_menu["w4"+eee], size=(10, 1)),sg.Text("id"),sg.Input("",key="id4"+eee,right_click_menu=grp_rclick_menu["id4"+eee], size=(20, 1))],
			[sg.Text("dim"), sg.Input("16",key="d"+eee,right_click_menu=grp_rclick_menu["d"+eee])],
			[sg.Text("output path"), sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Checkbox('del original files', key='dof'+eee)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('merge_lora_anima', layout,key="merge_lora_anima")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=='MENU'+eee:
			return self,"menu"
		elif event=="RUN"+eee:
			c1=not(values["ckpt1"+eee]=="" and values["ckpt2"+eee]=="" and values["ckpt3"+eee]=="" and values["ckpt4"+eee]=="")
			if c1:
				names=[]
				weights=[]
				ids=[]
				for i in range(4):
					if values["ckpt"+str(i+1)+eee]!="":
						names.append(values["ckpt"+str(i+1)+eee])
						try:
							weights.append(float(values["w"+str(i+1)+eee]))
						except:
							weights.append(0.7)
						window["w"+str(i+1)+eee].update(str(weights[-1]))
						try:
							ids.append(int(values["id"+str(i+1)+eee]))
						except:
							ids.append(5)
						window["id"+str(i+1)+eee].update(str(ids[-1]))
						
				if values["out"+eee]=="":
					out_path=""
					for line in names:
						if out_path=="":
							out_path=os.path.dirname(line)+"/"+os.path.basename(line).split(".")[0]
						else:
							out_path=out_path+"_"+os.path.basename(line).split(".")[0]
				else:
					out_path=values["out"+eee]
				if not(out_path.endswith(".safetensors")):
					out_path=out_path+".safetensors"
				window["out"+eee].update(out_path)
				
				try:
					dim=int(values["d"+eee])
				except:
					dim=16
				window["d"+eee].update(str(dim))

				meta={}
				meta["id"]=str(ids).replace("[","").replace("]","").replace(" ","")
				meta["weight"]=str(weights).replace("[","").replace("]","").replace(" ","")
				
				try:
					with open(home_dir+"/token.json","r") as f:
						d = json.load(f)
					token=d["civitai_token"]
				except:
					token=""
					
				ok = sg.popup_ok_cancel(out_path,title='output file',keep_on_top=True)
				if ok=="OK":
					self.thread1 = threading.Thread(target=mergelora,args=(names,weights,"float","bf16",dim,None,None,out_path,meta,values["dof"+eee],window,token))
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
