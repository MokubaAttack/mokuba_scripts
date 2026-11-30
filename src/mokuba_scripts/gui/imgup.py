import threading
import tkinter as tk
import pyperclip
import FreeSimpleGUI as sg

from ..tool.imgup import (
	up_func,
	eee
)
from ..common.icon import green_icon
from .. import home_dir

class imgup:
	def layout(self):
		inters=["NEAREST","BOX","LANCZOS","HAMMING","BICUBIC","BILINEAR","select file"]
		keys=[
			'input_pic'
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
			[sg.Text("input file")],
			[sg.InputText(key='input_pic'+eee,right_click_menu=grp_rclick_menu["input_pic"+eee]),sg.FileBrowse('input file', file_types=(('input file', '.jpg'),('input file', '.png'),),initial_folder=home_dir)],
			[sg.Text("upscaler")],
			[sg.Combo(default_value="NEAREST",key="up"+eee,values=inters,enable_events = True)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button("EXIT",key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
		return sg.Frame('imgup', layout,key="imgup")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["input_pic"+eee]!="":
				self.thread1 = threading.Thread(target=up_func,args=(values["input_pic"+eee],values["up"+eee],window))
				self.thread1.start()
		elif event=="up"+eee:
			if values["up"+eee]=="select file":
				path = sg.popup_get_file('upscaler file',title="select upscaler file",file_types=(('upscaler file', '.pth'),),initial_folder=home_dir,keep_on_top=True)
				if path!=None:
					window["up"+eee].update(path)
				else:
					window["up"+eee].update("NEAREST")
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
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
