import FreeSimpleGUI as sg
import pyperclip
import tkinter as tk
import json
import os

from .common.icon import green_icon
from .gui.menu import class_box
from .gui.func import (
	change_window,
	tools
)
from . import (
	config_dir,
	__version__
)

def main():
	layout=[]
	for k in class_box:
		layout+=[[class_box[k].layout()]]
	layout+=[[sg.Checkbox("fix",enable_events = True,key="fix_mokugui")]]
	box=class_box["mokugui"]
	
	window=sg.Window(
		"mokugui",
		layout,
		icon=green_icon,
		finalize=True
	)

	set_window_size=False
	if not(os.path.exists(config_dir+"/version.txt")):
		set_window_size=True
		f=open(config_dir+"/version.txt","w")
		f.write(__version__)
		f.close()
	else:
		f=open(config_dir+"/version.txt","r")
		v=f.read()
		f.close()
		if v!=__version__:
			set_window_size=True
			f=open(config_dir+"/version.txt","w")
			f.write(__version__)
			f.close()
	if not(os.path.exists(config_dir+"/window_size.json")):
		set_window_size=True
		
	if set_window_size:
		win_x,win_y=window.get_screen_dimensions()
		window.move(x=win_x+10,y=win_y+10)
		
		window_size={}
		for t in tools:
			change_window(window,t,True)
			if t=="merge_ckpt_anima":
				for k1 in [True,False]:
					dummy={
						'block_merge_ckpt_anima':k1,
					}
					class_box["merge_ckpt_anima"].change_layout(window,dummy,True)
					window.refresh()
					t1=t+str(k1)
					window_size[t1]=window.size
			elif t=="merge_ckpt_sdxl":
				for k1 in [True,False]:
					for k2 in [True,False]:
						dummy={
							'block_merge_ckpt_sdxl':k1,
							'dare_merge_ckpt_sdxl':k2,
						}
						class_box["merge_ckpt_sdxl"].change_layout(window,dummy,True)
						window.refresh()
						t1=t+str(k1)+str(k2)
						window_size[t1]=window.size
			else:
				window.refresh()
				window_size[t]=window.size
		f=open(config_dir+"/window_size.json","w")
		json.dump(window_size,f,indent=2)
		f.close()

	change_window(window,"mokugui")
	if os.path.exists(config_dir+"/initial_window_location.txt"):
		f=open(config_dir+"/initial_window_location.txt","r")
		l=f.read()
		f.close()
		if l=="upper left":
			window.move(x=0,y=0)
		else:
			window.move_to_center()
	else:
		window.move_to_center()

	while True:
		event, values = window.read()
		box,check=box.loop_func(event,values,window)
		if check:
			break
		if event=="fix_mokugui":
			if values["fix_mokugui"]:
				window.keep_on_top_set()
			else:
				window.keep_on_top_clear()
		elif event.startswith('MENU_') or event=='SAVE_token_setting':
			box=class_box["mokugui"]
			check=False
			change_window(window,"mokugui")
		elif event.startswith("-copy-::"):
			try:
				key=event.replace("-copy-::","")
				selected = window[key].widget.selection_get()
				pyperclip.copy(selected)
			except:
				pass
		elif event.startswith("-cut-::"):
			try:
				key=event.replace("-cut-::","")
				selected = window[key].widget.selection_get()
				pyperclip.copy(selected)
				window[key].widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
			except:
				pass
		elif event.startswith("-paste-::"):
			try:
				key=event.replace("-paste-::","")
				selected = pyperclip.paste()
				insert_pos = window[key].widget.index("insert")
				window[key].Widget.insert(insert_pos, selected)
				window[key].widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
			except:
				pass
	window.close()
	for k in class_box:
		class_box[k].fin_func()
