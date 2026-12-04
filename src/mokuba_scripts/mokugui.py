import FreeSimpleGUI as sg
import pyperclip
import tkinter as tk

from .common.icon import green_icon
from .gui.menu import class_box
from .gui.func import change_window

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
	change_window(window,"mokugui",True)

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
