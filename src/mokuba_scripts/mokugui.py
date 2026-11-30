import FreeSimpleGUI as sg
import webbrowser

from .common.icon import green_icon
from .gui.menu import class_box
from .gui.func import change_window

def main():
	layout=[]
	for k in class_box:
		layout+=[[class_box[k].layout()]]
	box=class_box["mokugui"]
	
	window=sg.Window(
		"mokugui",
		layout,
		icon=green_icon,
		keep_on_top=True,
		finalize=True
	)
	change_window(window,"mokugui",True)

	while True:
		event, values = window.read()
		box,check=box.loop_func(event,values,window)
		if check=="menu":
			box=class_box["mokugui"]
			check=False
			change_window(window,"mokugui")
		if check:
			break
	window.close()
	for k in class_box:
		class_box[k].fin_func()
