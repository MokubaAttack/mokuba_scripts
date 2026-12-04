import FreeSimpleGUI as sg
import threading

from ..tool.accuracy import (
	change_func,
	choices,
	eee
)
from .. import home_dir

class accuracy:
	def layout(self):
		keys=['ckpt']
		grp_rclick_menu={}
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]
			
		layout =[
			[
				sg.InputText(key='ckpt'+eee,right_click_menu=grp_rclick_menu["ckpt"+eee]),
				sg.FileBrowse('select file', file_types=(('safetensors file', '.safetensors'),),initial_folder=home_dir),
			],
			[
					sg.Text("dtype"), sg.Combo(default_value="fp16",values=choices,key="dtype"+eee),
			],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
		
		return sg.Frame('accuracy', layout,key="accuracy")
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["ckpt"+eee]!="":
				self.thread1 = threading.Thread(target=change_func,args=(values["ckpt"+eee],values["dtype"+eee],window))
				self.thread1.start()
		return self,False

	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass