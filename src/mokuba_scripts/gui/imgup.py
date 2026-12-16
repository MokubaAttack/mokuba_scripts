import threading
import FreeSimpleGUI as sg
import os
import subprocess
import sys
import json

from ..tool.imgup import eee
from ..common.icon import (
	green_icon,
	red_icon
)
from .. import (
	home_dir,
	cache_dir,
	py_path
)
from ..common.func import (
	log_time,
	get_error
)

class imgup:
	def run(self,path,up_path,win):
		log=log_time("imgup")
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
				
		params={
			"path":path,
			"up_path":up_path,
			"win":1
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
		
		exe_path=sys.executable
		args=[exe_path,py_path,"imgup"]
		fe=open(cache_dir+"/error"+eee+".txt","w")
		res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env={**os.environ.copy(), **{"stamp_color":"0"}})
		code=0
		while True:
			line=res.stdout.readline()
			line=line.strip()
			if line=="end_mokuba_scripts":
				code+=1
				continue
			elif line.startswith("Tile "):
				continue
			if line!="":
				if line.startswith("gui:"):
					try:
						win["info"+eee].update(line.removeprefix("gui:"))
					except:
						pass
				else:
					log.run_stamp(line)
			if not line and res.poll() is not None:
				break
		fe.close()
		if code!=1:
			log.stamp("error : "+get_error(cache_dir+"/error"+eee+".txt"))
			try:
				win["info"+eee].update("error")
				win.set_icon(pngbase64=green_icon)
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			except:
				pass
		else:
			try:
				win["info"+eee].update("fin")
				win.set_icon(pngbase64=green_icon)
				for k in win.key_dict:
					if k.startswith("RUN"):
						win[k].Update(disabled=False)
			except:
				pass
		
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
				self.thread1 = threading.Thread(target=self.run,args=(values["input_pic"+eee],values["up"+eee],window))
				self.thread1.start()
		elif event=="up"+eee:
			if values["up"+eee]=="select file":
				path = sg.popup_get_file('upscaler file',title="select upscaler file",file_types=(('upscaler file', '.pth'),),initial_folder=home_dir,keep_on_top=window.KeepOnTop)
				if path!=None:
					window["up"+eee].update(path)
				else:
					window["up"+eee].update("NEAREST")
		return self,False
					
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
