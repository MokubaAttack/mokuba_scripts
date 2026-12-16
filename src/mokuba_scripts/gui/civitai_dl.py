import FreeSimpleGUI as sg
import threading
import json
import os
import subprocess
import sys

from ..common.icon import (
	green_icon,
	red_icon
)
from .. import (
	home_dir,
	cache_dir,
	config_dir,
	py_path
)
from ..common.func import (
	log_time,
	get_error
)

eee="_civitai_dl"

class civitai_dl:
	def run(self,i,path,win):
		log=log_time("civitai_dl")
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
		try:
			with open(config_dir+"/token.json","r") as f:
				d = json.load(f)
			t=d["civitai_token"]
		except:
			t=""
			
		params={
			"ver_id":i,
			"path":path,
			"token":t,
			"win":1
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
			
		exe_path=sys.executable
		args=[exe_path,py_path,"civitai_dl"]
		fe=open(cache_dir+"/error"+eee+".txt","w")
		res=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=fe,text=True,env={**os.environ.copy(), **{"stamp_color":"0"}})
		code=0
		while True:
			line=res.stdout.readline()
			line=line.strip()
			if line=="end_mokuba_scripts":
				code+=1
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
		keys=['output','id']
		grp_rclick_menu={}
		for k in keys:
			grp_rclick_menu[k+eee]=[
				"",
				[
					"-copy-::"+k+eee,"-cut-::"+k+eee,"-paste-::"+k+eee
				]
			]
	
		layout=[
			[sg.Text("output"), sg.Input(key="output"+eee,right_click_menu=grp_rclick_menu["output"+eee]),sg.FileSaveAs(file_types=(('model file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("version id"), sg.Input(key="id"+eee,right_click_menu=grp_rclick_menu["id"+eee])],
			[sg.Text("information",key="info"+eee)],
			[sg.Button('RUN', key='RUN'+eee),sg.Button('EXIT', key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('civitai_dl', layout,key="civitai_dl")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["output"+eee]!="" and values["id"+eee]!="":
				path=values["output"+eee]
				i=values["id"+eee]
				self.thread1 = threading.Thread(target=self.run,args=(i,path,window))
				self.thread1.start()
		return self,False
	
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass