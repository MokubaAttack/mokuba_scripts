import FreeSimpleGUI as sg
import threading
import sys
import subprocess
import os
import json

from ..tool.change_dim import (
	choices,
	eee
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
from ..common.icon import (
	green_icon,
	red_icon
)

class change_dim:
	def run(self,path,precision,save_precision,new_rank,new_conv_rank,device,win):
		log=log_time("change_dim")
		win["info"+eee].update("change")
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
				
		params={
			"path":path,
			"precision":precision,
			"save_precision":save_precision,
			"new_rank":new_rank,
			"new_conv_rank":new_conv_rank,
			"device":device,
			"win":1
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()

		exe_path=sys.executable
		args=[exe_path,py_path,"change_dim"]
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
		keys=['ckpt',"dim"]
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
				sg.Text("lora"),
				sg.InputText(key='ckpt'+eee,right_click_menu=grp_rclick_menu["ckpt"+eee]),
				sg.FileBrowse('select file', file_types=(('safetensors file', '.safetensors'),),initial_folder=home_dir),
			],
			[
					sg.Text("dim"), sg.InputText(key='dim'+eee,right_click_menu=grp_rclick_menu["dim"+eee]),
			],
			[
					sg.Text("dtype"), sg.Combo(default_value="fp16",values=choices,key="dtype"+eee),
			],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
		
		return sg.Frame('change_dim', layout,key="change_dim")
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["ckpt"+eee]!="" and values["dim"+eee]!="":
				try:
					dim=int(values["dim"+eee])
					if dim<=0:
						dim=8
				except:
					dim=8
				self.thread1 = threading.Thread(target=self.run,args=(values["ckpt"+eee],"fp32",values["dtype"+eee],dim,None,None,window))
				self.thread1.start()
		return self,False
		
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass