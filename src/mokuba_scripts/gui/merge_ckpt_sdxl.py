import FreeSimpleGUI as sg
import threading
import json
import os
import subprocess
import sys

from ..tool.merge_ckpt_sdxl import eee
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
	
class merge_ckpt_sdxl:
	def run(self,ckpts,weights,v,out_path,mode,dp,seed,token,win):
		log=log_time("merge_ckpt_anima")
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
		params={
			"ckpts":ckpts,
			"weights":weights,
			"v":v,
			"out_path":out_path,
			"mode":mode,
			"dp":dp,
			"seed":seed,
			"token":token,
			"win":1,
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
		
		exe_path=sys.executable
		args=[exe_path,py_path,"merge_ckpt_sdxl"]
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
		if os.path.exists(cache_dir+"/params.json"):
			os.remove(cache_dir+"/params.json")
	def layout(self):
		keys=["ckpt1","ckpt2","out","dp","seed","vaefile"]
		for i in range(21):
			keys.append("w"+str(i))
		grp_rclick_menu={}
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]
	
	
		c1=sg.Column([
			[sg.Text("ckpt1"), sg.Input(key="ckpt1"+eee,right_click_menu=grp_rclick_menu["ckpt1"+eee]),sg.FileBrowse( file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),sg.Checkbox("vae",key="v1"+eee,enable_events=True)],
			[sg.Text("ckpt2"), sg.Input(key="ckpt2"+eee,right_click_menu=grp_rclick_menu["ckpt2"+eee]),sg.FileBrowse( file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),sg.Checkbox("vae",key="v2"+eee,enable_events=True)],
			[sg.Push(),sg.Checkbox('BLOCK', key='block'+eee,enable_events=True),sg.Push()]
		],key="c1"+eee)
	
		c2_1=sg.Column([
			[sg.Text("weight of ckpt2"),sg.Input(key="w0"+eee,right_click_menu=grp_rclick_menu["w0"+eee], size=(15, 1))]
		],key="c2_1"+eee)
	
		c2_2=sg.Column([
			[sg.Text("weight of ckpt2")],
			[
				sg.Frame("BASE",[[sg.Input(key="w1"+eee,right_click_menu=grp_rclick_menu["w1"+eee], size=(10, 1))]]),
				sg.Frame("IN00",[[sg.Input(key="w2"+eee,right_click_menu=grp_rclick_menu["w2"+eee], size=(10, 1))]]),
				sg.Frame("IN01",[[sg.Input(key="w3"+eee,right_click_menu=grp_rclick_menu["w3"+eee], size=(10, 1))]]),
				sg.Frame("IN02",[[sg.Input(key="w4"+eee,right_click_menu=grp_rclick_menu["w4"+eee], size=(10, 1))]]),
				sg.Frame("IN03",[[sg.Input(key="w5"+eee,right_click_menu=grp_rclick_menu["w5"+eee], size=(10, 1))]]),
				sg.Frame("IN04",[[sg.Input(key="w6"+eee,right_click_menu=grp_rclick_menu["w6"+eee], size=(10, 1))]]),
				sg.Frame("IN05",[[sg.Input(key="w7"+eee,right_click_menu=grp_rclick_menu["w7"+eee], size=(10, 1))]]),
				sg.Frame("IN06",[[sg.Input(key="w8"+eee,right_click_menu=grp_rclick_menu["w8"+eee], size=(10, 1))]]),
				sg.Frame("IN07",[[sg.Input(key="w9"+eee,right_click_menu=grp_rclick_menu["w9"+eee], size=(10, 1))]]),
				sg.Frame("IN08",[[sg.Input(key="w10"+eee,right_click_menu=grp_rclick_menu["w10"+eee], size=(10, 1))]])
			],
			[
				sg.Frame("MID",[[sg.Input(key="w11"+eee,right_click_menu=grp_rclick_menu["w11"+eee], size=(10, 1))]]),
				sg.Frame("OUT00",[[sg.Input(key="w12"+eee,right_click_menu=grp_rclick_menu["w12"+eee], size=(10, 1))]]),
				sg.Frame("OUT01",[[sg.Input(key="w13"+eee,right_click_menu=grp_rclick_menu["w13"+eee], size=(10, 1))]]),
				sg.Frame("OUT02",[[sg.Input(key="w14"+eee,right_click_menu=grp_rclick_menu["w14"+eee], size=(10, 1))]]),
				sg.Frame("OUT03",[[sg.Input(key="w15"+eee,right_click_menu=grp_rclick_menu["w15"+eee], size=(10, 1))]]),
				sg.Frame("OUT04",[[sg.Input(key="w16"+eee,right_click_menu=grp_rclick_menu["w16"+eee], size=(10, 1))]]),
				sg.Frame("OUT05",[[sg.Input(key="w17"+eee,right_click_menu=grp_rclick_menu["w17"+eee], size=(10, 1))]]),
				sg.Frame("OUT06",[[sg.Input(key="w18"+eee,right_click_menu=grp_rclick_menu["w18"+eee], size=(10, 1))]]),
				sg.Frame("OUT07",[[sg.Input(key="w19"+eee,right_click_menu=grp_rclick_menu["w19"+eee], size=(10, 1))]]),
				sg.Frame("OUT08",[[sg.Input(key="w20"+eee,right_click_menu=grp_rclick_menu["w20"+eee], size=(10, 1))]])
			]
		],key="c2_2"+eee)
	
		c3=sg.Column([
			[
				sg.Radio('NORMAL', key='normal'+eee,default=True,enable_events=True,group_id='destination'+eee),
				sg.Radio('DARE', key='dare'+eee,default=False,enable_events=True,group_id='destination'+eee),
				sg.Radio('TENSOR1', key='tensor1'+eee,default=False,enable_events=True,group_id='destination'+eee),
				sg.Radio('TENSOR2', key='tensor2'+eee,default=False,enable_events=True,group_id='destination'+eee),
				sg.Radio('MOKUBA', key='mokuba'+eee,default=False,enable_events=True,group_id='destination'+eee)
			]
		],key="c3"+eee)
	
		c3_a=sg.Column([
			[
				sg.Text("Dropout probability"), sg.Input(key="dp"+eee,size=(10, 1),right_click_menu=grp_rclick_menu["dp"+eee]),
				sg.Text("seed"), sg.Input(key="seed"+eee,right_click_menu=grp_rclick_menu["seed"+eee],size=(15, 1))
			]
		],key="c3_a"+eee)
	
		c4=sg.Column([
			[sg.Text("vae path"), sg.Input(key="vaefile"+eee,right_click_menu=grp_rclick_menu["vaefile"+eee]),sg.FileBrowse( file_types=(('vae file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("output path"), sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		],key="c4"+eee)
	
		layout=[
			[c1],[c2_1],[c2_2],[c3],[c3_a],[c4]
		]
	
		return sg.Frame('merge_ckpt_sdxl', layout,key='merge_ckpt_sdxl')
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["out"+eee]!="" and values["ckpt1"+eee]!="" and values["ckpt2"+eee]!="":
				out_path=values["out"+eee]
				if values["v1"+eee]:
					v=0
				elif values["v2"+eee]:
					v=1
				else:
					v=-1
				if values["vaefile"+eee]!="":
					v=values["vaefile"+eee]
				ckpts=[values["ckpt1"+eee],values["ckpt2"+eee]]

				if values["block"+eee]:
					weights=[]
					r=0.5
					for i in range(20):
						try:
							weights.append(float(values["w"+str(i+1)+eee]))
						except:
							weights.append(r)
						r=weights[-1]
						window["w"+str(i+1)+eee].update(str(r))
				else:
					try:
						r=float(values["w0"+eee])
					except:
						r=0.5
					window["w0"+eee].update(str(r))
					for i in range(20):
						weights.append(r)

				if values["dare"+eee]:
					try:
						dp=float(values["dp"+eee])
					except:
						dp=0.5
					try:
						seed=int(values["seed"+eee])
					except:
						seed=0
					window["dp"+eee].update(str(dp))
					window["seed"+eee].update(str(seed))
					mode="dare"
				elif values["mokuba"+eee]:
					dp=0
					seed=0
					mode="mokuba"
				elif values["tensor1"+eee]:
					dp=0
					seed=0
					mode="tensor1"
				elif values["tensor2"+eee]:
					dp=0
					seed=0
					mode="tensor2"
				else:
					dp=0
					seed=0
					mode="normal"
				
				try:
					with open(config_dir+"/token.json","r") as f:
						d = json.load(f)
					token=d["civitai_token"]
				except:
					token=""

				self.thread1 = threading.Thread(target=self.run,args=(ckpts,weights,v,out_path,mode,dp,seed,token,window))
				self.thread1.start()
		elif event=="block"+eee:
			self.change_layout(window,values)
		elif event in ['normal'+eee,'dare'+eee,'tensor1'+eee,'tensor2'+eee,'mokuba'+eee]:
			self.change_layout(window,values)
		elif event=="v1"+eee:
			if values["v1"+eee]==True and values["v2"+eee]==True:
				window["v2"+eee].update(value=False)
		elif event=="v2"+eee:
			if values["v1"+eee]==True and values["v2"+eee]==True:
				window["v1"+eee].update(value=False)
		return self,False

	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
			
	def change_layout(self,window,values,init=False):
		window["c1"+eee].hide_row()
		window["c2_1"+eee].hide_row()
		window["c2_2"+eee].hide_row()
		window["c3"+eee].hide_row()
		window["c3_a"+eee].hide_row()
		window["c4"+eee].hide_row()
		window["c1"+eee].unhide_row()
		if values['block'+eee]:
			window["c2_2"+eee].unhide_row()
		else:
			window["c2_1"+eee].unhide_row()
		window["c3"+eee].unhide_row()
		if values['dare'+eee]:
			window["c3_a"+eee].unhide_row()
		window["c4"+eee].unhide_row()
		if not(init):
			f=open(config_dir+"/window_size.json","r")
			window_size=json.load(f)
			f.close()
			show='merge_ckpt_sdxl'+str(values['block'+eee])+str(values['dare'+eee])
			window.set_size(window_size[show])
