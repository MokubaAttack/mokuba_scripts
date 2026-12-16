import FreeSimpleGUI as sg
import threading
import json
import os
import subprocess
import sys

from ..tool.merge_ckpt_anima import eee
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

class merge_ckpt_anima:
	def run(self,ckpts,ws,out_path,mode,ff,v,token,win):
		log=log_time("merge_ckpt_anima")
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
		params={
			"ckpts":ckpts,
			"ws":ws,
			"out_path":out_path,
			"mode":mode,
			"ff":ff,
			"v":v,
			"token":token,
			"win":1,
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
		
		exe_path=sys.executable
		args=[exe_path,py_path,"merge_ckpt_anima"]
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
		keys=["ckpt1","ckpt2","out"]
		for i in range(31):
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
			[
				sg.Text("ckpt1"), sg.Input(key="ckpt1"+eee,right_click_menu=grp_rclick_menu["ckpt1"+eee]),sg.Checkbox("vae",key="v1"+eee,enable_events=True),
			],
			[
				sg.FileBrowse("FileBrowse", file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir,target="ckpt1"+eee),
				sg.FolderBrowse("FolderBrowse",initial_folder=home_dir,target="ckpt1"+eee)
			],
			[
				sg.Text("ckpt2"), sg.Input(key="ckpt2"+eee,right_click_menu=grp_rclick_menu["ckpt2"+eee]),sg.Checkbox("vae",key="v2"+eee,enable_events=True),
			],
			[
				sg.FileBrowse("FileBrowse", file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir,target="ckpt2"+eee),
				sg.FolderBrowse("FolderBrowse",initial_folder=home_dir,target="ckpt2"+eee)
			],
			[sg.Push(),sg.Checkbox('BLOCK', key='block'+eee,default=False,enable_events=True),sg.Push()]
		],key="c1"+eee)
	
		c2_1=sg.Column([
			[sg.Text("weight of ckpt2"),sg.Input(key="w0"+eee,right_click_menu=grp_rclick_menu["w0"+eee], size=(15, 1))]
		],key="c2_1"+eee)
	
		c2_2=sg.Column([
			[sg.Text("weight of ckpt2")],
			[
				sg.Frame("BASE",[[sg.Input(key="w1"+eee,right_click_menu=grp_rclick_menu["w1"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK00",[[sg.Input(key="w2"+eee,right_click_menu=grp_rclick_menu["w2"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK01",[[sg.Input(key="w3"+eee,right_click_menu=grp_rclick_menu["w3"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK02",[[sg.Input(key="w4"+eee,right_click_menu=grp_rclick_menu["w4"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK03",[[sg.Input(key="w5"+eee,right_click_menu=grp_rclick_menu["w5"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK04",[[sg.Input(key="w6"+eee,right_click_menu=grp_rclick_menu["w6"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK05",[[sg.Input(key="w7"+eee,right_click_menu=grp_rclick_menu["w7"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK06",[[sg.Input(key="w8"+eee,right_click_menu=grp_rclick_menu["w8"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK07",[[sg.Input(key="w9"+eee,right_click_menu=grp_rclick_menu["w9"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK08",[[sg.Input(key="w10"+eee,right_click_menu=grp_rclick_menu["w10"+eee], size=(10, 1))]]),
			],
			[
				sg.Frame("BLOCK09",[[sg.Input(key="w11"+eee,right_click_menu=grp_rclick_menu["w11"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK10",[[sg.Input(key="w12"+eee,right_click_menu=grp_rclick_menu["w12"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK11",[[sg.Input(key="w13"+eee,right_click_menu=grp_rclick_menu["w13"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK12",[[sg.Input(key="w14"+eee,right_click_menu=grp_rclick_menu["w14"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK13",[[sg.Input(key="w15"+eee,right_click_menu=grp_rclick_menu["w15"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK14",[[sg.Input(key="w16"+eee,right_click_menu=grp_rclick_menu["w16"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK15",[[sg.Input(key="w17"+eee,right_click_menu=grp_rclick_menu["w17"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK16",[[sg.Input(key="w18"+eee,right_click_menu=grp_rclick_menu["w18"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK17",[[sg.Input(key="w19"+eee,right_click_menu=grp_rclick_menu["w19"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK18",[[sg.Input(key="w20"+eee,right_click_menu=grp_rclick_menu["w20"+eee], size=(10, 1))]]),
			],
			[
				sg.Frame("BLOCK19",[[sg.Input(key="w21"+eee,right_click_menu=grp_rclick_menu["w21"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK20",[[sg.Input(key="w22"+eee,right_click_menu=grp_rclick_menu["w22"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK21",[[sg.Input(key="w23"+eee,right_click_menu=grp_rclick_menu["w23"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK22",[[sg.Input(key="w24"+eee,right_click_menu=grp_rclick_menu["w24"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK23",[[sg.Input(key="w25"+eee,right_click_menu=grp_rclick_menu["w25"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK24",[[sg.Input(key="w26"+eee,right_click_menu=grp_rclick_menu["w26"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK25",[[sg.Input(key="w27"+eee,right_click_menu=grp_rclick_menu["w27"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK26",[[sg.Input(key="w28"+eee,right_click_menu=grp_rclick_menu["w28"+eee], size=(10, 1))]]),
				sg.Frame("BLOCK27",[[sg.Input(key="w29"+eee,right_click_menu=grp_rclick_menu["w29"+eee], size=(10, 1))]]),
				sg.Frame("LLM",[[sg.Input(key="w30"+eee,right_click_menu=grp_rclick_menu["w30"+eee], size=(10, 1))]]),
			]
		],key="c2_2"+eee)
	
		c3=sg.Column([
			[
				sg.Push(),
				sg.Radio('NORMAL', key='normal'+eee,default=True,group_id='destination'+eee),
				sg.Radio('TENSOR1', key='tensor1'+eee,default=False,group_id='destination'+eee),
				sg.Radio('TENSOR2', key='tensor2'+eee,default=False,group_id='destination'+eee),
				sg.Push()
			],
			[sg.Push(),sg.Checkbox('full file', key='ff'+eee),sg.Push()],
			[sg.Text("output path"), sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		],key="c3"+eee)
		
		layout=[
			[c1],[c2_1],[c2_2],[c3]
		]
	
		return sg.Frame('merge_ckpt_anima', layout,key='merge_ckpt_anima')

	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			if values["out"+eee]!="" and values["ckpt1"+eee]!="" and values["ckpt2"+eee]!="":
				ckpts=[values["ckpt1"+eee],values["ckpt2"+eee]]
				out_path=values["out"+eee]
				if values["block"+eee]:
					weights=[]
					weight=0.5
					for i in range(30):
						try:
							weights.append(float(values["w"+str(i+1)+eee]))
						except:
							weights.append(weight)
						weight=weights[-1]
						window["w"+str(i+1)+eee].update(str(weight))
				else:
					try:
						weight=float(values["w0"+eee])
					except:
						weight=0.5
					window["w0"+eee].update(str(weight))
					weights=[]
					for i in range(30):
						weights.append(weight)

				if values["normal"+eee]:
					mode="normal"
				elif values["tensor1"+eee]:
					mode="tensor1"
				else:
					mode="tensor2"

				ff=values["ff"+eee]

				if values["v1"+eee]:
					vae=1
				elif values["v2"+eee]:
					vae=2
				else:
					vae=0
					
				try:
					with open(config_dir+"/token.json","r") as f:
						d = json.load(f)
					token=d["civitai_token"]
				except:
					token=""

				self.thread1 = threading.Thread(target=self.run,args=(ckpts,weights,out_path,mode,ff,vae,token,window))
				self.thread1.start()
		elif event=="block"+eee:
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
		window["c1"+eee].unhide_row()
		if values['block'+eee]:
			window["c2_2"+eee].unhide_row()
		else:
			window["c2_1"+eee].unhide_row()
		window["c3"+eee].unhide_row()
		if not(init):
			f=open(config_dir+"/window_size.json","r")
			window_size=json.load(f)
			f.close()
			show='merge_ckpt_anima'+str(values['block'+eee])
			window.set_size(window_size[show])
