import threading
import FreeSimpleGUI as sg
import json
import os
import subprocess
import sys

from ..tool.merge_lora_anima import eee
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

class merge_lora_anima:
	def run(self,loras,weights,precision,save_precision,new_rank,new_conv_rank,device,save_to,meta_dict,dof,token,win):
		log=log_time("merge_lora_anima")
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
		params={
			"loras":loras,
			"weights":weights,
			"precision":precision,
			"save_precision":save_precision,
			"new_rank":new_rank,
			"new_conv_rank":new_conv_rank,
			"device":device,
			"save_to":save_to,
			"meta_dict":meta_dict,
			"dof":dof,
			"token":token,
			"win":1,
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
		
		exe_path=sys.executable
		args=[exe_path,py_path,"merge_lora_anima"]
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
		grp_rclick_menu={}
		keys=["ckpt1","ckpt2","ckpt3","ckpt4","w1","w2","w3","w4","id1","id2","id3","id4","out","d"]
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]		
				
		layout=[
			[sg.Text("lora1"), sg.Input(key="ckpt1"+eee,right_click_menu=grp_rclick_menu["ckpt1"+eee]),sg.FileBrowse( file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.Input("0.7",key="w1"+eee,right_click_menu=grp_rclick_menu["w1"+eee], size=(10, 1)),sg.Text("id"),sg.Input("",key="id1"+eee,right_click_menu=grp_rclick_menu["id1"+eee], size=(20, 1))],
			[sg.Text("lora2"), sg.Input(key="ckpt2"+eee,right_click_menu=grp_rclick_menu["ckpt2"+eee]),sg.FileBrowse( file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.Input("0.7",key="w2"+eee,right_click_menu=grp_rclick_menu["w2"+eee], size=(10, 1)),sg.Text("id"),sg.Input("",key="id2"+eee,right_click_menu=grp_rclick_menu["id2"+eee], size=(20, 1))],
			[sg.Text("lora3"), sg.Input(key="ckpt3"+eee,right_click_menu=grp_rclick_menu["ckpt3"+eee]),sg.FileBrowse( file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.Input("0.7",key="w3"+eee,right_click_menu=grp_rclick_menu["w3"+eee], size=(10, 1)),sg.Text("id"),sg.Input("",key="id3"+eee,right_click_menu=grp_rclick_menu["id3"+eee], size=(20, 1))],
			[sg.Text("lora4"), sg.Input(key="ckpt4"+eee,right_click_menu=grp_rclick_menu["ckpt4"+eee]),sg.FileBrowse( file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Text("weight"),sg.Input("0.7",key="w4"+eee,right_click_menu=grp_rclick_menu["w4"+eee], size=(10, 1)),sg.Text("id"),sg.Input("",key="id4"+eee,right_click_menu=grp_rclick_menu["id4"+eee], size=(20, 1))],
			[sg.Text("dim"), sg.Input("16",key="d"+eee,right_click_menu=grp_rclick_menu["d"+eee])],
			[sg.Text("output path"), sg.Input(key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FileSaveAs(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Checkbox('del original files', key='dof'+eee)],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('merge_lora_anima', layout,key="merge_lora_anima")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN"+eee:
			c1=not(values["ckpt1"+eee]=="" and values["ckpt2"+eee]=="" and values["ckpt3"+eee]=="" and values["ckpt4"+eee]=="")
			if c1:
				names=[]
				weights=[]
				ids=[]
				for i in range(4):
					if values["ckpt"+str(i+1)+eee]!="":
						names.append(values["ckpt"+str(i+1)+eee])
						try:
							weights.append(float(values["w"+str(i+1)+eee]))
						except:
							weights.append(0.7)
						window["w"+str(i+1)+eee].update(str(weights[-1]))
						try:
							ids.append(int(values["id"+str(i+1)+eee]))
						except:
							ids.append(5)
						window["id"+str(i+1)+eee].update(str(ids[-1]))
						
				if values["out"+eee]=="":
					out_path=""
					for line in names:
						if out_path=="":
							out_path=os.path.dirname(line)+"/"+os.path.basename(line).split(".")[0]
						else:
							out_path=out_path+"_"+os.path.basename(line).split(".")[0]
				else:
					out_path=values["out"+eee]
				if not(out_path.endswith(".safetensors")):
					out_path=out_path+".safetensors"
				window["out"+eee].update(out_path)
				
				try:
					dim=int(values["d"+eee])
				except:
					dim=16
				window["d"+eee].update(str(dim))

				meta={}
				meta["id"]=str(ids).replace("[","").replace("]","").replace(" ","")
				meta["weight"]=str(weights).replace("[","").replace("]","").replace(" ","")
				
				try:
					with open(config_dir+"/token.json","r") as f:
						d = json.load(f)
					token=d["civitai_token"]
				except:
					token=""
					
				ok = sg.popup_ok_cancel(out_path,title='output file',keep_on_top=window.KeepOnTop)
				if ok=="OK":
					self.thread1 = threading.Thread(target=self.run,args=(names,weights,"float","bf16",dim,None,None,out_path,meta,values["dof"+eee],token,window))
					self.thread1.start()
		return self,False

	def fin_func(self):
		try:
			if self.thread1.is_alive():
				self.thread1.join()
		except:
			pass
