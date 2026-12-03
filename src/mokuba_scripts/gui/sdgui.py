import FreeSimpleGUI as sg
import pyperclip
import tkinter as tk
import json
import os
import threading
from accelerate.commands.launch import (
	launch_command_parser,
	launch_command
)
import time

from ..common.yaml import mk_yaml
from ..common.icon import (
	green_icon,
	red_icon
)
from .. import (
	home_dir,
	cache_dir
)

eee="_mokusd"

class sdgui:
	default_values={
		"pr":"",
		"ne":"",
		"n":"10",
		"st":"30",
		"sa":"DDIM","sc":"",
		"cf":"4",
		"se":"0",
		"x":"896",
		"y":"1152",
		"ds":"0.4",
		"hu":"1.5",
		"hs":"16",
		"hum":"NEAREST",
		"lora1":"","w1":"1.0",
		"lora2":"","w2":"1.0",
		"lora3":"","w3":"1.0",
		"lora4":"","w4":"1.0",
		"input":"",
		"out":"",
		"dtype":"bf16",
		"vae":"",
		"p1":"","n1":"",
		"p2":"","n2":"",
		"p3":"","n3":"",
		"cl":"2",
		"tu":"1.33",
		"ts":"20",
		"ccs":"1.0",
		"lowmem":True,
	}
	default_json=home_dir+"/sd_default.json"

	def mokusd2(
		self,values,win,
	):
		start=time.time()
		keys=list(values)
		for key in keys:
			values[key.removesuffix(eee)]=values.pop(key)
		win.set_icon(pngbase64=red_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=True)
		loras=[]
		lora_weights=[]
		for i in range(4):
			if values["lora"+str(i+1)]!="":
				loras.append(values["lora"+str(i+1)])
				try:
					lora_weights.append(float(values["w"+str(i+1)]))
				except:
					lora_weights.append(1.0)
				win["lora"+str(i+1)+eee].update(str(loras[-1]))
				values["lora"+str(i+1)]=str(loras[-1])
				win["w"+str(i+1)+eee].update(str(lora_weights[-1]))
				values["w"+str(i+1)]=str(lora_weights[-1])

		pos_emb=[]
		neg_emb=[]
		for i in range(3):
			if values["p"+str(i+1)]!="":
				pos_emb.append(values["p"+str(i+1)])
				win["p"+str(i+1)+eee].update(str(pos_emb[-1]))
				values["p"+str(i+1)]=str(pos_emb[-1])
			if values["n"+str(i+1)]!="":
				neg_emb.append(values["n"+str(i+1)])
				win["n"+str(i+1)+eee].update(str(neg_emb[-1]))
				values["n"+str(i+1)]=str(neg_emb[-1])
	
		try:
			n=int(values["n"])
		except:
			n=10
		win["n"+eee].update(str(n))
		values["n"]=str(n)

		try:
			gs=float(values["cf"])
		except:
			gs=4
		win["cf"+eee].update(str(gs))
		values["cf"]=str(gs)

		try:
			step=int(values["st"])
		except:
			step=32
		values["st"]=str(step)
		win["st"+eee].update(str(step))

		try:
			cs=int(values["cl"])
		except:
			cs=2
		values["cl"]=str(cs)
		win["cl"+eee].update(str(cs))

		try:
			x=int(values["x"])
		except:
			x=1024
		try:
			y=int(values["y"])
		except:
			y=1024
		values["x"]=str(x)
		win["x"+eee].update(str(x))
		values["y"]=str(y)
		win["y"+eee].update(str(y))
		
		if "," in values["se"]:
			seed=values["se"].split(",")
		else:
			seed=values["se"]

		if values["ds"]!="" and values["hs"]!="" and values["hu"]!="" and values["tu"]!="" and values["ts"]!="" and values["ccs"]!="":
			mode=2
			try:
				step2=int(values["hs"])
			except:
				step2=15
			values["hs"]=str(step2)
			win["hs"+eee].update(str(step2))
			try:
				up=float(values["hu"])
			except:
				up=1.5
			values["hu"]=str(up)
			win["hu"+eee].update(str(up))
			try:
				ss=float(values["ds"])
			except:
				ss=0.4
			values["ds"]=str(ss)
			win["ds"+eee].update(str(ss))
			try:
				up2=float(values["tu"])
			except:
				up2=1.33
			values["tu"]=str(up2)
			win["tu"+eee].update(str(up2))
			try:
				ccs=float(values["ccs"])
			except:
				ccs=1.0
			values["ccs"]=str(ccs)
			win["ccs"+eee].update(str(ccs))
			try:
				step3=int(values["ts"])
			except:
				step3=20
			values["ts"]=str(step3)
			win["ts"+eee].update(str(step3))
		elif values["ds"]!="" and values["hs"]!="" and values["hu"]!="":
			mode=1
			ccs=1.0
			up2=1.33
			step3=20
			try:
				step2=int(values["hs"])
			except:
				step2=15
			values["hs"]=str(step2)
			win["hs"+eee].update(str(step2))
			try:
				up=float(values["hu"])
			except:
				up=1.5
			values["hu"]=str(up)
			win["hu"+eee].update(str(up))
			try:
				ss=float(values["ds"])
			except:
				ss=0.4
			values["ds"]=str(ss)
			win["ds"+eee].update(str(ss))
			values["tu"]=""
			win["tu"+eee].update("")
			values["ts"]=""
			win["ts"+eee].update("")
			values["ccs"]=""
			win["ccs"+eee].update("")
		else:
			mode=0
			ss=0.4
			step2=16
			up=1.5
			ccs=1.0
			up2=1.33
			step3=20
			values["ds"]=""
			win["ds"+eee].update("")
			values["hu"]=""
			win["hu"+eee].update("")
			values["hs"]=""
			win["hs"+eee].update("")
			values["tu"]=""
			win["tu"+eee].update("")
			values["ts"]=""
			win["ts"+eee].update("")
			values["ccs"]=""
			win["ccs"+eee].update("")

		try:
			with open(home_dir+"/token.json","r") as f:
				d = json.load(f)
			token=d["civitai_token"]
		except:
			token=""
		
		params={
		"loras":loras,
		"lora_weights":lora_weights,
		"prompt":values["pr"],
		"n_prompt":values["ne"],
		"pic_number":n,
		"gs":gs,
		"step":step,
		"sample":values["sa"],
		"sgm":values["sc"],
		"seed":seed,
		"out_folder":values["out"],
		"base_safe":values["input"],
		"url":[],
		"dtype":values["dtype"],
		"x":x,
		"y":y,
		"mode":mode,
		"up":up,
		"Interpolation":values["hum"],
		"step2":step2,
		"ss":ss,
		"token":token,
		"pos_emb":pos_emb,
		"neg_emb":neg_emb,
		"vae_safe":values["vae"],
		"step3":step3,
		"up2":up2,
		"ccs":ccs,
		"gpulowmem":values["lowmem"],
		"freezeunet":values["lowmem"],
		"cs":cs,
		"qprompt":"masterpiece, best quality, ultra detailed",
		"qn_prompt":"worst quality, low quality, normal quality",
		}
		f=open(cache_dir+"/params.json","w")
		json.dump(params,f,indent=2)
		f.close()
		self.savevalues(values,values["out"]+"_params.json")

		gpu_num=int(values["gpu_number"])
		path=__file__.replace("\\","/")
		path1=path.replace("gui/sdgui.py","run/sd_run.py")
		path2=mk_yaml(gpu_num)
		parser = launch_command_parser()
		args = parser.parse_args(["--config_file",path2,"--main_process_port","0",path1])
		try:
			launch_command(args)
		except Exception as e:
			print(e)

		if os.path.exists(cache_dir+"/params.json"):
			os.remove(cache_dir+"/params.json")
		if os.path.exists(path2):
			os.remove(path2)
		if os.path.exists(cache_dir+"/stop_thread"):
			os.remove(cache_dir+"/stop_thread")
		end=time.time()
		process_min=int(round(end-start)/60)
		process_sec=round(end-start)-60*process_min
		print(str(process_min)+"min"+str(process_sec)+"sec")
		win.set_icon(pngbase64=green_icon)
		for k in win.key_dict:
			if k.startswith("RUN"):
				win[k].Update(disabled=False)

	def setvalues(self):
		iv=self.default_values
		e=True
		if os.path.exists(self.default_json):
			f=open(self.default_json,"r")
			sd=json.load(f)
			f.close()
			for k in iv:
				if k in sd:
					iv[k]=sd[k]
			e=False
		return iv,e

	def loadvalues(self,win,path=None):
		if path==None:
			f=open(self.default_json,"r")
		else:
			f=open(path,"r")
		sd=json.load(f)
		f.close()
		iv=self.default_values
		for k in iv:
			if k in sd:
				win[k+eee].update(sd[k])
			else:
				win[k+eee].update(iv[k])
	
	def savevalues(self,vs,path=None):
		iv=self.default_values
		for k in iv:
			iv[k]=vs[k]
		if path==None:
			f=open(self.default_json,"w")
		else:
			f=open(path,"w")
		json.dump(iv,f,indent=2)
		f.close()

	def layout(self):
		iv,d=self.setvalues()

		keys=[
			"input","pr","ne","st","cf","se","n","x","y","lora1","lora2","lora3","lora4","w1","w2","w3","w4","hu","hs","hum","ds","sa","sc","out","vae","p1","p2","p3","n1","n2","n3","cl","tu","ts","ccs","gpu_number"
		]

		sa_list=[
			"Euler a",
			"Euler",
			"LMS",
			"Heun",
			"DPM2",
			"DPM2 a",
			"DPM++",
			"DPM++ 2M",
			"DPM++ SDE",
			"DPM++ 2M SDE",
			"DPM++ 3M SDE",
			"DDIM",
			"PLMS",
			"UniPC",
			"LCM"
		]
		sc_list=["","Karras","beta","exponential","sgm_uniform","simple"]
		hum_list=["NEAREST","BOX","BILINEAR","HAMMING","BICUBIC","LANCZOS","select file"]

		grp_rclick_menu={}
		for key in keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			] 

		col1=[
			[sg.Text("prompt")],
			[sg.Multiline(iv["pr"],size=(50, 5),key="pr"+eee,right_click_menu=grp_rclick_menu["pr"+eee])]
		]
		col2=[
			[sg.Text("negative prompt")],
			[sg.Multiline(iv["ne"],size=(50, 5),key="ne"+eee,right_click_menu=grp_rclick_menu["ne"+eee])]
		]
		col3=[
			[sg.Text("Pic number"), sg.Input(iv["n"],key="n"+eee,right_click_menu=grp_rclick_menu["n"+eee], size=(10, 1))],
			[sg.Text("Steps"), sg.Input(iv["st"],key="st"+eee,right_click_menu=grp_rclick_menu["st"+eee], size=(10, 1))],
			[sg.Text("Sampler"), sg.Combo(default_value=iv["sa"],values=sa_list,key="sa"+eee)],
			[sg.Text("Schedule type"), sg.Combo(default_value=iv["sc"],values=sc_list,key="sc"+eee)],
			[sg.Text("CFG scale"), sg.Input(iv["cf"],key="cf"+eee,right_click_menu=grp_rclick_menu["cf"+eee], size=(10, 1))],
			[sg.Text("Seed"), sg.Input(iv["se"],key="se"+eee,right_click_menu=grp_rclick_menu["se"+eee], size=(20, 1))],
			[sg.Text("Clip skip"), sg.Input(iv["cl"],key="cl"+eee,right_click_menu=grp_rclick_menu["cl"+eee], size=(10, 1))],
		]
		col4=[
			[sg.Text("width"), sg.Input(iv["x"],key="x"+eee,right_click_menu=grp_rclick_menu["x"+eee], size=(10, 1))],
			[sg.Text("height"), sg.Input(iv["y"],key="y"+eee,right_click_menu=grp_rclick_menu["y"+eee], size=(10, 1))],
			[sg.Text("Denoising strength"), sg.Input(iv["ds"],key="ds"+eee,right_click_menu=grp_rclick_menu["ds"+eee], size=(10, 1))],
			[sg.Text("Hires upscale"), sg.Input(iv["hu"],key="hu"+eee,right_click_menu=grp_rclick_menu["hu"+eee], size=(10, 1))],
			[sg.Text("Hires steps"), sg.Input(iv["hs"],key="hs"+eee,right_click_menu=grp_rclick_menu["hs"+eee], size=(10, 1))],
			[sg.Text("Tile upscale"), sg.Input(iv["tu"],key="tu"+eee,right_click_menu=grp_rclick_menu["tu"+eee], size=(10, 1))],
			[sg.Text("Tile steps"), sg.Input(iv["ts"],key="ts"+eee,right_click_menu=grp_rclick_menu["ts"+eee], size=(10, 1))],
			[sg.Text("Upscaler"), sg.Combo(default_value=iv["hum"],key="hum"+eee,values=hum_list,enable_events=True)],
			[sg.Text("controlnet_conditioning_scale"), sg.Input(iv["ccs"],key="ccs"+eee,right_click_menu=grp_rclick_menu["ccs"+eee], size=(10, 1))],
		]
		col5=[
			[sg.Text("positive embedding")],
			[sg.Input(iv["p1"],key="p1"+eee,right_click_menu=grp_rclick_menu["p1"+eee]),sg.FilesBrowse(file_types=(('embedding file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Input(iv["p2"],key="p2"+eee,right_click_menu=grp_rclick_menu["p2"+eee]),sg.FilesBrowse(file_types=(('embedding file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Input(iv["p3"],key="p3"+eee,right_click_menu=grp_rclick_menu["p3"+eee]),sg.FilesBrowse(file_types=(('embedding file', '.safetensors'),),initial_folder=home_dir)],
		]
		col6=[
			[sg.Text("negative embedding")],
			[sg.Input(iv["n1"],key="n1"+eee,right_click_menu=grp_rclick_menu["n1"+eee]),sg.FilesBrowse(file_types=(('embedding file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Input(iv["n2"],key="n2"+eee,right_click_menu=grp_rclick_menu["n2"+eee]),sg.FilesBrowse(file_types=(('embedding file', '.safetensors'),),initial_folder=home_dir)],
			[sg.Input(iv["n3"],key="n3"+eee,right_click_menu=grp_rclick_menu["n3"+eee]),sg.FilesBrowse(file_types=(('embedding file', '.safetensors'),),initial_folder=home_dir)],
		]
		col7=[
			[
				sg.Text("dtype"), sg.Combo(default_value=iv["dtype"],values=["f32","f16","bf16"],key="dtype"+eee),
				sg.Text("gpu number"), sg.Input("1",key="gpu_number"+eee,right_click_menu=grp_rclick_menu["gpu_number"+eee], size=(10, 1)),
				sg.Checkbox('gpu low memory', key='lowmem'+eee,default=iv["lowmem"])
			],
			[sg.Text("output folder")],
			[sg.Input(iv["out"],key="out"+eee,right_click_menu=grp_rclick_menu["out"+eee]),sg.FolderBrowse(initial_folder=home_dir)],
			[sg.Button("Save Params",key="save"+eee),sg.Button("Load Params",key="load"+eee,disabled=d)],
			[sg.Button("Save Params to",key="save2"+eee),sg.Button("Load Params from",key="load2"+eee)],
			[sg.Button('RUN', key='RUN'+eee),sg.Button('EXIT', key='EXIT'+eee),sg.Button('STOP', key='STOP'+eee),sg.Button('MENU', key='MENU'+eee)]
		]

		layout=[
			[
				sg.Text("ckpt"),
				sg.Input(iv["input"],key="input"+eee,right_click_menu=grp_rclick_menu["input"+eee]),sg.FileBrowse(file_types=(('ckpt file', '.safetensors'),),initial_folder=home_dir),
			],
			[
				sg.Text("lora1"),
				sg.Input(iv["lora1"],key="lora1"+eee,right_click_menu=grp_rclick_menu["lora1"+eee]),sg.FileBrowse(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir),
				sg.Text("weight"),
				sg.Input(iv["w1"],key="w1"+eee,right_click_menu=grp_rclick_menu["w1"+eee], size=(10, 1))
			],
			[
				sg.Text("lora2"),
				sg.Input(iv["lora2"],key="lora2"+eee,right_click_menu=grp_rclick_menu["lora2"+eee]),sg.FileBrowse(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir),
				sg.Text("weight"),
				sg.Input(iv["w2"],key="w2"+eee,right_click_menu=grp_rclick_menu["w2"+eee], size=(10, 1))
			],
			[
				sg.Text("lora3"),
				sg.Input(iv["lora3"],key="lora3"+eee,right_click_menu=grp_rclick_menu["lora3"+eee]),sg.FileBrowse(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir),
				sg.Text("weight"),
				sg.Input(iv["w3"],key="w3"+eee,right_click_menu=grp_rclick_menu["w3"+eee], size=(10, 1))
			],
			[
				sg.Text("lora4"),
				sg.Input(iv["lora4"],key="lora4"+eee,right_click_menu=grp_rclick_menu["lora4"+eee]),sg.FileBrowse(file_types=(('lora file', '.safetensors'),),initial_folder=home_dir),
				sg.Text("weight"),
				sg.Input(iv["w4"],key="w4"+eee,right_click_menu=grp_rclick_menu["w4"+eee], size=(10, 1))
			],
			[
				sg.Text("vae"),
				sg.Input(iv["vae"],key="vae"+eee,right_click_menu=grp_rclick_menu["vae"+eee]),sg.FileBrowse(file_types=(('vae file', '.safetensors'),),initial_folder=home_dir),
			],
			[sg.Column(col5),sg.Column(col6)],
			[sg.Column(col1),sg.Column(col2)],
			[sg.Column(col3),sg.Column(col4),sg.Column(col7)],
		]

		return sg.Frame('mokusd', layout,key="mokusd")

	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=="RUN":
			if values["input"+eee]!="" and values["out"+eee]!="":
				self.thread1 = threading.Thread(target=self.mokusd2,args=(values,window))
				self.thread1.start()
		elif "-copy-" in event:
			try:
				key=event.replace("-copy-::","")
				selected = window[key].widget.selection_get()
				pyperclip.copy(selected)
			except:
				pass
		elif "-cut-" in event:
			try:
				key=event.replace("-cut-::","")
				selected = window[key].widget.selection_get()
				pyperclip.copy(selected)
				window[key].widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
			except:
				pass
		elif "-paste-" in event:
			try:
				key=event.replace("-paste-::","")
				selected = pyperclip.paste()
				insert_pos = window[key].widget.index("insert")
				window[key].Widget.insert(insert_pos, selected)
				window[key].widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
			except:
				pass
		elif event=="hum"+eee:
			if values["hum"+eee]=="select file":
				value = sg.popup_get_file(
					'upscaler file',
					file_types=(('upscaler File', '.pth'),),
					initial_folder=home_dir,
					keep_on_top=True
				)
				if value!=None:
					window["hum"+eee].update(value)
				else:
					window["hum"+eee].update("NEAREST")
		elif event=="save"+eee:
			try:
				keys=list(values)
				for key in keys:
					values[key.removesuffix(eee)]=values.pop(key)
				self.savevalues(values)
				window["load"+eee].update(disabled=False)
			except:
				pass
		elif event=="load"+eee:
			try:
				self.loadvalues(window)
			except:
				pass
		elif event=="save2"+eee:
			try:
				value = sg.popup_get_file(
					'save file',
					file_types=(('json File', '.json'),),
					save_as=True,
					initial_folder=home_dir,
					keep_on_top=True
				)
				if value!=None:
					keys=list(values)
					for key in keys:
						values[key.removesuffix(eee)]=values.pop(key)
					self.savevalues(values,value)
			except:
				pass
		elif event=="load2"+eee:
			try:
				value = sg.popup_get_file(
					'load file',
					file_types=(('json File', '.json'),),
					initial_folder=home_dir,
					keep_on_top=True
				)
				if value!=None:
					self.loadvalues(window,value)
			except:
				pass
		elif event=="STOP"+eee:
			try:
				if self.thread1.is_alive():
					f=open(cache_dir+"/stop_thread","w")
					f.close()
			except:
				pass
		elif event=='MENU'+eee:
			return self,"menu"
		return self,False
			
	def fin_func(self):
		try:
			if self.thread1.is_alive():
				f=open(cache_dir+"/stop_thread","w")
				f.close()
				self.thread1.join()
		except:
			pass
