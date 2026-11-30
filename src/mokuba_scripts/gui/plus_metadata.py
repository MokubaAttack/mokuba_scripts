import os
import json
from PIL import Image
import FreeSimpleGUI as sg
import tkinter as tk
import pyperclip

from ..common.metadata import (
	plus_meta,
	read_meta
)
from .. import home_dir

eee="_plus_metadata"

class plus_metadata:
	default_sd={
		"pr":"",
		"ne":"",
		"st":"30",
		"sa1":"DDIM",
		"sa2":"",
		"cf":"7",
		"se":"12345",
		"cl":"2",
		"ds":"0.4",
		"hu":"1.5",
		"hum":"NEAREST",
		"hs":"20",
		"tu":"1.5",
		"tum":"NEAREST",
		"ccs":"1.0",
		"ckpt":"",
		"lora":["","","",""],
		"w":["","","",""],
		"embed":["","","",""],
		"vae":"",
		"up":"",
		"cont":"",
		"shift":"",
	}
	default_json=home_dir+"/metadata_default.json"
	
	keys=[
		"input","pr","ne","st","sa1","cf","se","cl","ckpt","lora1","lora2","lora3","lora4","embed1","embed2","embed3","embed4","w1","w2","w3","w4","vae","hu","hs","hum","ds","sa2","tu","tum","up","cont","ccs","shift"
	]
	
	def setvalues(self):
		if os.path.exists(self.default_json):
			f=open(default_json,"r")
			sd=json.load(f)
			f.close()
			e=False
		else:
			sd=self.default_sd
			e=True
		for i in range(4):
			sd["lora"+str(i+1)]=""
			sd["w"+str(i+1)]=""
			sd["embed"+str(i+1)]=""
		for i in range(len(sd["lora"])):
			sd["lora"+str(i+1)]=sd["lora"][i]
		for i in range(len(sd["w"])):
			sd["w"+str(i+1)]=sd["w"][i]
		for i in range(len(sd["embed"])):
			sd["embed"+str(i+1)]=sd["embed"][i]
		return sd,e
		
	def loadvalues(self,win,path=None):
		if path==None:
			path=self.default_json
		if os.path.exists(path):
			f=open(path,"r")
			sd=json.load(f)
			f.close()
		else:
			sd=self.default_sd
		for i in range(4):
			sd["lora"+str(i+1)]=""
			sd["w"+str(i+1)]=""
			sd["embed"+str(i+1)]=""
		for i in range(len(sd["lora"])):
			sd["lora"+str(i+1)]=sd["lora"][i]
		for i in range(len(sd["w"])):
			sd["w"+str(i+1)]=sd["w"][i]
		for i in range(len(sd["embed"])):
			sd["embed"+str(i+1)]=sd["embed"][i]
		del sd["lora"],sd["w"],sd["embed"]
		for key in sd:
			win[key+eee].update(sd[key])
	
	def savevalues(self,vs,path=None):
		sd=self.default_sd
		for key in sd:
			if key=="lora":
				for i in range(4):
					sd["lora"][i]=vs["lora"+str(i+1)+eee]
			elif key=="w":
				for i in range(4):
					sd["w"][i]=vs["w"+str(i+1)+eee]
			elif key=="embed":
				for i in range(4):
					sd["embed"][i]=vs["embed"+str(i+1)+eee]
			else:
				sd[key]=vs[key+eee]
		if path==None:
			path=self.default_json
		f=open(path,"w")
		json.dump(sd,f)
		f.close()
	
	def layout(self):
		ivs,e=self.setvalues()
		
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
			"LCM",
			"FlowMatch_Euler",
			"FlowMatch_LCM"
		]
		sc_list=[
			"","Karras","beta","exponential","sgm_uniform","simple","uniform","normal"
		]
		hum_list=["NEAREST","BOX","BILINEAR","HAMMING","BICUBIC","LANCZOS","select file"]
		
		grp_rclick_menu={}
		for key in self.keys:
			grp_rclick_menu[key+eee]=[
				"",
				[
					"-copy-::"+key+eee,"-cut-::"+key+eee,"-paste-::"+key+eee
				]
			]
			
		col1=[
			[sg.Text("prompt")],
			[sg.Multiline(ivs["pr"], size=(50, 5),key="pr"+eee,right_click_menu=grp_rclick_menu["pr"+eee])]
		]
		col2=[
			[sg.Text("negative prompt")],
			[sg.Multiline(ivs["ne"], size=(50, 5),key="ne"+eee,right_click_menu=grp_rclick_menu["ne"+eee])]
		]
		col3=[
			[sg.Text("Steps"), sg.Input(ivs["st"],key="st"+eee,right_click_menu=grp_rclick_menu["st"+eee], size=(10, 1))],
			[sg.Text("Sampler"), sg.Combo(default_value=ivs["sa1"],values=sa_list,key="sa1"+eee)],
			[sg.Text("Schedule type"), sg.Combo(default_value=ivs["sa2"],values=sc_list,key="sa2"+eee)],
			[sg.Text("CFG scale"), sg.Input(ivs["cf"],key="cf"+eee,right_click_menu=grp_rclick_menu["cf"+eee], size=(10, 1))],
			[sg.Text("Seed"), sg.Input(ivs["se"],key="se"+eee,right_click_menu=grp_rclick_menu["se"+eee], size=(20, 1))],
			[sg.Text("Clip skip"), sg.Input(ivs["cl"],key="cl"+eee,right_click_menu=grp_rclick_menu["cl"+eee], size=(10, 1))],
			[sg.Text("shift"), sg.Input(ivs["shift"],key="shift"+eee,right_click_menu=grp_rclick_menu["shift"+eee], size=(10, 1))],
		]
		col4=[
			[sg.Text("Denoising strength"), sg.Input(ivs["ds"],key="ds"+eee,right_click_menu=grp_rclick_menu["ds"+eee], size=(10, 1))],
			[sg.Text("Hires upscale"), sg.Input(ivs["hu"],key="hu"+eee,right_click_menu=grp_rclick_menu["hu"+eee], size=(10, 1))],
			[sg.Text("Hires steps"), sg.Input(ivs["hs"],key="hs"+eee,right_click_menu=grp_rclick_menu["hs"+eee], size=(10, 1))],
			[sg.Text("Hires upscaler"), sg.Combo(default_value=ivs["hum"],key="hum"+eee,values=hum_list,enable_events=True)],
			[sg.Text("Tile upscale"), sg.Input(ivs["tu"],key="tu"+eee,right_click_menu=grp_rclick_menu["tu"+eee], size=(10, 1))],
			[sg.Text("Tile upscaler"), sg.Combo(default_value=ivs["tum"],key="tum"+eee,values=hum_list,enable_events=True)],
			[sg.Text("controlnet_conditioning_scale"), sg.Input(ivs["ccs"],key="ccs"+eee,right_click_menu=grp_rclick_menu["ccs"+eee], size=(10, 1))],
		]
			
		layout=[
			[
				sg.Text("input"),
				sg.Input(key="input"+eee,right_click_menu=grp_rclick_menu["input"+eee]),sg.FileBrowse(file_types=(('image file', '.png'),('image file', '.jpg')),initial_folder=home_dir),
				sg.Button('READ', key='READ'+eee),
			],
			[sg.Column(col1),sg.Column(col2)],
			[sg.Column(col3),sg.Column(col4)],
			[sg.Text("ckpt modelVersionId"), sg.Input(ivs["ckpt"],key="ckpt"+eee,right_click_menu=grp_rclick_menu["ckpt"+eee], size=(20, 1)),sg.Text("vae modelVersionId"), sg.Input(ivs["vae"],key="vae"+eee,right_click_menu=grp_rclick_menu["vae"+eee], size=(20, 1))],
			[sg.Text("lora1 modelVersionId"), sg.Input(ivs["lora1"],key="lora1"+eee,right_click_menu=grp_rclick_menu["lora1"+eee], size=(20, 1)),sg.Text("weight"), sg.Input(ivs["w1"],key="w1"+eee,right_click_menu=grp_rclick_menu["w1"+eee], size=(10, 1))],
			[sg.Text("lora2 modelVersionId"), sg.Input(ivs["lora2"],key="lora2"+eee,right_click_menu=grp_rclick_menu["lora2"+eee], size=(20, 1)),sg.Text("weight"), sg.Input(ivs["w2"],key="w2"+eee,right_click_menu=grp_rclick_menu["w2"+eee], size=(10, 1))],
			[sg.Text("lora3 modelVersionId"), sg.Input(ivs["lora3"],key="lora3"+eee,right_click_menu=grp_rclick_menu["lora3"+eee], size=(20, 1)),sg.Text("weight"), sg.Input(ivs["w3"],key="w3"+eee,right_click_menu=grp_rclick_menu["w3"+eee], size=(10, 1))],
			[sg.Text("lora4 modelVersionId"), sg.Input(ivs["lora4"],key="lora4"+eee,right_click_menu=grp_rclick_menu["lora4"+eee], size=(20, 1)),sg.Text("weight"), sg.Input(ivs["w4"],key="w4"+eee,right_click_menu=grp_rclick_menu["w4"+eee], size=(10, 1))],
			[sg.Text("embed1 modelVersionId"), sg.Input(ivs["embed1"],key="embed1"+eee,right_click_menu=grp_rclick_menu["embed1"+eee], size=(20, 1)),sg.Text("embed2 modelVersionId"), sg.Input(ivs["embed2"],key="embed2"+eee,right_click_menu=grp_rclick_menu["embed2"+eee], size=(20, 1))],
			[sg.Text("embed3 modelVersionId"), sg.Input(ivs["embed3"],key="embed3"+eee,right_click_menu=grp_rclick_menu["embed3"+eee], size=(20, 1)),sg.Text("embed4 modelVersionId"), sg.Input(ivs["embed4"],key="embed4"+eee,right_click_menu=grp_rclick_menu["embed4"+eee], size=(20, 1))],
			[sg.Text("controlnet modelVersionId"), sg.Input(ivs["cont"],key="cont"+eee,right_click_menu=grp_rclick_menu["cont"+eee], size=(20, 1)),sg.Text("upscaler modelVersionId"), sg.Input(ivs["up"],key="up"+eee,right_click_menu=grp_rclick_menu["up"+eee], size=(20, 1))],
			[sg.Text("information",key="info"+eee)],
			[sg.Button("Save Params",key="save"+eee),sg.Button("Load Params",key="load"+eee,disabled=e),sg.Button("Save Params to",key="save2"+eee),sg.Button("Load Params from",key="load2"+eee)],
			[sg.Button("RUN",key='RUN'+eee),sg.Button('EXIT',key='EXIT'+eee),sg.Button('MENU', key='MENU'+eee)]
		]
	
		return sg.Frame('plus_metadata', layout,key="plus_metadata")
	
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED or event=="EXIT"+eee:
			return self,True
		elif event=='MENU'+eee:
			return self,"menu"
		elif event=="RUN"+eee:
			if values["input"+eee]!="" and values["ckpt"+eee]!="":
				try:
					values_keys=list(values)
					for k in values_keys:
						if k.endswith(eee):
							values[k.removesuffix(eee)]=values.pop(k)
					image = Image.open(values["input"])
					if values["input"].endswith(".jpg"):
						values["input"]=values["input"].removesuffix(".jpg")+"_meta.jpg"
					else:
						values["input"]=values["input"].removesuffix(".png")+"_meta.png"
					values["lora"]=[]
					values["w"]=[]
					values["embed"]=[]
					for i in range(4):
						if values["lora"+str(i+1)]!="":
							values["lora"].append(values["lora"+str(i+1)])
							values["w"].append(values["w"+str(i+1)])
						if values["embed"+str(i+1)]!="":
							values["embed"].append(values["embed"+str(i+1)])
						del values["lora"+str(i+1)],values["w"+str(i+1)],values["embed"+str(i+1)]
					if values["sa2"]!="":
						values["sa"]=values.pop("sa1")+" "+values.pop("sa2")
					else:
						values["sa"]=values.pop("sa1")
						del values["sa2"]
					plus_meta(values,image)
					window["info"+eee].update("fin : "+os.path.basename(values["input"]))
				except:
					window["info"+eee].update("error")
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
		elif event=="save"+eee:
			try:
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
				value = sg.popup_get_file('save file',file_types=(('json File', '.json'),),save_as=True,keep_on_top=True)
				if value!=None:
					self.savevalues(values,value)
			except:
				pass
		elif event=="load2"+eee:
			try:
				value = sg.popup_get_file('load file',file_types=(('json File', '.json'),),keep_on_top=True)
				if value!=None:
					self.loadvalues(window,value)
			except:
				pass
		elif event=="READ"+eee:
			if values["input"+eee]!="":
				try:
					image = Image.open(values["input"+eee])
					sd=read_meta(image)
					for key in self.keys[1:]:
						if key in sd:
							window[key+eee].update(sd[key])
						else:
							window[key+eee].update("")
					window["info"+eee].update("read : "+os.path.basename(values["input"+eee]))
				except:
					window["info"+eee].update("error")
		elif event=="hum"+eee:
			if values["hum"+eee]=="select file":
				value = sg.popup_get_file('upscaler file',file_types=(('upscaler File', '.pth'),),initial_folder=home_dir,keep_on_top=True)
				if value!=None:
					window["hum"+eee].update(os.path.basename(value))
				else:
					window["hum"+eee].update("NEAREST")
		elif event=="tum"+eee:
			if values["tum"+eee]=="select file":
				value = sg.popup_get_file('upscaler file',file_types=(('upscaler File', '.pth'),),initial_folder=home_dir,keep_on_top=True)
				if value!=None:
					window["tum"+eee].update(os.path.basename(value))
				else:
					window["tum"+eee].update("NEAREST")
		return self,False
					
	def fin_func(self):
		pass
