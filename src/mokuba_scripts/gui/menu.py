import FreeSimpleGUI as sg
import webbrowser

from .animagui import animagui
from .sdgui import sdgui
from .sdxlgui import sdxlgui
from .imgup import imgup
from .accuracy import accuracy
from .get_vae import get_vae
from .change_dim import change_dim
from .plus_metadata import plus_metadata
from .kaggle_dl import kaggle_dl
from .civitai_dl import civitai_dl
from .merge_lora_anima import merge_lora_anima
from .merge_lora_anima2 import merge_lora_anima2
from .merge_lora_sdxl import merge_lora_sdxl
from .merge_lora_sdxl2 import merge_lora_sdxl2
from .subtract_ckpt_anima import subtract_ckpt_anima
from .subtract_ckpt_sdxl import subtract_ckpt_sdxl
from .merge_ckpt_anima import merge_ckpt_anima
from .merge_ckpt_sdxl import merge_ckpt_sdxl
from .make_safetensors_anima import make_safetensors_anima
from .make_safetensors_sdxl import make_safetensors_sdxl
from .token_setting import token_setting
from .func import (
	change_window,
	check_civitai,
	check_kaggle
)

class_box={}
class_box["mokuani"]=animagui()
class_box["mokusd"]=sdgui()
class_box["mokusdxl"]=sdxlgui()
class_box["imgup"]=imgup()
class_box["accuracy"]=accuracy()
class_box["get_vae"]=get_vae()
class_box["change_dim"]=change_dim()
class_box["plus_metadata"]=plus_metadata()
class_box["civitai_dl"]=civitai_dl()
class_box["kaggle_dl"]=kaggle_dl()
class_box["merge_lora_anima"]=merge_lora_anima()
class_box["merge_lora_anima2"]=merge_lora_anima2()
class_box["merge_lora_sdxl"]=merge_lora_sdxl()
class_box["merge_lora_sdxl2"]=merge_lora_sdxl2()
class_box["subtract_ckpt_anima"]=subtract_ckpt_anima()
class_box["subtract_ckpt_sdxl"]=subtract_ckpt_sdxl()
class_box["merge_ckpt_anima"]=merge_ckpt_anima()
class_box["merge_ckpt_sdxl"]=merge_ckpt_sdxl()
class_box["make_safetensors_anima"]=make_safetensors_anima()
class_box["make_safetensors_sdxl"]=make_safetensors_sdxl()
class_box["token_setting"]=token_setting()
class_box["check_civitai"]=check_civitai()
class_box["check_kaggle"]=check_kaggle()

tools=[
	"mokuani",
	"mokusd",
	"mokusdxl",
	"merge_ckpt_anima",
	"merge_ckpt_sdxl",
	"make_safetensors_anima",
	"make_safetensors_sdxl",
	"merge_lora_anima",
	"merge_lora_anima2",
	"merge_lora_sdxl",
	"merge_lora_sdxl2",
	"subtract_ckpt_anima",
	"subtract_ckpt_sdxl",
	"change_dim",
	"get_vae",
	"accuracy",
	"plus_metadata",
	"civitai_dl",
	"kaggle_dl",
	"imgup",
	"token_setting",
]

key="_mokugui"

class menu:
	def layout(self):
		layout=[
			[sg.Text("Tool Name")],
			[sg.Push(),sg.Combo(default_value="mokuani",values=tools,key="tool"+key),sg.Push()],
			[sg.Push(),sg.Button('SELECT', key='SELECT'+key),sg.Button('EXIT', key='EXIT'+key),sg.Push()],
			[sg.Text("https://github.com/MokubaAttack/mokuba_scripts", enable_events=True, key="URL"+key,text_color="#000080",font=('Comic Sans MS',12,'underline'))],
		]
		return sg.Column(layout,key="mokugui")
		
	def loop_func(self,event,values,window):
		if event == sg.WINDOW_CLOSED:
			return self,True
		elif event=="EXIT"+key:
			return self,True
		elif event=="SELECT"+key:
			if values["tool"+key] in ["mokuani","civitai_dl","mokusd","mokusdxl","merge_lora_anima","merge_lora_anima2","merge_lora_sdxl","merge_lora_sdxl2","subtract_ckpt_anima","subtract_ckpt_sdxl","make_safetensors_anima","make_safetensors_sdxl"]:
				box=class_box["check_civitai"]
				if not(box.check()):
					change_window(window,"check_civitai")
					while True:
						event, values = window.read()
						box,check=box.loop_func(event,values,window)
						if check==True or check=="":
							return box,True
						elif isinstance(check, str):
							break
				box=class_box[values["tool"+key]]
			elif values["tool"+key] in ["merge_ckpt_anima","merge_ckpt_sdxl"]:
				box=class_box["check_civitai"]
				if not(box.check()):
					change_window(window,"check_civitai")
					while True:
						event, values = window.read()
						box,check=box.loop_func(event,values,window)
						if check==True or check=="":
							return box,True
						elif isinstance(check, str):
							break
				box=class_box[values["tool"+key]]
				box.change_layout(window,values)
			elif values["tool"+key] in ["kaggle_dl"]:
				box=class_box["check_kaggle"]
				if not(box.check()):
					change_window(window,"check_kaggle")
					while True:
						event, values = window.read()
						box,check=box.loop_func(event,values,window)
						if check==True:
							return box,True
						elif isinstance(check, tuple):
							if check[0]=="" or check[1]=="":
								return box,True
							break
				box=class_box[values["tool"+key]]
			elif values["tool"+key] in ["imgup","accuracy","get_vae","change_dim","plus_metadata"]:
				box=class_box[values["tool"+key]]
			elif values["tool"+key]=="token_setting":
				box=class_box[values["tool"+key]]
				box.load_token(window)
			change_window(window,values["tool"+key])
			return box,False
		elif event=="URL"+key:
			webbrowser.open("https://github.com/MokubaAttack/mokuba_scripts")
		return self,False
			
	def fin_func(self):
		pass
		
class_box["mokugui"]=menu()