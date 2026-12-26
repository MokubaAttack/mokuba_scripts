import os
import tempfile
import json
import FreeSimpleGUI as sg
from accelerate.commands import accelerate_cli
import sys
import subprocess

__version__="1.3.0"

home_dir=os.environ.get('LOCALAPPDATA',os.path.expanduser("~"))+"/mokuba_home"
home_dir=home_dir.replace("\\","/")
config_dir=home_dir+"/.config"
cache_dir=tempfile.gettempdir()+"/mokuba_cache"
cache_dir=cache_dir.replace("\\","/")

os.environ["HF_HOME"]=cache_dir
if not(os.path.exists(cache_dir)):
	os.mkdir(cache_dir)
if not(os.path.exists(home_dir)):
	os.mkdir(home_dir)
if not(os.path.exists(config_dir)):
	os.mkdir(config_dir)
	if sys.platform == "win32":
		subprocess.run(["attrib", "+H", config_dir],stdout=subprocess.DEVNULL)
		
if os.path.exists(config_dir+"/token.json"):
	f=open(config_dir+"/token.json","r")
	sd=json.load(f)
	f.close()
	if "huggingface_token" in sd:
		os.environ["HF_TOKEN"]=sd["huggingface_token"]
	
sg.theme('TealMono')

acc_path=accelerate_cli.__file__
py_path=__file__.replace("\\","/").replace("__init__.py","mokurun.py")

from .tool.dl import (
	dlc,
	dlk
)
from .tool.discord import (
	up_drop,
	down_drop
)
from .tool.run import (
	mokuani2,
	mokusd2,
	mokusdxl2
)
from .tool import (
	imgup,
	accuracy,
	get_vae,
	change_dim,
	merge_lora_anima,
	merge_lora_anima2,
	merge_lora_sdxl,
	merge_lora_sdxl2,
	make_safetensors_anima,
	make_safetensors_sdxl,
	merge_ckpt_anima,
	merge_ckpt_sdxl,
	subtract_ckpt_anima,
	subtract_ckpt_sdxl
)
