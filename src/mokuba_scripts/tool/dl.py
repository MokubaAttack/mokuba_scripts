import json
import os

from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

def dlc(ver_id,path,token):
	token,_,_,_=get_token(token,"","","")
	params={
		"ver_id":ver_id,
		"path":path,
		"token":token,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
		
	run_func("civitai_dl",os.path.dirname(path))
		
def dlk(ownername,dataname,username,token,path):
	_,_,username,token=get_token("","",username,token)
	params={
		"ownername":ownername,
		"dataname":dataname,
		"username":username,
		"token":token,
		"path":path,
		"win":0,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
		
	run_func("kaggle_dl",path)