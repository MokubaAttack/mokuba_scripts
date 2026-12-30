import json
import os

from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir
from ..common.get_token import get_token

def up_drop(path,path2,url):
	_,url,_,_=get_token("",url,"","")
	params={
		"path":path,
		"path2":path2,
		"url":url,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
		
	run_func("dropbox_upload",os.path.dirname(path))
		
def down_drop(path,path2,url):
	_,url,_,_=get_token("",url,"","")
	params={
		"path":path,
		"path2":path2,
		"url":url,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
		
	run_func("dropbox_download",os.path.dirname(path2))