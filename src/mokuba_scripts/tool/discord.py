import json

from ..common.func import (
	log_time,
	run_func
)
from .. import cache_dir

def up_drop(path,path2,url):
	params={
		"path":path,
		"path2":path2,
		"url":url,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
		
	run_func("dropbox_upload")
		
def down_drop(path,path2,url):
	params={
		"path":path,
		"path2":path2,
		"url":url,
	}
	f=open(cache_dir+"/params.json","w")
	json.dump(params,f,indent=2)
	f.close()
		
	run_func("dropbox_download")