from .. import config_dir
import json
import os

def get_token(token,url,kag_name,kag_token):
	if token=="":
		if os.path.exists(config_dir+"/token.json"):
			f=open(config_dir+"/token.json","r")
			sd=json.load(f)
			f.close()
			try:
				token=sd["civitai_token"]
			except:
				token=""
	if url=="" or url==[]:
		if os.path.exists(config_dir+"/token.json"):
			f=open(config_dir+"/token.json","r")
			sd=json.load(f)
			f.close()
			check=sd.get("dropbox_upload",True)
			if check:
				try:
					url=[sd["dropbox_app_key"],sd["dropbox_app_secret"],sd["dropbox_refresh_token"]]
				except:
					url=""
			else:
				url=""
		else:
			url=""
	if isinstance(url,list):
		l=len(url)
		for i in range(l):
			if url[i]=="":
				url=""
				break
	if kag_name=="" or kag_token=="":
		if os.path.exists(config_dir+"/token.json"):
			f=open(config_dir+"/token.json","r")
			sd=json.load(f)
			f.close()
			try:
				kag_name=sd["kaggle_username"]
				kag_token=sd["kaggle_token"]
			except:
				kag_name=""
				kag_token=""
	return token,url,kag_name,kag_token