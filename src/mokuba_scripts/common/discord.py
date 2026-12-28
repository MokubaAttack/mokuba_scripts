import os
import dropbox

from .func import log_time

def up_drop(path,path2,url):
	log=log_time("dropbox_upload")
	log.stamp("start : "+path2)
	dbx=dropbox.Dropbox(
		oauth2_refresh_token=url[2],
		app_key=url[0],
		app_secret=url[1]
		)
	f=open(path, "rb")
	file_size = os.path.getsize(path)
	CHUNK_SIZE = 64 * 1024 * 1024
	if file_size <= CHUNK_SIZE:
		dbx.files_upload(f.read(), "/"+path2,mode=dropbox.files.WriteMode("overwrite"))
	else:
		upload_session_start_result = dbx.files_upload_session_start(f.read(CHUNK_SIZE))
		cursor = dropbox.files.UploadSessionCursor(
			session_id=upload_session_start_result.session_id,
			offset=f.tell()
		)
		commit = dropbox.files.CommitInfo(
			path="/"+path2,
			mode=dropbox.files.WriteMode("overwrite"),
			mute=True
		)
		while f.tell() < file_size:
			if ((file_size - f.tell()) <= CHUNK_SIZE):
				dbx.files_upload_session_finish(
					f.read(CHUNK_SIZE),
					cursor,
					commit
				)
			else:
				dbx.files_upload_session_append_v2(
					f.read(CHUNK_SIZE),
					cursor
				)
				cursor.offset = f.tell()
	log.stamp(f"upload : {f.tell():,}byte")
	f.close()
	del dbx
	log.stamp("end")
	
def down_drop(path,path2,url):
	log=log_time("dropbox_download")
	log.stamp("start : "+path2)
	dbx=dropbox.Dropbox(
		oauth2_refresh_token=url[2],
		app_key=url[0],
		app_secret=url[1]
		)
	if os.path.exists(path2):
		os.remove(path2)
	dbx.files_download_to_file(path2, '/'+path)
	del dbx
	file_size = os.path.getsize(path2)
	log.stamp(f"download : {file_size:,}byte")
	log.stamp("end")
