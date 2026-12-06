"""Read only SFTP metadata. Never opens, downloads, executes, or removes unknown files."""
from pathlib import Path, PurePosixPath
import getpass, json, stat, datetime
import paramiko

ROOT='/ai/aiaiai/aie1903-next-20261013'
TARGET=ROOT+'/foundation_scale_next/checkpoint/.!!!wkpt876t1RCPfHyeF609070B.ppt'

def record(path,st):
    return dict(path=path,size=st.st_size,uid=st.st_uid,gid=st.st_gid,mode=oct(st.st_mode),
        symlink=stat.S_ISLNK(st.st_mode),mtime_utc=datetime.datetime.fromtimestamp(st.st_mtime,datetime.timezone.utc).isoformat(),
        atime_utc=datetime.datetime.fromtimestamp(st.st_atime,datetime.timezone.utc).isoformat())

def main():
    client=paramiko.SSHClient();client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password=getpass.getpass('SSH password (not saved): ')
    client.connect('10.27.126.1',port=31706,username='root',password=password,allow_agent=False,look_for_keys=False,timeout=8)
    password=None
    sftp=client.open_sftp();out={'scope':'SFTP lstat/listdir_attr only; no file contents read','target':record(TARGET,sftp.lstat(TARGET)),'same_pattern':[],'checkpoint_inventory':[]}
    for item in sftp.listdir_attr(ROOT+'/foundation_scale_next/checkpoint'):
        out['checkpoint_inventory'].append(record(ROOT+'/foundation_scale_next/checkpoint/'+item.filename,item))
    # Only project root, immediate child directories, and their immediate children.
    scan=[(ROOT,0)];visited=0
    while scan:
        folder,depth=scan.pop();visited+=1
        if visited>300:break
        try:items=sftp.listdir_attr(folder)
        except OSError:continue
        for item in items:
            path=folder+'/'+item.filename
            if item.filename.startswith('.!!!'):out['same_pattern'].append(record(path,item))
            if depth<2 and stat.S_ISDIR(item.st_mode) and not item.filename.startswith('.'):
                scan.append((path,depth+1))
    out['directories_listed']=visited
    sftp.close();client.close()
    target=Path(__file__).with_name('remote_metadata.json');target.write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
