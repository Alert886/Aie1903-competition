"""Password is read without echo and is never saved. Host keys must already be trusted."""
import argparse
import getpass
import os
from pathlib import Path
import shlex
import sys
import json

def main():
    import paramiko
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--user', default='root')
    sub = p.add_subparsers(dest='action', required=True)
    e = sub.add_parser('exec'); e.add_argument('command')
    sub.add_parser('session')
    for mode in ('put', 'get'):
        s = sub.add_parser(mode); s.add_argument('source'); s.add_argument('destination')
    a = p.parse_args()
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home() / '.ssh' / 'known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password = getpass.getpass('SSH password: ')
    client.connect(a.host, port=a.port, username=a.user, password=password,
                   look_for_keys=False, allow_agent=False, timeout=15)
    del password
    try:
        if a.action == 'session':
            print('SESSION_READY',flush=True)
            for line in sys.stdin:
                try:
                    job=json.loads(line)
                    if job['action']=='exec':
                        _,out,err=client.exec_command(job['command'])
                        print(out.read().decode('utf-8',errors='replace'),end='')
                        print(err.read().decode('utf-8',errors='replace'),end='')
                        print('EXIT',out.channel.recv_exit_status())
                    elif job['action'] in ('put','get'):
                        with client.open_sftp() as sftp:
                            if job['action']=='put': sftp.put(job['source'],job['destination'])
                            else:
                                Path(job['destination']).parent.mkdir(parents=True,exist_ok=True)
                                sftp.get(job['source'],job['destination'])
                    else: raise ValueError('Unknown action')
                    print('JOB_DONE',flush=True)
                except Exception as exc: print(type(exc).__name__,str(exc),'JOB_FAILED',flush=True)
            return
        if a.action == 'exec':
            _, out, err = client.exec_command(a.command)
            for line in out: print(line, end='', flush=True)
            print(err.read().decode('utf-8', errors='replace'), end='', file=sys.stderr)
            sys.exit(out.channel.recv_exit_status())
        with client.open_sftp() as sftp:
            if a.action == 'put':
                sftp.put(a.source, a.destination)
            else:
                Path(a.destination).parent.mkdir(parents=True, exist_ok=True)
                sftp.get(a.source, a.destination)
            print('Transfer complete.')
    finally:
        client.close()

if __name__ == '__main__': main()
