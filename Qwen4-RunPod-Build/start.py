"""Single-tenant workstation. No package installation or compiler at runtime."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess as sp
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path('/workspace')
MODELS = ROOT / 'models/qwen4'
META = Path(__file__).with_name('manifest.json')
NAME = 'Qwen4-35B-A3B-Uncensored'
REPO = 'AtomicChat/' + NAME + '-GGUF'
REV = '49f35b4c7e2180028143ce868754e005f9912439'
FILES = [NAME + f'-AD-Q5_K_M-0000{i}-of-00002.gguf' for i in (1, 2)]
FILES += [NAME + '-Repair-LoRA.gguf', 'mmproj-Qwen4-35B-A3B-F16.gguf']
BASE = f'https://huggingface.co/{REPO}/resolve/{REV}/'
children = {}

def manifest():
    url = f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true'
    response = sp.check_output(['curl', '-fsSL', '--retry', '4', url])
    info = json.loads(response)
    if info['sha'] != REV:
        raise ValueError('Unexpected model revision')
    entries = {e['rfilename']: e for e in info['siblings']}
    result = {}
    for name in FILES:
        e = entries[name]
        digest = e['lfs']['sha256']
        if len(bytes.fromhex(digest)) != 32 or e['size'] < 4:
            raise ValueError(name)
        result[name] = [e['size'], digest]
    META.write_text(json.dumps(result, indent=2))

def verify(path, size, digest):
    if path.stat().st_size != size:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == digest

def fetch(dest, size, digest):
    stamp = dest.with_suffix('.verified')
    if dest.exists():
        stat = dest.stat()
        if stat.st_size == size and stamp.exists() and stamp.read_text() == f'{digest}-{stat.st_mtime_ns}':
            print('Reusing', dest.name)
            return
        print('Checking existing file', dest.name)
        if not verify(dest, size, digest):
            raise RuntimeError(f'{dest.name} differs from pinned revision. Move it aside in JupyterLab first.')
    else:
        tmp = dest.with_suffix('.gguf.part')
        done = tmp.stat().st_size if tmp.exists() else 0
        if shutil.disk_usage(dest.parent).free < size - done:
            raise RuntimeError('Insufficient volume space for ' + dest.name)
        if done < size:
            print('Downloading', dest.name, 'from offset', done)
            sp.run(['curl', '-fLsS', '--retry', '5', '--retry-all-errors', '--connect-timeout', '30',
                    '--speed-time', '180', '--speed-limit', '1024', '-C', '-', '-o', str(tmp),
                    BASE + dest.name], check=True)
        if not verify(tmp, size, digest):
            raise RuntimeError(f'Checksum failed. Move {tmp.name} aside before retrying.')
        tmp.replace(dest)
    stamp.write_text(f'{digest}-{dest.stat().st_mtime_ns}')

def command(vision):
    ctx = int(os.getenv('CTX_SIZE', '16384'))
    layers = os.getenv('GPU_LAYERS', 'auto')
    if ctx < 1024 or not (layers in ('auto', 'all') or layers.isdigit()):
        raise ValueError('Check CTX_SIZE and GPU_LAYERS')
    args = ['/opt/llama/llama-server', '-m', str(MODELS / FILES[0]), '--lora', str(MODELS / FILES[2]),
            '--host', '127.0.0.1', '--port', '8080', '-ngl', layers, '-c', str(ctx),
            '-np', '1', '--jinja', '--alias', 'Qwen4-35B-A3B']
    if vision:
        args.extend(['--mmproj', str(MODELS / FILES[3])])
        if os.getenv('VISION_GPU', '0') != '1':
            args.append('--no-mmproj-offload')
    return args

def spawn(name, args, **config):
    print('Starting', name)
    children[name] = sp.Popen(args, env={**os.environ, **config}, cwd=ROOT/'files')

def ready(name, url, key='', timeout=900):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if children[name].poll() is not None:
            raise RuntimeError(name + ' exited. Check preceding container logs.')
        try:
            req = Request(url, headers={'Authorization':('token ' if name=='Lab' else 'Bearer ')+key} if key else {})
            with urlopen(req, timeout=4) as result:
                if result.status == 200:
                    return
        except OSError:
            pass
        time.sleep(3)
    raise TimeoutError(name + ' did not become ready')

def credentials():
    keys = ('LAB_TOKEN','WEBUI_ADMIN_PASSWORD','WEBUI_SECRET_KEY')
    items = [os.environ.pop(k, '') for k in keys]
    for k, value in zip(keys, items):
        if len(value.strip()) < 16 or '{{' in value:
            raise ValueError('Set a private RunPod secret of 16+ characters for '+k)
    if len(set(items)) != 3:
        raise ValueError('Three distinct secrets required')
    return items

def main():
    token, password, signing = credentials()
    if not ROOT.is_mount() and not any(line.split()[4]=='/workspace' for line in Path('/proc/self/mountinfo').read_text().splitlines()):
        raise RuntimeError('Mount persistent storage at /workspace')
    for k in list(os.environ):
        if k.startswith(('LLAMA_ARG_MMPROJ','RUNPOD_SECRET_')) or k in ('LLAMA_API_KEY','QWEN_BOOT'):
            os.environ.pop(k)
    for folder in (MODELS, ROOT/'files', ROOT/'notebooks', ROOT/'open-webui'):
        folder.mkdir(parents=True, exist_ok=True)
    spawn('Lab', ['/opt/lab/bin/jupyter-lab','--allow-root','--no-browser','--ip=0.0.0.0',
          '--port=8888','--ServerApp.port_retries=0','--ServerApp.allow_remote_access=True',
          '--ServerApp.root_dir=/workspace','--ServerApp.default_url=/lab/tree/files','--log-level=WARN'],
          JUPYTER_TOKEN=token)
    try:
        ready('Lab','http://127.0.0.1:8888/api/status', token, 120)
        sp.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv'],check=True)
        vision = os.getenv('VISION','1') != '0'
        entries = json.loads(META.read_text())
        for name in FILES[:4 if vision else 3]:
            fetch(MODELS/name, *entries[name])
        key = secrets.token_hex(32)
        spawn('llama.cpp',command(vision),LLAMA_API_KEY=key)
        ready('llama.cpp','http://127.0.0.1:8080/v1/models',key)
        spawn('Open WebUI',['/opt/web/bin/open-webui','serve','--host','0.0.0.0','--port','3000'],
              WEBUI_ADMIN_EMAIL=os.getenv('WEBUI_ADMIN_EMAIL','admin@example.com'),
              WEBUI_ADMIN_PASSWORD=password, WEBUI_SECRET_KEY=signing, DATA_DIR=str(ROOT/'open-webui'),
              WEBUI_AUTH='True', ENABLE_SIGNUP='False', ENABLE_INITIAL_ADMIN_SIGNUP='False',
              ENABLE_PERSISTENT_CONFIG='False',ENABLE_OLLAMA_API='False', ENABLE_OPENAI_API='True',
              OPENAI_API_BASE_URL='http://127.0.0.1:8080/v1',OPENAI_API_KEY=key, CUDA_VISIBLE_DEVICES='',
              ENABLE_PIP_INSTALL_FRONTMATTER_REQUIREMENTS='False')
        ready('Open WebUI','http://127.0.0.1:3000/health')
        print('Ready: chat 3000, files 8888')
        while True:
            for label, child in children.items():
                if child.poll() is not None:
                    raise RuntimeError(label+' stopped')
            time.sleep(5)
    except Exception as exc:
        print('Setup interrupted:',exc)
        if children['Lab'].poll() is None:
            print('JupyterLab remains available. GPU billing continues. Stop or correct and restart the pod.')
            children['Lab'].wait()
        raise

if __name__=='__main__':
    if sys.argv[1:]==['--manifest']:
        manifest()
        sys.exit()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        main()
    finally:
        for child in reversed(list(children.values())):
            if child.poll() is None:
                child.terminate()
