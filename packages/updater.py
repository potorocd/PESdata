"""Update PESdata_GUI.py and PESdata_OOP.py from GitHub.

The installed version is the GitHub commit stored in packages/version.json
together with the fingerprints (git blob SHAs) of the two files as they
were installed. Old files are moved to the backup folder of the main
PESdata folder. Packages that a new version needs are installed first.
"""
import hashlib
import importlib.metadata
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

REPO = 'potorocd/PESdata'
BRANCH = 'main'
FILES = ['PESdata_GUI.py', 'packages/PESdata_OOP.py']
ENV_FILE = 'packages/quick_install/environment.yml'
API = f'https://api.github.com/repos/{REPO}'
RAW = f'https://raw.githubusercontent.com/{REPO}'
SKIP_PACKAGES = {'python', 'pip'}
IMPORT_NAMES = {'pyside6': 'PySide6', 'netcdf4': 'netCDF4', 'pillow': 'PIL',
                'pyyaml': 'yaml'}


def fetch(url, timeout=10):
    request = urllib.request.Request(url, headers={'User-Agent': 'PESdata'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_json(url, timeout=10):
    return json.loads(fetch(url, timeout).decode('utf-8'))


def blob_sha(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def local_sha(app_dir, path):
    try:
        with open(os.path.join(app_dir, *path.split('/')), 'rb') as file:
            return blob_sha(file.read())
    except OSError:
        return None


def state_path(app_dir):
    return os.path.join(app_dir, 'packages', 'version.json')


def read_state(app_dir):
    try:
        with open(state_path(app_dir), 'r') as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def write_state(app_dir, commit, files):
    with open(state_path(app_dir), 'w') as file:
        json.dump({'commit': commit, 'files': files}, file, indent=1)


def commit_info(data):
    commit = data['commit']
    return {'sha': data['sha'],
            'message': commit['message'].splitlines()[0],
            'date': commit['author']['date'][:10],
            'author': commit['author']['name']}


def remote_files(commit):
    tree = fetch_json(f'{API}/git/trees/{commit}?recursive=1')['tree']
    shas = {item['path']: item['sha'] for item in tree}
    return {path: shas.get(path) for path in FILES}


def find_installed_commit(app_dir, max_commits=15):
    local = {path: local_sha(app_dir, path) for path in FILES}
    commits = fetch_json(f'{API}/commits?sha={BRANCH}&per_page={max_commits}')
    for data in commits:
        files = remote_files(data['sha'])
        if files == local:
            return data['sha'], files
    return None


def record_installed(app_dir):
    found = find_installed_commit(app_dir)
    if found is not None:
        write_state(app_dir, *found)
    return found


def required_packages(text):
    try:
        import yaml
        dependencies = yaml.safe_load(text).get('dependencies', [])
    except Exception:
        return [], []
    conda, pip = [], []
    for item in dependencies:
        if isinstance(item, dict):
            pip += [str(name) for name in item.get('pip', [])]
        else:
            conda.append(str(item))

    def names(items):
        result = []
        for item in items:
            name = item.split()[0]
            for sign in '=<>!~[':
                name = name.split(sign)[0]
            if name and name.lower() not in SKIP_PACKAGES:
                result.append(name)
        return result
    return names(conda), names(pip)


def is_installed(name):
    try:
        importlib.metadata.distribution(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        importlib.import_module(IMPORT_NAMES.get(name.lower(), name))
        return True
    except Exception:
        return False


def missing_packages(app_dir, commit):
    try:
        text = fetch(f'{RAW}/{commit}/{ENV_FILE}').decode('utf-8')
    except Exception:
        return [], []
    conda, pip = required_packages(text)
    try:
        with open(os.path.join(app_dir, *ENV_FILE.split('/')), 'r') as file:
            old_conda, old_pip = required_packages(file.read())
    except OSError:
        old_conda, old_pip = [], []
    return ([name for name in conda
             if name not in old_conda and not is_installed(name)],
            [name for name in pip
             if name not in old_pip and not is_installed(name)])


def conda_executable():
    candidates = [os.environ.get('CONDA_EXE', '')]
    base = os.path.dirname(os.path.dirname(sys.prefix))
    for root in (sys.prefix, base):
        candidates += [os.path.join(root, 'Scripts', 'conda.exe'),
                       os.path.join(root, 'condabin', 'conda.bat'),
                       os.path.join(root, 'bin', 'conda'),
                       os.path.join(root, 'condabin', 'conda')]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def check(app_dir):
    if os.path.isdir(os.path.join(app_dir, '.git')):
        return None
    latest = commit_info(fetch_json(f'{API}/commits/{BRANCH}'))
    state = read_state(app_dir)
    if state is None:
        found = record_installed(app_dir)
        if found is not None and found[0] == latest['sha']:
            return None
        state = read_state(app_dir)
    if state is not None and state.get('commit') == latest['sha']:
        return None
    files = remote_files(latest['sha'])
    missing = missing_packages(app_dir, latest['sha'])
    if (state is not None and files == state.get('files')
            and not any(missing)):
        write_state(app_dir, latest['sha'], files)
        return None
    ahead = None
    modified = []
    if state is not None:
        try:
            compare = fetch_json(f"{API}/compare/{state['commit']}...{latest['sha']}")
            ahead = compare.get('ahead_by')
        except Exception:
            pass
        modified = [path for path in FILES
                    if local_sha(app_dir, path) != state['files'].get(path)]
    return {'latest': latest, 'files': files, 'ahead': ahead,
            'modified': modified, 'missing': missing,
            'installed': None if state is None else state.get('commit')}


def install_packages(missing):
    conda, pip = missing
    if conda:
        executable = conda_executable()
        if executable is None:
            raise RuntimeError('conda was not found. Install these packages '
                               'yourself: ' + ', '.join(conda))
        run([executable, 'install', '--yes', '--prefix', sys.prefix,
             '--channel', 'conda-forge'] + conda)
    if pip:
        run([sys.executable, '-m', 'pip', 'install'] + pip)


def run(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        lines = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(f'{os.path.basename(command[0])} failed: '
                           + (lines[-1] if lines else 'unknown error'))


def apply_update(app_dir, info, progress=print):
    commit = info['latest']['sha']
    new = {}
    for path in FILES:
        progress(f'Downloading {path}')
        data = fetch(f'{RAW}/{commit}/{path}', timeout=60)
        if blob_sha(data) != info['files'][path]:
            raise RuntimeError(f'{path} was not downloaded correctly.')
        new[path] = data
    if any(info['missing']):
        progress('Installing ' + ', '.join(sum(info['missing'], [])))
        install_packages(info['missing'])
    old = (info['installed'] or 'unknown')[:7]
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    backup = os.path.join(app_dir, 'backup', f'{stamp}_{old}')
    progress('Saving the old files')
    for path in FILES:
        target = os.path.join(app_dir, *path.split('/'))
        if os.path.isfile(target):
            copy = os.path.join(backup, *path.split('/'))
            os.makedirs(os.path.dirname(copy), exist_ok=True)
            shutil.copy2(target, copy)
    progress('Replacing the files')
    targets = {path: os.path.join(app_dir, *path.split('/')) for path in new}
    try:
        for path, data in new.items():
            with open(targets[path] + '.new', 'wb') as file:
                file.write(data)
        for path in new:
            replace_file(targets[path] + '.new', targets[path])
    finally:
        for target in targets.values():
            if os.path.exists(target + '.new'):
                try:
                    os.remove(target + '.new')
                except OSError:
                    pass
    write_state(app_dir, commit, info['files'])
    return backup


def replace_file(source, target):
    for attempt in range(10):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            time.sleep(0.3)
    try:
        os.chmod(target, stat.S_IREAD | stat.S_IWRITE)
    except OSError:
        pass
    shutil.copyfile(source, target)
    os.remove(source)


if __name__ == '__main__':
    folder = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
    print(record_installed(folder))
