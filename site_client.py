"""Imagenless Site API client for CLI sign-in, updates, and shared models."""
import json
import os
import shutil
import tempfile
import time
import webbrowser
import zipfile
from pathlib import Path
from urllib.parse import quote
import requests

FALLBACK_SITE_URL = 'https://imagenless-local-creative-cli.smoothmonk32.chatgpt.site'
PREFERRED_SITE_URL = 'https://imagenless.vercel.app'
_site_url = None
APP_VERSION = '0.2.2'
PROJECT_DIR = Path(__file__).resolve().parent
TOKEN_FILE = PROJECT_DIR / 'runtime' / 'auth.json'

def token():
    try:
        return json.loads(TOKEN_FILE.read_text(encoding='utf-8'))['access_token']
    except (OSError, KeyError, ValueError):
        return None

def site_url():
    global _site_url
    if _site_url:
        return _site_url
    override = os.environ.get('IMGLS_SITE_URL')
    if override:
        _site_url = override.rstrip('/')
        return _site_url
    try:
        response = requests.get(PREFERRED_SITE_URL + '/api/cli/latest', timeout=3)
        if response.ok and response.json().get('download') == '/imagenless-cli.zip':
            _site_url = PREFERRED_SITE_URL
            return _site_url
    except (requests.RequestException, ValueError):
        pass
    _site_url = FALLBACK_SITE_URL
    return _site_url

def api(path, method='GET', data=None, authenticated=False, timeout=30):
    headers = {'Accept': 'application/json'}
    if authenticated:
        value = token()
        if not value:
            raise RuntimeError('Sign in first with `imgls signin`.')
        headers['Authorization'] = 'Bearer ' + value
    try:
        response = requests.request(method, site_url() + path, json=data, headers=headers, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as error:
        try:
            detail = error.response.json().get('error', error.response.reason)
        except ValueError:
            detail = error.response.reason
        raise RuntimeError(f'Site request failed ({error.response.status_code}): {detail}') from error
    except requests.RequestException as error:
        raise RuntimeError(f'Cannot reach the Imagenless site: {error}') from error

def signin():
    session = api('/api/auth/device/start', method='POST', data={})
    print('Sign-in code:', session['user_code'])
    print('Open:', session['verification_uri'])
    webbrowser.open(session['verification_uri'])
    deadline = time.monotonic() + min(600, session.get('expires_in', 600))
    while time.monotonic() < deadline:
        time.sleep(max(2, session.get('interval', 3)))
        result = api('/api/auth/device/poll', method='POST', data={'device_code': session['device_code']})
        if result.get('status') == 'approved':
            TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
            temporary = TOKEN_FILE.with_suffix('.tmp')
            temporary.write_text(json.dumps({'access_token': result['access_token'], 'email': result.get('email'), 'created': time.time()}), encoding='utf-8')
            if os.name != 'nt':
                temporary.chmod(0o600)
            temporary.replace(TOKEN_FILE)
            print('Signed in as', result.get('email', 'your account'))
            return
    raise RuntimeError('Sign-in code expired. Run `imgls signin` again.')

def whoami():
    profile = api('/api/account', authenticated=True)['account']
    print(profile['displayName'], '<'+profile['email']+'>')

def signout():
    if token():
        try:
            api('/api/auth/revoke', method='POST', data={}, authenticated=True)
        except RuntimeError:
            print('Could not revoke the token on the site. It will expire after 90 days.')
    TOKEN_FILE.unlink(missing_ok=True)
    print('CLI sign-in removed from this computer.')

def model(name):
    return api('/api/models/' + quote(name, safe=''))

def download_model_file(name, kind, destination):
    url = site_url() + '/api/models/' + quote(name, safe='') + '/file/' + quote(kind, safe='')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.partial')
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as response, temporary.open('wb') as output:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    output.write(chunk)
        temporary.replace(destination)
    except (requests.RequestException, OSError) as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f'Could not download {kind} file: {error}') from error
    print('Downloaded', destination)

def update():
    latest = api('/api/cli/latest')
    version = latest['version']
    if version == APP_VERSION:
        print('Imagenless CLI is already current:', APP_VERSION)
        return
    print(f'Updating Imagenless CLI {APP_VERSION} to {version}...')
    response = requests.get(site_url() + latest['download'], timeout=60)
    response.raise_for_status()
    archive = response.content
    required = {'main.py','setup.py','text_chat.py','creative_models.py','site_client.py','ltx_fp8_runner.py','README.md'}
    with zipfile.ZipFile(__import__('io').BytesIO(archive)) as bundle:
        found = {Path(item.filename).name: item for item in bundle.infolist() if not item.is_dir()}
        if not required.issubset(found):
            raise RuntimeError('CLI download is missing required files.')
        for name in sorted(required):
            contents = bundle.read(found[name])
            target = PROJECT_DIR / name
            with tempfile.NamedTemporaryFile(dir=PROJECT_DIR, delete=False) as temporary:
                temporary.write(contents)
                temp_path = Path(temporary.name)
            if name == 'main.py' and os.name != 'nt':
                temp_path.chmod(0o755)
            temp_path.replace(target)
    print('Updated to', version)
