from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['setup', 'download', 'build', 'train', 'live', 'app', 'test'])
    args = parser.parse_args()
    executable = ROOT / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))
    commands = {
        'setup': ['pip'], 'download': ['smoketrail.download'], 'build': ['smoketrail.features'],
        'train': ['smoketrail.model'], 'live': ['smoketrail.live'],
        'app': ['streamlit', 'run', 'app/streamlit_app.py', '--server.address', '127.0.0.1'],
        'test': ['pytest', '-q'],
    }
    if args.command == 'setup':
        if not executable.is_file():
            subprocess.run([sys.executable, '-m', 'venv', str(ROOT / '.venv')], cwd=ROOT, check=True)
        subprocess.run([str(executable), '-m', 'pip', 'install', '--no-cache-dir', '-r', 'requirements-dev.txt'],
                       cwd=ROOT, check=True, env=env)
        subprocess.run([str(executable), '-m', 'pip', 'check'], cwd=ROOT, check=True, env=env)
        site_path = subprocess.check_output(
            [str(executable), '-c', "import sysconfig; print(sysconfig.get_path('purelib'))"],
            cwd=ROOT, text=True,
        ).strip()
        site = Path(site_path)
        if not site.resolve().is_relative_to(ROOT / '.venv'):
            raise RuntimeError('Unexpected virtual environment package path')
        (site / 'smoketrail.pth').write_text(str(ROOT / 'src') + '\n', encoding='utf-8')
        return 0
    if not executable.is_file():
        parser.error('Run setup to create the local environment.')
    return subprocess.call([str(executable), '-m', *commands[args.command]], cwd=ROOT, env=env)

if __name__ == '__main__':
    raise SystemExit(main())
