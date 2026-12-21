import subprocess
import time
import shutil
from pathlib import Path
import sys
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import check_integrity, extract_archive

shared = Path(sys.argv[1])
root = Path('data').resolve()
archive = root / CIFAR100.filename
sources = [shared / CIFAR100.filename, shared.parent.parent / 's1_c100_600' / 'data' / CIFAR100.filename]
parts = [p for p in sources if p.exists() and p.stat().st_size > 0]
if parts:
    shutil.copyfile(max(parts, key=lambda p:p.stat().st_size), archive)
    print('Copied bytes', archive.stat().st_size)
for attempt in range(6):
    if (shared / CIFAR100.base_folder / 'meta').exists():
        try:
            CIFAR100(shared, train=True)
            root = shared
            break
        except RuntimeError:
            pass
    if not check_integrity(str(archive), CIFAR100.tgz_md5):
        print('Downloading CIFAR-100', attempt+1)
        result = subprocess.run(['curl.exe', '-fsSL', '--connect-timeout', '45', '--speed-time', '120',
                                 '--speed-limit', '1024', '--max-time', '3600', '-C', '-',
                                 '-o', str(archive), CIFAR100.url])
        print("curl", result.returncode, "bytes", archive.stat().st_size if archive.exists() else 0)
        if result.returncode == 33 or (result.returncode == 0 and not check_integrity(str(archive), CIFAR100.tgz_md5)):
            archive = root / (str(attempt) + CIFAR100.filename)
    if check_integrity(str(archive), CIFAR100.tgz_md5):
        extract_archive(str(archive), str(root))
        break
    time.sleep(10)
CIFAR100(root, train=True)
Path('source.txt').write_text(str(root))
print('PREPARED')
