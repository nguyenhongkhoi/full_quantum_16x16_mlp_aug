import subprocess
import time
from pathlib import Path
import sys
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import check_integrity, extract_archive

shared = Path(sys.argv[1])
root = Path('data').resolve()
archive = root / CIFAR100.filename
for attempt in range(5):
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
        if result.returncode == 33:
            archive = root / (str(attempt) + CIFAR100.filename)
    if check_integrity(str(archive), CIFAR100.tgz_md5):
        extract_archive(str(archive), str(root))
        break
    time.sleep(10)
CIFAR100(root, train=True)
Path('source.txt').write_text(str(root))
print('PREPARED')
