from pathlib import Path
import hashlib

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
