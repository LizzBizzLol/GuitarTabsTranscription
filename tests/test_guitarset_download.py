import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from guitarset_download import verify_archive


class Probe:
    def __init__(self, stop=False):
        self.stop = stop
    def update(self, **kwargs):
        pass
    def stopping(self):
        return self.stop


class GuitarSetDownloadTests(unittest.TestCase):
    def test_checksum_crc_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'test.zip'
            with zipfile.ZipFile(path,'w') as archive:
                archive.writestr('note.jams','{}')
            item=dict(size=path.stat().st_size,checksum='md5:'+hashlib.md5(path.read_bytes()).hexdigest())
            result=verify_archive(path,item,Probe())
            self.assertTrue(result['crc_verified'])
            self.assertEqual(result['entries'],1)
            with self.assertRaises(ValueError):
                verify_archive(path,dict(item,checksum='md5:'+'0'*32),Probe())
            with self.assertRaises(InterruptedError):
                verify_archive(path,item,Probe(True))
