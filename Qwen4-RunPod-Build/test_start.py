import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import start as s

class Tests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{},clear=True)
        env.start()
        self.addCleanup(env.stop)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest=Path(tmp.name)/'mock.gguf'
        self.blob=b'GGUF-test-bytes'
        self.meta=(len(self.blob),hashlib.sha256(self.blob).hexdigest())

    def test_manifest(self):
        data={'sha':s.REV,'siblings':[dict(rfilename=f,size=self.meta[0],lfs={'sha256':self.meta[1]}) for f in s.FILES]}
        with patch.object(s,'META',self.dest),patch.object(s.sp,'check_output',return_value=json.dumps(data)):
            s.manifest()
            self.assertEqual(set(json.loads(self.dest.read_text())),set(s.FILES))

    def test_fresh_resume_restart(self):
        for offset in (0,5):
            dst=self.dest.with_name(str(offset)+'.gguf')
            tmp=dst.with_suffix('.gguf.part')
            tmp.write_bytes(self.blob[:offset])
            def curl(args,check):
                self.assertIn('-C',args)
                with tmp.open('ab') as f:
                    f.write(self.blob[offset:])
            with patch.object(s.sp,'run',side_effect=curl) as runner:
                s.fetch(dst,*self.meta)
                s.fetch(dst,*self.meta)
                runner.assert_called_once()
                self.assertEqual(dst.read_bytes(),self.blob)

    def test_invalid_existing_file_preserved(self):
        self.dest.write_bytes(b'X'*len(self.blob))
        with self.assertRaises(RuntimeError):
            s.fetch(self.dest,*self.meta)
        self.assertTrue(self.dest.exists())

    def test_bad_partial(self):
        self.dest.with_suffix('.gguf.part').write_bytes(b'?'*len(self.blob))
        with self.assertRaises(RuntimeError):
            s.fetch(self.dest,*self.meta)
        self.assertFalse(self.dest.exists())

    def test_flags(self):
        args=s.command(True)
        for val in ['--mmproj','--no-mmproj-offload','--lora','auto','16384','127.0.0.1']:
            self.assertIn(val,args)
        os.environ.update(VISION_GPU='1',CTX_SIZE='32768')
        self.assertNotIn('--no-mmproj-offload',s.command(True))
        self.assertNotIn('--mmproj',s.command(False))
        self.assertIn('32768',s.command(True))

    def test_secrets(self):
        with self.assertRaises(ValueError): s.credentials()
        for i,key in enumerate(['LAB_TOKEN','WEBUI_ADMIN_PASSWORD','WEBUI_SECRET_KEY']):
            os.environ[key]=str(i)*24
        self.assertEqual(len(set(s.credentials())),3)
        self.assertFalse(os.environ)
