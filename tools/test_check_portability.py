import hashlib
from pathlib import Path
import tempfile
import unittest

from check_portability import manifest_errors, path_errors


class PortabilityTests(unittest.TestCase):
    def test_case_and_directories(self):
        self.assertTrue(path_errors(["A.npy", "a.npy"]))
        self.assertTrue(path_errors(["Dir/A", "dir/B"]))
        self.assertTrue(path_errors(["A", "a/b"]))
        self.assertFalse(path_errors(["A.npy", "a__lowercase.npy"]))

    def test_unicode_and_reserved(self):
        self.assertTrue(path_errors(["é/x", "e\u0301/y"]))
        for name in ("CON.txt", "aux", "COM¹.txt", "x.", "x ",
                     "a:b", "a\\b", "x/../y", "x//y", ".git/config"):
            with self.subTest(name=name):
                self.assertTrue(path_errors([name]))
        self.assertFalse(path_errors(["data/日本語.txt", "data/COM10.bin"]))

    def test_hash_uses_bytes_not_text(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            raw = b"hello\n"
            (p/"builder.py").write_bytes(raw)
            m = p/"SHA256SUMS"
            m.write_bytes((hashlib.sha256(raw).hexdigest()+"  builder.py\n").encode())
            self.assertEqual(manifest_errors(m), (1, []))
            (p/"builder.py").write_bytes(b"hello\r\n")
            self.assertTrue(manifest_errors(m)[1])

    def test_reject_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d)/"SHA256SUMS"
            m.write_bytes(("0"*64+"  ../outside\n").encode())
            self.assertTrue(manifest_errors(m)[1])


if __name__ == "__main__":
    unittest.main()