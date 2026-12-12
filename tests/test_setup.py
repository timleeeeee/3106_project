"""Exercise the Windows download retry without requiring a Windows network."""

from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from ssl import SSLCertVerificationError
from subprocess import CalledProcessError, CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import URLError

import data_io


class DownloadTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        folder = stack.enter_context(TemporaryDirectory())
        self.path = Path(folder) / "data" / "ml-100k.zip"
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(patch.object(data_io.sys, "platform", "win32"))
        self.urlopen = stack.enter_context(patch.object(data_io, "urlopen"))
        self.urlopen.side_effect = URLError(SSLCertVerificationError("unknown issuer"))
        self.curl = stack.enter_context(patch.object(data_io.subprocess, "run"))

    def test_retry_with_native_curl_and_reuse_verified_cache(self):
        content = b"stand-in for the verified archive"
        self.curl.return_value = CompletedProcess([], 0, stdout=content)
        with patch.object(data_io, "DIGEST", sha256(content).hexdigest()):
            self.assertEqual(data_io.read_archive(self.path), content)
            self.assertEqual(data_io.read_archive(self.path), content)
        self.urlopen.assert_called_once()
        self.curl.assert_called_once()
        command = self.curl.call_args.args[0]
        self.assertEqual(Path(command[0]).name, "curl.exe")
        self.assertEqual(command[-1], data_io.URL)
        self.assertNotIn("--insecure", command)
        self.assertEqual(command[command.index("--proto-redir") + 1], "=https")

    def test_wrong_download_does_not_enter_cache(self):
        self.curl.return_value = CompletedProcess([], 0, stdout=b"wrong file")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            data_io.read_archive(self.path)
        self.assertFalse(self.path.exists())

    def test_failed_retry_gives_manual_destination(self):
        self.curl.side_effect = CalledProcessError(60, "curl.exe")
        with self.assertRaises(OSError) as error:
            data_io.read_archive(self.path)
        self.assertIn(str(self.path), str(error.exception))
        self.assertIn(data_io.URL, str(error.exception))
        self.assertFalse(self.path.exists())

    def test_other_network_errors_are_propagated(self):
        self.urlopen.side_effect = URLError("connection refused")
        with self.assertRaises(URLError):
            data_io.read_archive(self.path)
        self.curl.assert_not_called()
