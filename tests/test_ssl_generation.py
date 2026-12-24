"""Tests for automatic self-signed SSL certificate generation."""

import datetime
import os
import stat

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.x509.oid import NameOID

from pixlstash.server import Server


def _make_ssl_config(tmpdir, keyfile_name="key.pem", certfile_name="cert.pem"):
    return {
        "require_ssl": True,
        "ssl_keyfile": os.path.join(tmpdir, keyfile_name),
        "ssl_certfile": os.path.join(tmpdir, certfile_name),
    }


def _call_ensure_ssl(server_config):
    """Invoke _ensure_ssl_certificates without constructing a full Server."""
    instance = object.__new__(Server)
    instance._server_config = server_config
    instance._ensure_ssl_certificates()


class TestEnsureSslCertificates:
    def test_generates_key_and_cert_files(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        assert os.path.exists(config["ssl_keyfile"]), "Key file was not created"
        assert os.path.exists(config["ssl_certfile"]), "Cert file was not created"

    def test_generated_cert_is_valid_pem(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        with open(config["ssl_certfile"], "rb") as f:
            cert_pem = f.read()

        cert = x509.load_pem_x509_certificate(cert_pem)
        assert cert is not None

    def test_generated_key_is_valid_pem(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        with open(config["ssl_keyfile"], "rb") as f:
            key_pem = f.read()

        key = serialization.load_pem_private_key(key_pem, password=None)
        assert key is not None

    def test_cert_common_name_is_localhost(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        with open(config["ssl_certfile"], "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())

        cn = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
        assert len(cn) == 1
        assert cn[0].value == "localhost"

    def test_cert_has_localhost_san(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        with open(config["ssl_certfile"], "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())

        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        dns_names = san.value.get_values_for_type(x509.DNSName)
        assert "localhost" in dns_names

    def test_cert_validity_is_approximately_one_year(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        with open(config["ssl_certfile"], "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())

        validity = cert.not_valid_after_utc - cert.not_valid_before_utc
        assert datetime.timedelta(days=364) <= validity <= datetime.timedelta(days=366)

    def test_cert_is_not_yet_expired(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        with open(config["ssl_certfile"], "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())

        now = datetime.datetime.now(datetime.timezone.utc)
        assert cert.not_valid_before_utc <= now <= cert.not_valid_after_utc

    def test_does_not_overwrite_existing_files(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        keyfile_mtime = os.path.getmtime(config["ssl_keyfile"])
        certfile_mtime = os.path.getmtime(config["ssl_certfile"])

        _call_ensure_ssl(config)

        assert os.path.getmtime(config["ssl_keyfile"]) == keyfile_mtime
        assert os.path.getmtime(config["ssl_certfile"]) == certfile_mtime

    def test_creates_intermediate_directories(self, tmp_path):
        nested_dir = str(tmp_path / "a" / "b" / "c")
        config = _make_ssl_config(nested_dir)
        _call_ensure_ssl(config)

        assert os.path.exists(config["ssl_keyfile"])
        assert os.path.exists(config["ssl_certfile"])

    @pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
    def test_the_key_and_its_new_folder_are_private(self, tmp_path):
        config = _make_ssl_config(str(tmp_path / "ssl"))
        old_umask = os.umask(0o022)
        try:
            _call_ensure_ssl(config)
        finally:
            os.umask(old_umask)

        assert stat.S_IMODE(os.stat(config["ssl_keyfile"]).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(tmp_path / "ssl").st_mode) == 0o700

    @pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
    def test_a_key_made_again_does_not_keep_the_old_mode(self, tmp_path):
        """An expired certificate is replaced by deleting it, and an older
        version left its key there readable for others."""
        config = _make_ssl_config(str(tmp_path))
        key = tmp_path / "key.pem"
        key.write_bytes(b"old key")
        key.chmod(0o644)

        _call_ensure_ssl(config)

        assert key.read_bytes().startswith(b"-----BEGIN RSA PRIVATE KEY-----")
        assert stat.S_IMODE(key.stat().st_mode) == 0o600

    @pytest.mark.skipif(os.name == "nt", reason="links need a privilege there")
    def test_a_supplied_key_behind_a_link_is_left_alone(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        supplied = tmp_path / "supplied.pem"
        supplied.write_bytes(b"supplied key")
        supplied.chmod(0o640)
        os.symlink(supplied, tmp_path / "key.pem")

        _call_ensure_ssl(config)

        assert supplied.read_bytes() == b"supplied key"
        assert stat.S_IMODE(supplied.stat().st_mode) == 0o640
        assert stat.S_IMODE(os.lstat(tmp_path / "key.pem").st_mode) == 0o600

    def test_key_matches_cert_public_key(self, tmp_path):
        config = _make_ssl_config(str(tmp_path))
        _call_ensure_ssl(config)

        with open(config["ssl_keyfile"], "rb") as f:
            key = serialization.load_pem_private_key(f.read(), password=None)
        with open(config["ssl_certfile"], "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())

        key_pub = key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        cert_pub = cert.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        assert key_pub == cert_pub


# ---------------------------------------------------------------------------
# init_server_config: SSL paths live in the config only when SSL is enabled.
# Regression guard for "startup keeps adding ssl_keyfile/ssl_certfile to my
# server-config even though require_ssl is off."
# ---------------------------------------------------------------------------


class TestSslConfigPersistence:
    def test_fresh_config_omits_ssl_paths_when_ssl_off(self, tmp_path):
        import json

        path = str(tmp_path / "server-config.json")
        cfg = Server.init_server_config(path)

        assert cfg.get("require_ssl") is False
        assert "ssl_keyfile" not in cfg
        assert "ssl_certfile" not in cfg
        # And nothing SSL-shaped was written to disk.
        with open(path) as f:
            on_disk = json.load(f)
        assert "ssl_keyfile" not in on_disk
        assert "ssl_certfile" not in on_disk

    def test_existing_ssl_paths_stripped_when_ssl_off(self, tmp_path):
        """A config polluted with ssl paths from an older build (require_ssl
        off) has them removed - they would never be read and just reappear."""
        import json

        path = str(tmp_path / "server-config.json")
        with open(path, "w") as f:
            json.dump(
                {
                    "require_ssl": False,
                    "ssl_keyfile": "/old/key.pem",
                    "ssl_certfile": "/old/cert.pem",
                },
                f,
            )

        cfg = Server.init_server_config(path)
        assert "ssl_keyfile" not in cfg
        assert "ssl_certfile" not in cfg

    def test_ssl_paths_injected_when_ssl_on_and_missing(self, tmp_path):
        import json

        path = str(tmp_path / "server-config.json")
        with open(path, "w") as f:
            json.dump({"require_ssl": True}, f)

        cfg = Server.init_server_config(path)
        assert cfg["ssl_keyfile"], "ssl_keyfile must be defaulted when SSL is on"
        assert cfg["ssl_certfile"], "ssl_certfile must be defaulted when SSL is on"
        assert os.path.isabs(cfg["ssl_keyfile"])
        assert os.path.isabs(cfg["ssl_certfile"])

    def test_custom_ssl_paths_preserved_when_ssl_on(self, tmp_path):
        import json

        path = str(tmp_path / "server-config.json")
        with open(path, "w") as f:
            json.dump(
                {
                    "require_ssl": True,
                    "ssl_keyfile": "/custom/k.pem",
                    "ssl_certfile": "/custom/c.pem",
                },
                f,
            )

        cfg = Server.init_server_config(path)
        assert cfg["ssl_keyfile"] == "/custom/k.pem"
        assert cfg["ssl_certfile"] == "/custom/c.pem"
