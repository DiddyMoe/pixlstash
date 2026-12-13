"""Serving a picture's original and its cached renders.

The original is sent with the type its stored format maps to, or by its file's
extension while no format is stored, with a suggested name a header can carry.
A cached render is only served under the name this version writes.
"""

import json
import os
import tempfile
import time
from io import BytesIO

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from pixlstash.db_models import Picture
from pixlstash.db_models.reference_folder import ReferenceFolder, ReferenceFolderStatus
from pixlstash.server import Server
from pixlstash.utils.image_processing.image_utils import (
    ORIENTED_CACHE_SUFFIX,
    WATERMARK_CACHE_SUFFIX,
)
from tests.utils import bearer_client, mint_read_token, wipe_tables


@pytest.fixture(scope="module")
def server():
    with tempfile.TemporaryDirectory() as tmp:
        config_path = os.path.join(tmp, "server-config.json")
        with open(config_path, "w") as fh:
            json.dump({"disable_background_workers": True}, fh)
        with Server(server_config_path=config_path) as srv:
            yield srv


@pytest.fixture(autouse=True)
def clean_db(server):
    server.vault.db.run_task(wipe_tables, [Picture, ReferenceFolder])
    yield
    server.vault.db.run_task(wipe_tables, [Picture, ReferenceFolder])


def _add_reference_folder(server, folder: str) -> int:
    def _do(session):
        rf = ReferenceFolder(
            folder=folder, label="ext", status=ReferenceFolderStatus.ACTIVE
        )
        session.add(rf)
        session.commit()
        return rf.id

    return server.vault.db.run_task(_do)


def _add_picture(server, file_path: str, reference_folder_id=None) -> int:
    def _do(session):
        pic = Picture(file_path=file_path, reference_folder_id=reference_folder_id)
        session.add(pic)
        session.commit()
        return pic.id

    return server.vault.db.run_task(_do)


def _write_png(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (8, 8), (200, 30, 30)).save(path, format="PNG")


def _log_in(server) -> TestClient:
    owner = TestClient(server.api)
    login = owner.post(
        "/login", json={"username": "testuser", "password": "testpassword"}
    )
    assert login.status_code == 200, login.text
    return owner


def test_a_reference_video_stored_with_no_format_is_served_by_its_extension(
    server, tmp_path
):
    """A video row stored with no format is served by its file's extension,
    to its owner and through a share link, until the quality task fills one
    in (the review cards ask for it so), and is held to it: the same clip
    asked for as a PNG is not."""
    folder = tmp_path / "refs"
    folder.mkdir()
    clip = folder / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 5, (16, 16))
    if not writer.isOpened():
        pytest.skip("no OpenCV video encoder available in this environment")
    for _ in range(3):
        writer.write(np.zeros((16, 16, 3), np.uint8))
    writer.release()
    pic_id = _add_picture(server, str(clip), _add_reference_folder(server, str(folder)))
    owner = TestClient(server.api)
    try:
        login = owner.post(
            "/login", json={"username": "testuser", "password": "testpassword"}
        )
        assert login.status_code == 200, login.text

        served = owner.get(f"/pictures/{pic_id}.mp4")
        as_png = owner.get(f"/pictures/{pic_id}.png")
        link = mint_read_token(
            owner,
            "share",
            resource_type="picture",
            resource_id=pic_id,
            watermark=False,
        )
    finally:
        owner.close()
    visitor = TestClient(server.api)
    try:
        # Absolute, so the conftest leaves the path unprefixed.
        shared = visitor.get(f"http://testserver/share/{link}.mp4")
        shared_as_png = visitor.get(f"http://testserver/share/{link}.png")
    finally:
        visitor.close()

    assert (served.status_code, served.content) == (200, clip.read_bytes())
    assert as_png.status_code == 400
    assert (shared.status_code, shared.content) == (200, clip.read_bytes())
    assert shared_as_png.status_code == 404


def test_a_picture_is_served_with_its_mapped_type_and_never_sniffed(server, tmp_path):
    """The original is sent with the type its format maps to, and a format
    the map does not name is sent as ``application/octet-stream``, not a type
    guessed from the path; neither may be sniffed, and a share link serves the
    unnamed one unsniffed too."""
    folder = tmp_path / "refs"
    folder.mkdir()
    tif = folder / "scan.tif"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(tif, format="TIFF")
    unknown = folder / "blob.xyz"
    unknown.write_bytes(b"<html><script>alert(1)</script></html>")
    rf_id = _add_reference_folder(server, str(folder))
    tif_id = _add_picture(server, str(tif), rf_id)
    unknown_id = _add_picture(server, str(unknown), rf_id)
    owner = TestClient(server.api)
    try:
        login = owner.post(
            "/login", json={"username": "testuser", "password": "testpassword"}
        )
        assert login.status_code == 200, login.text

        served_tif = owner.get(f"/pictures/{tif_id}.tif")
        served_unknown = owner.get(f"/pictures/{unknown_id}.xyz")
        link = mint_read_token(
            owner,
            "share",
            resource_type="picture",
            resource_id=unknown_id,
            watermark=False,
        )
    finally:
        owner.close()
    visitor = TestClient(server.api)
    try:
        # Absolute, so the conftest leaves the path unprefixed.
        shared_unknown = visitor.get(f"http://testserver/share/{link}.xyz")
    finally:
        visitor.close()

    assert served_tif.status_code == 200
    assert served_tif.headers["content-type"] == "image/tiff"
    assert served_unknown.status_code == 200
    assert served_unknown.headers["content-type"] == "application/octet-stream"
    assert shared_unknown.status_code == 200
    assert shared_unknown.headers["content-type"] == "application/octet-stream"
    for served in (served_tif, served_unknown, shared_unknown):
        assert served.headers["x-content-type-options"] == "nosniff"


def test_an_unchanged_original_is_answered_304_for_the_owner_and_a_share_link(
    server, tmp_path
):
    """Both routes ask the browser to revalidate on every open, so a matching
    If-None-Match gets an empty 304 carrying the validator and policy again;
    any other validator still gets the file, and a revoked link gets nothing,
    validator or not."""
    folder = tmp_path / "refs"
    picture = folder / "plain.png"
    _write_png(str(picture))
    pic_id = _add_picture(
        server, str(picture), _add_reference_folder(server, str(folder))
    )

    def _set_format(session):
        session.get(Picture, pic_id).format = "PNG"
        session.commit()

    server.vault.db.run_task(_set_format)
    owner = _log_in(server)
    anonymous = TestClient(server.api)
    try:
        # Unwatermarked, so the link sends the stored file rather than a
        # re-encoded copy.
        share = mint_read_token(
            owner,
            "share",
            resource_type="picture",
            resource_id=pic_id,
            watermark=False,
        )
        # Absolute, so the conftest leaves the path unprefixed.
        shared = f"http://testserver/share/{share}.png"
        for client, url in ((owner, f"/pictures/{pic_id}.png"), (anonymous, shared)):
            first = client.get(url)
            assert (first.status_code, first.content) == (200, picture.read_bytes())
            etag, policy = first.headers["etag"], first.headers["cache-control"]

            again = client.get(url, headers={"If-None-Match": etag})
            assert (again.status_code, again.content) == (304, b""), url
            assert (again.headers["etag"], again.headers["cache-control"]) == (
                etag,
                policy,
            )

            stale = client.get(url, headers={"If-None-Match": 'W/"0-0"'})
            assert (stale.status_code, stale.content) == (200, picture.read_bytes())

        revoked = owner.delete(
            "/users/me/tokens/by-resource",
            params={"resource_type": "picture", "resource_id": pic_id},
        )
        assert revoked.status_code == 200, revoked.text
        refused = anonymous.get(shared, headers={"If-None-Match": etag})
    finally:
        owner.close()
        anonymous.close()

    assert refused.status_code == 404


def test_a_converted_original_is_answered_304_until_its_rendering_changes(
    server, tmp_path
):
    """A HEIC is converted to JPEG on every request, so a matching
    If-None-Match is answered 304; any other validator still gets the
    converted file. A recorded turn changes what is sent without changing
    the file, so it changes the validator too."""
    folder = tmp_path / "refs"
    folder.mkdir()
    folder_id = _add_reference_folder(server, str(folder))
    heic = folder / "phone.heif"
    Image.new("RGB", (16, 8), (200, 30, 30)).save(heic, format="HEIF")
    heic_id = _add_picture(server, str(heic), folder_id)
    # Stored on its side, with no turn recorded yet, so it is sent as stored.
    png = folder / "sideways.png"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (16, 8), (200, 30, 30)).save(png, format="PNG", exif=exif)
    png_id = _add_picture(server, str(png), folder_id)

    def _set(pic_id, **fields):
        def _do(session):
            pic = session.get(Picture, pic_id)
            for name, value in fields.items():
                setattr(pic, name, value)
            session.commit()

        server.vault.db.run_task(_do)

    _set(heic_id, format="HEIF")
    owner = _log_in(server)
    try:
        url = f"/pictures/{heic_id}.heif"
        first = owner.get(url)
        assert (first.status_code, first.headers["content-type"]) == (
            200,
            "image/jpeg",
        )
        etag, policy = first.headers["etag"], first.headers["cache-control"]

        again = owner.get(url, headers={"If-None-Match": etag})
        assert (again.status_code, again.content) == (304, b"")
        assert (again.headers["etag"], again.headers["cache-control"]) == (
            etag,
            policy,
        )

        stale = owner.get(url, headers={"If-None-Match": 'W/"0-0"'})
        assert (stale.status_code, stale.content) == (200, first.content)

        unturned = owner.get(f"/pictures/{png_id}.png")
        assert unturned.status_code == 200, unturned.text
        _set(png_id, orientation=6)
        turned = owner.get(
            f"/pictures/{png_id}.png",
            headers={"If-None-Match": unturned.headers["etag"]},
        )
        assert turned.status_code == 200
        assert turned.headers["etag"] != unturned.headers["etag"]
        assert Image.open(BytesIO(turned.content)).size == (8, 16)
        unchanged = owner.get(
            f"/pictures/{png_id}.png", headers={"If-None-Match": turned.headers["etag"]}
        )

        # Rewritten by another program within one second, at the same size.
        second = (png.stat().st_mtime_ns // 10**9 + 1) * 10**9
        os.utime(png, ns=(second, second))
        before = owner.get(f"/pictures/{png_id}.png")
        Image.new("RGB", (16, 8), (30, 30, 200)).save(png, format="PNG", exif=exif)
        os.utime(png, ns=(second + 5 * 10**8, second + 5 * 10**8))
        rewritten = owner.get(
            f"/pictures/{png_id}.png", headers={"If-None-Match": before.headers["etag"]}
        )
    finally:
        owner.close()

    assert unchanged.status_code == 304
    assert rewritten.status_code == 200


def test_an_original_named_outside_latin_1_is_served_with_its_name(server, tmp_path):
    """Header values are Latin-1, so the suggested name is sent percent-encoded
    as ``filename*`` instead of failing the response."""
    folder = tmp_path / "refs"
    picture = folder / "写真.png"
    _write_png(str(picture))
    pic_id = _add_picture(
        server, str(picture), _add_reference_folder(server, str(folder))
    )

    def _name(session):
        pic = session.get(Picture, pic_id)
        pic.original_file_name = picture.name
        session.add(pic)
        session.commit()

    server.vault.db.run_task(_name)
    owner = TestClient(server.api)
    try:
        login = owner.post(
            "/login", json={"username": "testuser", "password": "testpassword"}
        )
        assert login.status_code == 200, login.text
        served = owner.get(f"/pictures/{pic_id}.png")
    finally:
        owner.close()

    assert (served.status_code, served.content) == (200, picture.read_bytes())
    assert served.headers["content-disposition"] == (
        "inline; filename*=utf-8''%E5%86%99%E7%9C%9F.png"
    )


@pytest.mark.parametrize("earlier", ["_oriented", "_watermarked-v2"])
def test_a_render_cached_under_an_earlier_name_is_not_served(server, earlier):
    """A cached render is valid by mtime alone, so one cached under a name an
    earlier version wrote, with that version's metadata, is rendered again and
    cached under today's name."""
    rel = os.path.join("render-cache", earlier.lstrip("_"), "turned.png")
    path = os.path.join(server.vault.image_root, rel)
    _write_png(path)
    stale = os.path.splitext(path)[0] + earlier + ".png"
    with open(stale, "wb") as fh:
        fh.write(b"an earlier version's render")
    future = time.time() + 60
    os.utime(stale, (future, future))
    pic_id = _add_picture(server, rel)

    def _turn(session):
        pic = session.get(Picture, pic_id)
        pic.orientation = 6
        session.add(pic)
        session.commit()

    server.vault.db.run_task(_turn)
    owner = TestClient(server.api)
    try:
        login = owner.post(
            "/login", json={"username": "testuser", "password": "testpassword"}
        )
        assert login.status_code == 200, login.text
        client = owner
        if earlier.startswith("_watermarked"):
            client = bearer_client(server, mint_read_token(owner, "wm", watermark=True))
        served = client.get(f"/pictures/{pic_id}.png")
    finally:
        owner.close()

    assert served.status_code == 200, served.text
    assert served.content != b"an earlier version's render"
    if earlier.startswith("_watermarked"):
        current = WATERMARK_CACHE_SUFFIX
    else:
        current = ORIENTED_CACHE_SUFFIX
    assert os.path.isfile(os.path.splitext(path)[0] + current + ".png")
