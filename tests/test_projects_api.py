"""Tests for the Projects API: CRUD, picture assignment, export, and attachments."""

import gc
import json
import os
import re
import tempfile
import time
import tracemalloc
import zipfile
from io import BytesIO

from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlmodel import select

from pixlstash.db_models.entity_project import PictureSetProjectMember
from pixlstash.db_models.picture import Picture
from pixlstash.db_models.picture_project import PictureProjectMember
from pixlstash.db_models.picture_set import PictureSet, PictureSetMember
from pixlstash.server import Server
from tests.utils import API_PREFIX, upload_pictures_and_wait

PICTURES_DIR = os.path.join(os.path.dirname(__file__), "..", "pictures")


def _setup():
    temp_dir = tempfile.TemporaryDirectory()
    image_root = os.path.join(temp_dir.name, "images")
    os.makedirs(image_root, exist_ok=True)
    server_config_path = os.path.join(temp_dir.name, "server-config.json")
    with open(server_config_path, "w") as f:
        f.write(json.dumps({"port": 8000}))
    server = Server(server_config_path)
    client = TestClient(server.api)
    resp = client.post(
        "/login", json={"username": "testuser", "password": "testpassword"}
    )
    assert resp.status_code == 200
    return temp_dir, client, server


def _upload_picture(client, filename="Bad1.png"):
    img_path = os.path.join(PICTURES_DIR, filename)
    with open(img_path, "rb") as f:
        result = upload_pictures_and_wait(
            client, [("file", (filename, f, "image/png"))]
        )
    assert result["status"] == "completed"
    return result["results"][0]["picture_id"]


def _attach(client, project_id, filename, content=b"attachment"):
    resp = client.post(
        f"/projects/{project_id}/attachments",
        files={"file": (filename, content, "text/plain")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["id"]


def _project_dir(server, project_id):
    return os.path.join(server.vault.image_root, "projects", str(project_id))


def test_create_and_get_project():
    temp_dir, client, server = _setup()
    try:
        resp = client.post(
            "/projects", json={"name": "MyProject", "description": "Test"}
        )
        assert resp.status_code == 200
        project = resp.json()
        project_id = project["id"]
        assert project["name"] == "MyProject"

        resp = client.get(f"/projects/{project_id}")
        assert resp.status_code == 200
        assert resp.json()["id"] == project_id
        assert resp.json()["name"] == "MyProject"
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_list_projects():
    temp_dir, client, server = _setup()
    try:
        client.post("/projects", json={"name": "ListProject"})

        resp = client.get("/projects")
        assert resp.status_code == 200
        projects = resp.json()
        assert isinstance(projects, list)
        assert any(p["name"] == "ListProject" for p in projects)
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_update_project():
    temp_dir, client, server = _setup()
    try:
        resp = client.post("/projects", json={"name": "UpdateMe"})
        project_id = resp.json()["id"]

        resp = client.put(f"/projects/{project_id}", json={"name": "UpdatedName"})
        assert resp.status_code == 200
        assert resp.json()["name"] == "UpdatedName"

        resp = client.get(f"/projects/{project_id}")
        assert resp.status_code == 200
        assert resp.json()["name"] == "UpdatedName"
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_delete_project_pictures_survive():
    temp_dir, client, server = _setup()
    try:
        pic_id = _upload_picture(client)

        resp = client.post("/projects", json={"name": "DeleteMeProject"})
        project_id = resp.json()["id"]

        client.patch(
            "/pictures/project",
            json={"picture_ids": [pic_id], "project_id": project_id, "mode": "add"},
        )

        resp = client.delete(f"/projects/{project_id}")
        assert resp.status_code == 200

        resp = client.get(f"/projects/{project_id}")
        assert resp.status_code == 404

        resp = client.get(f"/pictures/{pic_id}/metadata")
        assert resp.status_code == 200
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_assign_pictures_to_project():
    temp_dir, client, server = _setup()
    try:
        pic_id = _upload_picture(client)

        resp = client.post("/projects", json={"name": "AssignProject"})
        project_id = resp.json()["id"]

        resp = client.patch(
            "/pictures/project",
            json={"picture_ids": [pic_id], "project_id": project_id, "mode": "add"},
        )
        assert resp.status_code == 200

        resp = client.get(f"/projects/{project_id}/summary")
        assert resp.status_code == 200
        assert resp.json()["image_count"] >= 1
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_project_export_is_valid_zip():
    """The archive goes out in large reads: a ZIP holds a newline byte about
    every 256 bytes, so sending it line by line takes thousands of sends per
    megabyte."""
    temp_dir, client, server = _setup()
    try:
        resp = client.post("/projects", json={"name": "ExportProject"})
        project_id = resp.json()["id"]
        noise = os.urandom(1 << 20)
        _attach(client, project_id, "noise.bin", noise)

        # conftest adds the API prefix to get/post/..., not to stream().
        with client.stream("GET", f"{API_PREFIX}/projects/{project_id}/export") as resp:
            assert resp.status_code == 200
            assert "zip" in resp.headers.get("content-type", "").lower()
            chunks = list(resp.iter_raw())
        assert len(chunks) < 10, len(chunks)

        with zipfile.ZipFile(BytesIO(b"".join(chunks))) as zf:
            names = zf.namelist()
            [attachment] = [n for n in names if n.endswith("/attachments/noise.bin")]
            assert zf.read(attachment) == noise
        assert any("project.json" in n for n in names)

        # Header values are Latin-1: a name outside it is sent percent-encoded.
        other = client.post("/projects", json={"name": "写真"}).json()["id"]
        resp = client.get(f"/projects/{other}/export")
        assert resp.status_code == 200
        assert resp.headers["content-disposition"] == (
            "attachment; filename*=utf-8''%E5%86%99%E7%9C%9F.zip"
        )
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_project_export_member_names_stay_inside_the_archive_root():
    """Project and attachment names become member paths, and whoever extracts
    the archive resolves `..` in them, so each must be one plain component."""
    temp_dir, client, server = _setup()
    try:
        project_id = client.post("/projects", json={"name": ".."}).json()["id"]
        _attach(client, project_id, "../../../evil.txt")
        _attach(client, project_id, "..\\..\\..\\win.txt")
        _attach(client, project_id, "CON.txt")
        _attach(client, project_id, "Report (final).pdf")

        resp = client.get(f"/projects/{project_id}/export")
        assert resp.status_code == 200
        with zipfile.ZipFile(BytesIO(resp.content)) as zf:
            names = zf.namelist()
        for name in names:
            parts = re.split(r"[/\\]", name)
            assert not {"", ".", ".."} & set(parts), names
        assert {n.split("/")[0] for n in names} == {"unnamed"}, names
        assert {n.split("/attachments/")[1] for n in names if "/attachments/" in n} == {
            "evil.txt",
            "win.txt",
            "CON_.txt",
            "Report (final).pdf",
        }
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_project_export_does_not_hold_the_archive_in_memory():
    """The archive holds every picture the project reaches, so it is built on
    disk: memory stays far below its size."""
    temp_dir, client, server = _setup()
    try:
        resp = client.post("/projects", json={"name": "LargeExport"})
        project_id = resp.json()["id"]
        size = 24 << 20
        _attach(client, project_id, "noise.bin", os.urandom(size))

        received = 0
        tracemalloc.start()
        try:
            with client.stream(
                "GET", f"{API_PREFIX}/projects/{project_id}/export"
            ) as resp:
                assert resp.status_code == 200
                for chunk in resp.iter_raw():
                    received += len(chunk)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert received > size
        assert peak < size // 3, f"{peak} bytes allocated for a {received}-byte zip"
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_project_export_reads_a_sets_pictures_in_one_query():
    """The export lists a set's pictures in one query, not one per picture,
    and still leaves out a deleted one."""
    temp_dir, client, server = _setup()
    try:
        project_id = client.post("/projects", json={"name": "ManyPictures"}).json()[
            "id"
        ]
        count = 30
        for n in range(count):
            with open(
                os.path.join(server.vault.image_root, f"many_{n}.png"), "wb"
            ) as f:
                f.write(b"picture")

        def seed(session):
            picture_set = PictureSet(name="Many")
            pictures = [
                Picture(
                    file_path=f"many_{n}.png",
                    format="png",
                    width=10,
                    height=10,
                    size_bytes=7,
                    deleted=n == 0,
                )
                for n in range(count)
            ]
            session.add_all([picture_set, *pictures])
            session.flush()
            session.add(
                PictureSetProjectMember(set_id=picture_set.id, project_id=project_id)
            )
            session.add_all(
                PictureSetMember(set_id=picture_set.id, picture_id=p.id)
                for p in pictures
            )
            session.commit()

        server.vault.db.run_task(seed)

        real_read = server.vault.db.run_immediate_read_task
        picture_reads = []

        def counting_read(fn, *args, **kwargs):
            if fn.__name__ != "gather":
                return real_read(fn, *args, **kwargs)

            def gather(session, *inner_args):
                connection = session.connection()

                def on_statement(conn, _cursor, statement, *_rest):
                    if conn is connection and re.search(r"FROM picture\b", statement):
                        picture_reads.append(statement)

                event.listen(connection.engine, "before_cursor_execute", on_statement)
                try:
                    return fn(session, *inner_args)
                finally:
                    event.remove(
                        connection.engine, "before_cursor_execute", on_statement
                    )

            return real_read(gather, *args, **kwargs)

        server.vault.db.run_immediate_read_task = counting_read
        try:
            resp = client.get(f"/projects/{project_id}/export")
        finally:
            del server.vault.db.run_immediate_read_task
        assert resp.status_code == 200
        with zipfile.ZipFile(BytesIO(resp.content)) as zf:
            exported = [n for n in zf.namelist() if "/picture_sets/Many/pictures/" in n]
        assert len(exported) == count - 1
        assert len(picture_reads) == 1, picture_reads
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_project_attachment_upload_list_delete():
    temp_dir, client, server = _setup()
    try:
        resp = client.post("/projects", json={"name": "AttachProject"})
        project_id = resp.json()["id"]

        attachment_content = b"hello attachment"
        resp = client.post(
            f"/projects/{project_id}/attachments",
            files={"file": ("note.txt", attachment_content, "text/plain")},
        )
        assert resp.status_code == 200
        att_id = resp.json()["id"]

        resp = client.get(f"/projects/{project_id}/attachments")
        assert resp.status_code == 200
        attachments = resp.json()
        assert any(a["id"] == att_id for a in attachments)

        resp = client.delete(f"/projects/{project_id}/attachments/{att_id}")
        assert resp.status_code == 200

        resp = client.get(f"/projects/{project_id}/attachments")
        assert resp.status_code == 200
        assert not any(a["id"] == att_id for a in resp.json())

        # URL bookmarks: every viewer opens these, so only web links are stored.
        # Same server, to avoid paying for another environment.
        resp = client.post(
            f"/projects/{project_id}/attachments/url",
            json={"url": "https://example.com/ref", "title": "Ref"},
        )
        assert resp.status_code == 200
        assert resp.json()["url"] == "https://example.com/ref"
        for bad in (
            "javascript:alert(1)",
            " JavaScript:alert(1)",
            "java\tscript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "//example.com/no-scheme",
            "http://[::1",  # urlsplit raises on this; must be a 400, not a 500
        ):
            resp = client.post(
                f"/projects/{project_id}/attachments/url", json={"url": bad}
            )
            assert resp.status_code == 400, bad
        resp = client.get(f"/projects/{project_id}/attachments")
        assert [a["url"] for a in resp.json() if a.get("url")] == [
            "https://example.com/ref"
        ]

        # Deleting a project removes its files and its emptied folder, and
        # leaves a file no row of it names, with the folder holding it.
        other_id = client.post("/projects", json={"name": "Emptied"}).json()["id"]
        _attach(client, other_id, "own.txt")
        assert client.delete(f"/projects/{other_id}").status_code == 200
        assert not os.path.exists(_project_dir(server, other_id))

        _attach(client, project_id, "own.txt")
        att_dir = os.path.join(_project_dir(server, project_id), "attachments")
        with open(os.path.join(att_dir, "stray.txt"), "wb") as f:
            f.write(b"not this project's")
        assert client.delete(f"/projects/{project_id}").status_code == 200
        assert os.listdir(att_dir) == ["stray.txt"]
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_deleting_a_project_keeps_the_files_of_a_project_reusing_its_id():
    """A new project takes the deleted one's id (ids are reused) and uploads
    before the delete's file cleanup runs: its file stays."""
    temp_dir, client, server = _setup()
    try:
        old_id = client.post("/projects", json={"name": "Old"}).json()["id"]
        _attach(client, old_id, "old.txt")
        real_run_task = server.vault.db.run_task
        reused = []

        def run_task(fn, *args, **kwargs):
            result = real_run_task(fn, *args, **kwargs)
            if fn.__name__ == "do_delete":
                new_id = client.post("/projects", json={"name": "New"}).json()["id"]
                reused.append((new_id, _attach(client, new_id, "new.txt", b"new")))
            return result

        server.vault.db.run_task = run_task
        try:
            assert client.delete(f"/projects/{old_id}").status_code == 200
        finally:
            del server.vault.db.run_task
        ((new_id, att_id),) = reused
        assert new_id == old_id, "the id was not reused"
        resp = client.get(f"/projects/{new_id}/attachments/{att_id}")
        assert resp.status_code == 200
        assert resp.content == b"new"
        att_dir = os.path.join(_project_dir(server, new_id), "attachments")
        assert len(os.listdir(att_dir)) == 1
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_an_attachment_whose_project_is_deleted_mid_upload_leaves_no_file():
    """The project is deleted after the file is written and before its row
    is inserted: the upload is refused and the written file goes with it."""
    temp_dir, client, server = _setup()
    try:
        project_id = client.post("/projects", json={"name": "Gone"}).json()["id"]
        att_dir = os.path.join(_project_dir(server, project_id), "attachments")
        real_run_task = server.vault.db.run_task

        def run_task(fn, *args, **kwargs):
            if fn.__name__ == "insert_record":
                assert len(os.listdir(att_dir)) == 1, "the file was not written"
                assert client.delete(f"/projects/{project_id}").status_code == 200
            return real_run_task(fn, *args, **kwargs)

        server.vault.db.run_task = run_task
        try:
            resp = client.post(
                f"/projects/{project_id}/attachments",
                files={"file": ("late.txt", b"late", "text/plain")},
            )
        finally:
            del server.vault.db.run_task
        assert resp.status_code == 404
        assert not os.path.exists(att_dir) or os.listdir(att_dir) == []
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_an_upload_whose_project_is_replaced_mid_upload_is_not_filed_on_the_new_one():
    """The project is deleted and a new one takes its id (ids are reused)
    while the file is written: the upload is refused and leaves no file."""
    temp_dir, client, server = _setup()
    try:
        old_id = client.post("/projects", json={"name": "Old"}).json()["id"]
        att_dir = os.path.join(_project_dir(server, old_id), "attachments")
        real_run_task = server.vault.db.run_task
        replaced = []

        def run_task(fn, *args, **kwargs):
            if fn.__name__ == "insert_record" and not replaced:
                assert client.delete(f"/projects/{old_id}").status_code == 200
                new = client.post("/projects", json={"name": "New"}).json()
                replaced.append(new["id"])
            return real_run_task(fn, *args, **kwargs)

        server.vault.db.run_task = run_task
        try:
            resp = client.post(
                f"/projects/{old_id}/attachments",
                files={"file": ("late.txt", b"late", "text/plain")},
            )
        finally:
            del server.vault.db.run_task
        assert replaced == [old_id], "the id was not reused"
        assert resp.status_code == 404
        assert client.get(f"/projects/{old_id}/attachments").json() == []
        assert os.listdir(att_dir) == []
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def _projects_filed_on(server, picture_id):
    """The picture's ``project_id`` and the projects it is a member of."""

    def read(session):
        members = session.exec(
            select(PictureProjectMember.project_id).where(
                PictureProjectMember.picture_id == picture_id
            )
        ).all()
        return session.get(Picture, picture_id).project_id, set(members)

    return server.vault.db.run_task(read)


def test_an_import_whose_project_is_replaced_mid_import_is_not_filed_on_the_new_one():
    """The project is deleted and a new one takes its id while the import
    runs: the picture is imported, but not filed on the new project."""
    temp_dir, client, server = _setup()
    try:
        old_id = client.post("/projects", json={"name": "Old"}).json()["id"]
        real_run_task = server.vault.db.run_task
        replaced = []

        def run_task(fn, *args, **kwargs):
            if fn.__name__ == "apply_import_context" and not replaced:
                assert client.delete(f"/projects/{old_id}").status_code == 200
                new = client.post("/projects", json={"name": "New"}).json()
                replaced.append(new["id"])
            return real_run_task(fn, *args, **kwargs)

        server.vault.db.run_task = run_task
        try:
            with open(os.path.join(PICTURES_DIR, "Bad1.png"), "rb") as f:
                result = upload_pictures_and_wait(
                    client,
                    [("file", ("Bad1.png", f, "image/png"))],
                    form_data={"project_id": str(old_id)},
                )
        finally:
            del server.vault.db.run_task
        assert replaced == [old_id], "the id was not reused"
        assert result["status"] == "completed", result
        picture_id = result["results"][0]["picture_id"]
        assert _projects_filed_on(server, picture_id) == (None, set())
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_a_staged_import_whose_project_is_replaced_is_not_filed_on_the_new_one():
    """The same for the staged import: the project is replaced after the drop,
    while its files stream in."""
    temp_dir, client, server = _setup()
    try:
        old_id = client.post("/projects", json={"name": "Old"}).json()["id"]
        resp = client.post("/pictures/import/staging", json={"project_id": old_id})
        assert resp.status_code == 200, resp.text
        staging_id = resp.json()["staging_id"]
        with open(os.path.join(PICTURES_DIR, "Bad1.png"), "rb") as f:
            resp = client.post(
                f"/pictures/import/staging/{staging_id}/files",
                files=[("file", ("Bad1.png", f, "image/png"))],
            )
        assert resp.status_code == 200, resp.text
        assert client.delete(f"/projects/{old_id}").status_code == 200
        new = client.post("/projects", json={"name": "New"}).json()
        assert new["id"] == old_id, "the id was not reused"

        resp = client.post(f"/pictures/import/staging/{staging_id}/commit")
        assert resp.status_code == 200, resp.text
        deadline = time.time() + 30
        while (
            status := client.get(f"/pictures/import/staging/{staging_id}/status").json()
        )["stage"] not in ("completed", "failed"):
            assert time.time() < deadline, status
            time.sleep(0.1)
        assert status["stage"] == "completed", status
        picture_id = server.vault.db.run_task(
            lambda session: session.exec(select(Picture.id)).one()
        )
        assert _projects_filed_on(server, picture_id) == (None, set())
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_project_get_by_name():
    temp_dir, client, server = _setup()
    try:
        resp = client.post("/projects", json={"name": "NamedProject"})
        project_id = resp.json()["id"]

        resp = client.get("/projects/NamedProject")
        assert resp.status_code == 200
        assert resp.json()["id"] == project_id
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_project_duplicate_name_rejected():
    temp_dir, client, server = _setup()
    try:
        client.post("/projects", json={"name": "DupProject"})
        resp = client.post("/projects", json={"name": "DupProject"})
        assert resp.status_code == 409
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()
