"""Caller-sized id lists hold past SQLite's bound-parameter limit.

An ``IN`` list binds one parameter per id, and SQLite refuses a statement that
binds more than 999 before 3.32 (32,766 since). ``_sqlite_variable_ceiling``
pins every vault connection to 999 for one block, so each test here sends one
id more than that and would fail with "too many SQL variables" on any build if
its site went back to one plain ``IN``.
"""

import json
import os
import tempfile
import time
from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlmodel import delete, select, update

from pixlstash.db_models import (
    Character,
    Face,
    Picture,
    PictureLikeness,
    PictureSet,
    PictureProjectMember,
    PictureSetMember,
    PictureStack,
    Project,
    Tag,
)
from pixlstash.db_models.tag import DEFAULT_SMART_SCORE_PENALIZED_TAGS
from pixlstash.server import Server
from pixlstash.utils.service.export_utils import ExportUtils
from pixlstash.utils.sql_chunking import in_json
from tests.test_keep_cover_only import _sqlite_variable_ceiling
from tests.utils import API_PREFIX, mint_read_token

# One id past the pinned ceiling.
OVER = 1000
POOL_TAG = "idlist-pool-tag"


@pytest.fixture(scope="module")
def env():
    """A library of OVER pictures, all in one set and one tagged, with one person.

    The person's only face is on the last picture, so a read that stopped one
    chunk short would miss it.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = os.path.join(temp_dir, "server-config.json")
        with open(config_path, "w") as fh:
            json.dump({"disable_background_workers": True}, fh)
        with Server(config_path) as server:
            owner = TestClient(server.api)
            r = owner.post(
                f"{API_PREFIX}/login",
                json={"username": "owner", "password": "example-owner-password"},
            )
            assert r.status_code == 200, r.text

            def seed(session):
                now = datetime.now(timezone.utc)
                pool = [
                    Picture(
                        file_path=f"/nonexistent/idlist-{n}.png",
                        format="png",
                        width=64,
                        height=64,
                        pixel_sha=f"idlist-{n}",
                        imported_at=now,
                        smart_score=1.0,
                        image_embedding=np.full(8, 1.0 + n, np.float32).tobytes(),
                    )
                    for n in range(OVER)
                ]
                picture_set = PictureSet(name="idlist-set")
                person = Character(name="idlist-person")
                session.add_all([*pool, picture_set, person])
                session.flush()
                for pic in pool:
                    session.add(
                        PictureSetMember(set_id=picture_set.id, picture_id=pic.id)
                    )
                    session.add(Tag(picture_id=pic.id, tag=POOL_TAG))
                session.commit()
                return (
                    sorted(int(pic.id) for pic in pool),
                    int(picture_set.id),
                    int(person.id),
                )

            pool_ids, set_id, person_id = server.vault.db.run_task(seed)
            yield server, owner, pool_ids, set_id, person_id


def _stack_each(session, pool_ids):
    """Put each picture at the head of a stack of its own."""
    stacks = [PictureStack() for _ in pool_ids]
    session.add_all(stacks)
    session.flush()
    for pid, stack in zip(pool_ids, stacks):
        session.exec(
            update(Picture)
            .where(Picture.id == pid)
            .values(stack_id=stack.id, stack_position=0)
        )
    session.commit()


def _unstack(session):
    session.exec(update(Picture).values(stack_id=None, stack_position=None))
    session.exec(delete(PictureStack))
    session.commit()


def test_in_json_matches_a_list_past_the_ceiling(env):
    """``in_json`` binds the whole list as one parameter; text matches by case."""
    server, _owner, pool_ids, _set_id, _person_id = env

    def read(session):
        ids = session.exec(select(Picture.id).where(in_json(Picture.id, pool_ids)))
        tags = session.exec(
            select(Tag.tag).where(in_json(Tag.tag, [POOL_TAG.upper()])).limit(1)
        )
        return sorted(ids.all()), tags.all()

    with _sqlite_variable_ceiling(server):
        ids, upper = server.vault.db.run_task(read)
    assert ids == pool_ids
    assert upper == []


def test_a_flush_touching_every_picture_resets_every_smart_score(env):
    """A face added to each of OVER pictures in one flush clears all their scores."""
    server, _owner, pool_ids, _set_id, _person_id = env

    def add_faces(session):
        for pid in pool_ids:
            session.add(
                Face(picture_id=pid, frame_index=0, face_index=1, bbox=[0, 0, 4, 4])
            )
        session.commit()

    with _sqlite_variable_ceiling(server):
        server.vault.db.run_task(add_faces)

    scored = server.vault.db.run_task(
        lambda session: session.exec(
            select(Picture.id).where(Picture.smart_score.is_not(None))
        ).all()
    )
    assert scored == []


def test_likeness_search_from_a_set_past_the_ceiling(env):
    """A set of OVER pictures is read whole as the query, the scope and its tags."""
    server, owner, pool_ids, set_id, _person_id = env
    params = {
        "source_set_id": set_id,
        "set_id": set_id,
        "include_tag_counts": "true",
        "top_n": 5,
    }
    with _sqlite_variable_ceiling(server):
        r = owner.post(f"{API_PREFIX}/pictures/likeness-search", params=params)
    assert r.status_code == 200, r.text
    matches = r.json()
    assert len(matches) == 5
    assert {m["tags_total"] for m in matches} == {1}


def test_a_set_filter_past_the_ceiling_reads_every_set(env):
    """``GET /pictures?set_ids=..`` naming OVER sets lists the last one's pictures."""
    server, owner, pool_ids, _set_id, _person_id = env

    def seed(session):
        small = PictureSet(name="idlist-small-set")
        session.add(small)
        session.flush()
        for pid in pool_ids[:3]:
            session.add(PictureSetMember(set_id=small.id, picture_id=pid))
        session.commit()
        return int(small.id)

    small_id = server.vault.db.run_task(seed)
    set_ids = [small_id + 1 + n for n in range(OVER - 1)] + [small_id]
    with _sqlite_variable_ceiling(server):
        r = owner.get(
            f"{API_PREFIX}/pictures", params={"set_ids": set_ids, "fields": "grid"}
        )
    assert r.status_code == 200, r.text
    assert sorted(pic["id"] for pic in r.json()) == pool_ids[:3]


def test_a_listing_scoped_past_the_ceiling_reads_the_scope_whole(env):
    """A set, or an ``id`` list, of OVER pictures narrows each listing branch.

    The count and the page each read the scope, so each is asked; the page's
    offset puts its rows past the ceiling while its length stays under it.
    """
    server, owner, pool_ids, set_id, _person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )
    scopes = {
        "set": {"set_id": set_id},
        "no person": {
            "id": pool_ids,
            "character_id": "UNASSIGNED",
            "unassigned_by": "character",
        },
        "scrapheap": {"id": pool_ids, "only_deleted": "true"},
    }
    page = {"offset": OVER - 5, "limit": 10, "fields": "grid"}
    with _sqlite_variable_ceiling(server):
        answers = {
            name: (
                client.get(f"{API_PREFIX}/pictures/count", params=params),
                client.get(f"{API_PREFIX}/pictures", params={**params, **page}),
            )
            for name, params in scopes.items()
        }
    statuses = {
        name: (c.status_code, p.status_code) for name, (c, p) in answers.items()
    }
    assert statuses == dict.fromkeys(scopes, (200, 200))
    listed = {
        name: (
            c.json()["count"],
            len(p.json()),
            {pic["id"] for pic in p.json()} <= set(pool_ids),
        )
        for name, (c, p) in answers.items()
    }
    assert listed == {
        "set": (OVER, 5, True),
        "no person": (OVER, 5, True),
        "scrapheap": (0, 0, True),
    }


def test_an_unpaged_listing_past_the_ceiling_counts_every_stack(env):
    """An unpaged listing of OVER pictures counts each one's stack.

    The listing is not paged by default, so the page itself is past the
    ceiling, and so are its stacks: each picture here leads a stack of its own.
    """
    server, owner, pool_ids, set_id, _person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )

    server.vault.db.run_task(_stack_each, pool_ids)
    try:
        with _sqlite_variable_ceiling(server):
            r = client.get(
                f"{API_PREFIX}/pictures", params={"set_id": set_id, "fields": "grid"}
            )
    finally:
        server.vault.db.run_task(_unstack)
    assert r.status_code == 200, r.text
    assert sorted(pic["id"] for pic in r.json()) == pool_ids
    assert {pic["stack_count"] for pic in r.json()} == {1}


def test_a_set_past_the_ceiling_is_read_whole(env):
    """A set of OVER pictures, each leading a stack of its own, is read whole.

    The set view reads its members' hidden tags, rows, stacks and stack
    counts, in the default and the smart-score sort, and the members list
    expands their stacks; each reads every member.
    """
    server, owner, pool_ids, set_id, _person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )
    hide = client.patch(
        f"{API_PREFIX}/users/me/config", json={"hidden_tags": ["idlist-hidden"]}
    )
    assert hide.status_code == 200, hide.text
    server.vault.db.run_task(_stack_each, pool_ids)
    try:
        with _sqlite_variable_ceiling(server):
            views = [
                client.get(
                    f"{API_PREFIX}/picture_sets/{set_id}",
                    params={"apply_tag_filter": "true", **sort},
                )
                for sort in ({}, {"sort": "SMART_SCORE"})
            ]
            members = client.get(
                f"{API_PREFIX}/picture_sets/{set_id}/members",
                params={"expand_stacks": "true"},
            )
    finally:
        server.vault.db.run_task(_unstack)
        client.patch(f"{API_PREFIX}/users/me/config", json={"hidden_tags": []})
    answers = [*views, members]
    assert [r.status_code for r in answers] == [200, 200, 200], [
        r.text for r in answers
    ]
    for view in views:
        assert sorted(pic["id"] for pic in view.json()["pictures"]) == pool_ids
        assert {pic["stack_count"] for pic in view.json()["pictures"]} == {1}
    assert sorted(members.json()["picture_ids"]) == pool_ids


def test_the_add_to_menus_read_a_selection_past_the_ceiling(env):
    """The set, project and person menus' membership reads take a selection of
    OVER pictures.

    Each picture leads a stack of its own, so the set read's stack expansion
    reads past the ceiling as well. The last picture is the only one in the
    project and the only one with the person's face, so a read that dropped
    part of the selection would miss it.
    """
    server, owner, pool_ids, set_id, person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )
    last = pool_ids[-1]

    def seed(session):
        project = Project(name="idlist-menu")
        face = Face(
            picture_id=last,
            frame_index=0,
            face_index=7,
            character_id=person_id,
            bbox=[0, 0, 4, 4],
        )
        session.add_all([project, face])
        session.flush()
        session.add(PictureProjectMember(project_id=project.id, picture_id=last))
        session.commit()
        return int(project.id)

    def unseed(session, project_id):
        session.exec(delete(Face).where(Face.face_index == 7))
        session.exec(
            delete(PictureProjectMember).where(
                PictureProjectMember.project_id == project_id
            )
        )
        session.exec(delete(Project).where(Project.id == project_id))
        session.commit()

    project_id = server.vault.db.run_task(seed)
    server.vault.db.run_task(_stack_each, pool_ids)
    try:
        with _sqlite_variable_ceiling(server):
            answers = [
                client.post(
                    f"{API_PREFIX}/{kind}/membership", json={"picture_ids": pool_ids}
                )
                for kind in ("picture_sets", "projects", "characters")
            ]
    finally:
        server.vault.db.run_task(_unstack)
        server.vault.db.run_task(unseed, project_id)
    assert [r.status_code for r in answers] == [200, 200, 200], [
        r.text for r in answers
    ]
    sets, projects, people = (r.json() for r in answers)
    assert sorted(sets[str(set_id)]) == pool_ids
    assert projects == {
        "project_assignments": {str(project_id): [last]},
        "unassigned_picture_ids": pool_ids[:-1],
    }
    assert people["character_assignments"] == {str(person_id): [last]}


def test_a_share_link_past_the_ceiling_reads_its_filter_menus(env):
    """A set link of OVER pictures lists its checkpoints, LoRAs and tags.

    Only the last picture records a checkpoint and a LoRA. A link to the first
    picture alone still sees neither, and the owner sees both.
    """
    server, owner, pool_ids, set_id, _person_id = env
    last = pool_ids[-1]
    owner_client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )

    def link(**restriction) -> TestClient:
        token = mint_read_token(owner_client, "idlist menus", **restriction)
        client = TestClient(server.api, raise_server_exceptions=False)
        client.headers.update({"Authorization": f"Bearer {token}"})
        return client

    def record(session, models, loras):
        session.exec(
            update(Picture)
            .where(Picture.id == last)
            .values(comfyui_models=models, comfyui_loras=loras)
        )
        session.commit()

    clients = {
        "set link": link(resource_type="picture_set", resource_id=set_id),
        "first-picture link": link(resource_type="picture", resource_id=pool_ids[0]),
        "owner": owner_client,
    }
    server.vault.db.run_task(
        record, '["idlist-model.safetensors"]', '["idlist-lora.safetensors"]'
    )
    try:
        with _sqlite_variable_ceiling(server):
            answers = {
                name: [
                    client.get(f"{API_PREFIX}/{path}")
                    for path in (
                        "pictures/comfyui_models",
                        "pictures/comfyui_loras",
                        "tags",
                    )
                ]
                for name, client in clients.items()
            }
    finally:
        server.vault.db.run_task(record, None, None)
    statuses = {name: [r.status_code for r in rs] for name, rs in answers.items()}
    assert statuses == dict.fromkeys(clients, [200, 200, 200]), {
        name: [r.text for r in rs] for name, rs in answers.items()
    }
    menus = {
        name: (
            [option["value"] for option in models.json()],
            [option["value"] for option in loras.json()],
            {row["tag"]: row["count"] for row in tags.json()}.get(POOL_TAG),
        )
        for name, (models, loras, tags) in answers.items()
    }
    found = (["idlist-model.safetensors"], ["idlist-lora.safetensors"], OVER)
    assert menus == {
        "set link": found,
        "first-picture link": ([], [], 1),
        "owner": found,
    }


def test_batch_thumbnails_past_the_ceiling_answer_every_picture(env):
    """POST /pictures/thumbnails answers a batch of OVER pictures, and the last
    one's penalised tag and face, which a read that dropped part of the batch
    would miss."""
    server, owner, pool_ids, _set_id, person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )
    last = pool_ids[-1]
    penalised = next(iter(DEFAULT_SMART_SCORE_PENALIZED_TAGS))

    def seed(session):
        session.add_all(
            [
                Tag(picture_id=last, tag=penalised),
                Face(
                    picture_id=last,
                    frame_index=0,
                    face_index=9,
                    character_id=person_id,
                    bbox=[0, 0, 4, 4],
                ),
            ]
        )
        session.commit()

    def unseed(session):
        session.exec(delete(Tag).where(Tag.tag == penalised))
        session.exec(delete(Face).where(Face.face_index == 9))
        session.commit()

    server.vault.db.run_task(seed)
    try:
        with _sqlite_variable_ceiling(server):
            r = client.post(f"{API_PREFIX}/pictures/thumbnails", json={"ids": pool_ids})
    finally:
        server.vault.db.run_task(unseed)
    assert r.status_code == 200, r.text
    body = r.json()
    assert sorted(int(pid) for pid in body) == pool_ids
    assert body[str(last)]["penalised_tags"] == [penalised]
    assert person_id in [face["character_id"] for face in body[str(last)]["faces"]]


def test_a_named_restore_past_the_ceiling_restores_every_picture(env):
    """POST /pictures/scrapheap/restore brings back a named selection of OVER
    scrapheaped pictures, the last one included."""
    server, owner, pool_ids, _set_id, _person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )

    def set_binned(session, binned):
        session.exec(
            update(Picture).where(in_json(Picture.id, pool_ids)).values(deleted=binned)
        )
        session.commit()

    def live_ids(session):
        return sorted(
            int(pid)
            for pid in session.exec(
                select(Picture.id).where(
                    in_json(Picture.id, pool_ids), Picture.deleted.is_(False)
                )
            ).all()
        )

    server.vault.db.run_task(set_binned, True)
    try:
        with _sqlite_variable_ceiling(server):
            r = client.post(
                f"{API_PREFIX}/pictures/scrapheap/restore",
                json={"picture_ids": pool_ids},
            )
        assert r.status_code == 200, r.text
        assert r.json()["restored_count"] == OVER
        assert server.vault.db.run_task(live_ids) == pool_ids
    finally:
        server.vault.db.run_task(set_binned, False)


def _finished_export(client, task_id):
    """Poll an export task until it completes or fails."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        r = client.get(
            f"{API_PREFIX}/pictures/export/status", params={"task_id": task_id}
        )
        assert r.status_code == 200, r.text
        if r.json()["status"] in {"completed", "failed"}:
            return r.json()
        time.sleep(0.1)
    raise AssertionError(f"export {task_id} did not finish")


def test_an_export_past_the_ceiling_reads_every_picture(env):
    """A selection, a set view and a set's or a person's training pictures of
    OVER pictures are read whole, with their boxes or their faces.

    A full export's total is the number of pictures it read. The pool's files
    do not exist, so a face export's total and the training counts, which
    skip a missing file, are 0 once the reads succeed.
    """
    server, owner, pool_ids, set_id, _person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )

    def seed(session):
        person = Character(name="idlist-training")
        session.add(person)
        session.flush()
        session.add_all(
            Face(
                picture_id=pid,
                frame_index=0,
                face_index=8,
                character_id=person.id,
                bbox=[0, 0, 4, 4],
            )
            for pid in pool_ids
        )
        session.commit()
        return int(person.id)

    def unseed(session, person_id):
        session.exec(delete(Face).where(Face.character_id == person_id))
        session.exec(delete(Character).where(Character.id == person_id))
        session.commit()

    person_id = server.vault.db.run_task(seed)
    try:
        with _sqlite_variable_ceiling(server):
            view = {"set_id": set_id, "caption_mode": "none"}
            started = [
                client.post(
                    f"{API_PREFIX}/pictures/export",
                    json={
                        "picture_ids": pool_ids,
                        "caption_mode": "none",
                        "bbox_mode": "coco-json",
                    },
                ),
                client.get(f"{API_PREFIX}/pictures/export", params=view),
                client.get(
                    f"{API_PREFIX}/pictures/export",
                    params={**view, "export_type": "face"},
                ),
            ]
            assert [r.status_code for r in started] == [200] * 3, [
                r.text for r in started
            ]
            exports = [_finished_export(client, r.json()["task_id"]) for r in started]
            training = [
                ExportUtils.count_training_pictures(server, set_id=set_id),
                ExportUtils.count_training_pictures(server, character_id=person_id),
            ]
    finally:
        server.vault.db.run_task(unseed, person_id)
    assert [(e["status"], e["total"]) for e in exports] == [
        ("completed", OVER),
        ("completed", OVER),
        ("completed", 0),
    ], exports
    assert training == [0, 0]


def test_the_train_dialog_previews_a_person_past_the_ceiling(env):
    """GET /training/dataset for a person on OVER pictures counts them all, and
    the face of somebody else on the last one.

    Only a picture whose file exists is read, so the pool points at one real
    file for the length of the test.
    """
    server, owner, pool_ids, _set_id, other_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )
    last = pool_ids[-1]
    rel = "idlist-train.png"
    Image.new("RGB", (64, 64)).save(os.path.join(server.vault.image_root, rel))

    def seed(session):
        old = dict(
            session.exec(
                select(Picture.id, Picture.file_path).where(
                    in_json(Picture.id, pool_ids)
                )
            ).all()
        )
        session.exec(
            update(Picture).where(in_json(Picture.id, pool_ids)).values(file_path=rel)
        )
        person = Character(name="idlist-train-person")
        session.add(person)
        session.flush()
        session.add_all(
            Face(
                picture_id=pid,
                frame_index=0,
                face_index=10,
                character_id=person.id,
                bbox=[0, 0, 4, 4],
            )
            for pid in pool_ids
        )
        session.add(
            Face(
                picture_id=last,
                frame_index=0,
                face_index=11,
                character_id=other_id,
                bbox=[4, 4, 8, 8],
            )
        )
        session.commit()
        return int(person.id), old

    def unseed(session):
        session.exec(delete(Face).where(Face.face_index.in_((10, 11))))
        session.exec(delete(Character).where(Character.id == person_id))
        for pid, path in old.items():
            session.exec(
                update(Picture).where(Picture.id == pid).values(file_path=path)
            )
        session.commit()

    person_id, old = server.vault.db.run_task(seed)
    try:
        with _sqlite_variable_ceiling(server):
            r = client.get(
                f"{API_PREFIX}/training/dataset", params={"character_id": person_id}
            )
    finally:
        server.vault.db.run_task(unseed)
    assert r.status_code == 200, r.text
    assert (r.json()["count"], r.json()["other_people"]) == (OVER, 1)


def test_a_set_past_the_ceiling_sorts_by_likeness(env):
    """The set view's likeness sort reads its OVER members' faces and pictures.

    Each picture has a face of the person and an unassigned one, so the
    person's sort and the unassigned sort each read every member.
    """
    server, owner, pool_ids, set_id, _person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )

    def seed(session):
        person = Character(name="idlist-set-likeness")
        session.add(person)
        session.flush()
        for n, pid in enumerate(pool_ids):
            for face_index, character_id in ((8, person.id), (9, None)):
                session.add(
                    Face(
                        picture_id=pid,
                        frame_index=0,
                        face_index=face_index,
                        character_id=character_id,
                        bbox=[0, 0, 4, 4],
                        features=np.full(8, 1.0 + n, np.float32).tobytes(),
                    )
                )
        session.commit()
        return int(person.id)

    def unseed(session, person_id):
        session.exec(delete(Face).where(Face.character_id == person_id))
        session.exec(delete(Face).where(Face.face_index == 9))
        session.exec(delete(Character).where(Character.id == person_id))
        session.commit()

    person_id = server.vault.db.run_task(seed)
    view = {"sort": "CHARACTER_LIKENESS", "reference_character_id": person_id}
    try:
        with _sqlite_variable_ceiling(server):
            answers = {
                who: client.get(
                    f"{API_PREFIX}/picture_sets/{set_id}",
                    params={**view, "character_id": who},
                )
                for who in (person_id, "UNASSIGNED")
            }
    finally:
        server.vault.db.run_task(unseed, person_id)
    assert {who: r.status_code for who, r in answers.items()} == {
        person_id: 200,
        "UNASSIGNED": 200,
    }, {who: r.text for who, r in answers.items()}
    assert sorted(pic["id"] for pic in answers[person_id].json()["pictures"]) == (
        pool_ids
    )
    # The unassigned sort leaves out pictures in any set, as every member is.
    assert answers["UNASSIGNED"].json()["pictures"] == []


def test_a_person_past_the_ceiling_counts_and_pages_by_likeness(env):
    """A person on OVER pictures counts, pages and lists by likeness.

    The person's pictures are the sort's candidates, which the count, the
    page and the stack collapse each read; an unpaged listing reads every
    ranked row back.
    """
    server, owner, pool_ids, _set_id, _person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )

    def seed(session):
        person = Character(name="idlist-likeness")
        session.add(person)
        session.flush()
        for n, pid in enumerate(pool_ids):
            session.add(
                Face(
                    picture_id=pid,
                    frame_index=0,
                    face_index=6,
                    character_id=person.id,
                    bbox=[0, 0, 4, 4],
                    features=np.full(8, 1.0 + n, np.float32).tobytes(),
                )
            )
        session.commit()
        return int(person.id)

    def unseed(session, person_id):
        session.exec(delete(Face).where(Face.character_id == person_id))
        session.exec(delete(Character).where(Character.id == person_id))
        session.commit()

    person_id = server.vault.db.run_task(seed)
    view = {
        "character_id": person_id,
        "sort": "CHARACTER_LIKENESS",
        "reference_character_id": person_id,
    }
    try:
        with _sqlite_variable_ceiling(server):
            count = client.get(
                f"{API_PREFIX}/pictures/count",
                params={**view, "stack_leaders_only": "true"},
            )
            page = client.get(
                f"{API_PREFIX}/pictures", params={**view, "limit": 10, "fields": "grid"}
            )
            unpaged = client.get(f"{API_PREFIX}/pictures", params=view)
    finally:
        server.vault.db.run_task(unseed, person_id)
    assert (count.status_code, page.status_code) == (200, 200), (count.text, page.text)
    assert count.json()["count"] == OVER
    assert len(page.json()) == 10
    assert {pic["id"] for pic in page.json()} <= set(pool_ids)
    assert unpaged.status_code == 200, unpaged.text
    assert sorted(pic["id"] for pic in unpaged.json()) == pool_ids


def test_likeness_groups_past_the_ceiling_read_every_member(env):
    """OVER pictures in likeness pairs are grouped, filtered and read whole.

    Narrowed to a person on every picture and to the pool's tag, the groups
    list every picture. With each picture at the head of a stack of its own,
    the stacks' members are read and every group, being stacked already, is
    left out.
    """
    server, owner, pool_ids, _set_id, _person_id = env
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )

    def seed(session):
        person = Character(name="idlist-likeness-groups")
        session.add(person)
        session.flush()
        for n, pid in enumerate(pool_ids):
            session.add(
                Face(
                    picture_id=pid,
                    frame_index=0,
                    face_index=10,
                    character_id=person.id,
                    bbox=[0, 0, 4, 4],
                )
            )
            if n % 2:
                session.add(
                    PictureLikeness(
                        picture_id_a=pool_ids[n - 1],
                        picture_id_b=pid,
                        likeness=0.9,
                        metric="idlist",
                    )
                )
        session.commit()
        return int(person.id)

    def unseed(session, person_id):
        session.exec(delete(PictureLikeness))
        session.exec(delete(Face).where(Face.character_id == person_id))
        session.exec(delete(Character).where(Character.id == person_id))
        session.commit()

    person_id = server.vault.db.run_task(seed)
    groups = f"{API_PREFIX}/pictures/likeness-groups"
    try:
        with _sqlite_variable_ceiling(server):
            narrowed = client.get(
                groups,
                params={"threshold": 0.5, "character_id": person_id, "tag": POOL_TAG},
            )
        server.vault.db.run_task(_stack_each, pool_ids)
        with _sqlite_variable_ceiling(server):
            stacked = client.get(groups, params={"threshold": 0.5})
    finally:
        server.vault.db.run_task(_unstack)
        server.vault.db.run_task(unseed, person_id)
    assert (narrowed.status_code, stacked.status_code) == (200, 200), (
        narrowed.text,
        stacked.text,
    )
    assert sorted(pic["id"] for pic in narrowed.json()) == pool_ids
    assert stacked.json() == []


def test_a_people_filter_past_the_ceiling_reads_every_person(env, monkeypatch):
    """``GET /pictures/search?character_ids=..`` finds the last person's picture."""
    server, owner, pool_ids, _set_id, person_id = env

    def assign(session):
        face = Face(
            picture_id=pool_ids[-1],
            frame_index=0,
            face_index=2,
            character_id=person_id,
            bbox=[0, 0, 8, 8],
        )
        session.add(face)
        session.commit()

    server.vault.db.run_task(assign)
    candidates = []
    real_semantic_search = Picture.semantic_search

    def spy(cls, session, *args, **kwargs):
        candidates.append(sorted(kwargs["candidate_ids"]))
        return real_semantic_search(session, *args, **kwargs)

    monkeypatch.setattr(
        server.vault, "generate_text_embedding", lambda _q: np.ones(384, np.float32)
    )
    monkeypatch.setattr(
        server.vault, "generate_clip_text_embedding", lambda _q: np.ones(8, np.float32)
    )
    monkeypatch.setattr(Picture, "semantic_search", classmethod(spy))
    people = [person_id + 1 + n for n in range(OVER - 1)] + [person_id]
    with _sqlite_variable_ceiling(server):
        r = owner.get(
            f"{API_PREFIX}/pictures/search",
            params={"query": POOL_TAG, "character_ids": people},
        )
    assert r.status_code == 200, r.text
    assert candidates == [[pool_ids[-1]]]


def test_a_people_filter_past_the_ceiling_lists_every_persons_pictures(env):
    """``GET /pictures?character_ids=..`` naming OVER people lists the last one's."""
    server, owner, pool_ids, _set_id, person_id = env

    def assign(session):
        face = Face(
            picture_id=pool_ids[-1],
            frame_index=0,
            face_index=5,
            character_id=person_id,
            bbox=[0, 0, 8, 8],
        )
        session.add(face)
        session.commit()

    server.vault.db.run_task(assign)
    people = [person_id + OVER + n for n in range(OVER - 1)] + [person_id]
    with _sqlite_variable_ceiling(server):
        r = owner.get(
            f"{API_PREFIX}/pictures", params={"character_ids": people, "fields": "grid"}
        )
    assert r.status_code == 200, r.text
    assert [pic["id"] for pic in r.json()] == [pool_ids[-1]]


def test_a_person_past_the_ceiling_is_narrowed_to_a_project_whole(env):
    """A person on OVER pictures, half of them in a project, splits by project."""
    server, owner, pool_ids, _set_id, _person_id = env
    half = OVER // 2

    def seed(session):
        person = Character(name="idlist-everywhere")
        project = Project(name="idlist-half")
        session.add_all([person, project])
        session.flush()
        for pid in pool_ids:
            session.add(
                Face(
                    picture_id=pid,
                    frame_index=0,
                    face_index=3,
                    character_id=person.id,
                    bbox=[0, 0, 4, 4],
                )
            )
        for pid in pool_ids[:half]:
            session.add(PictureProjectMember(project_id=project.id, picture_id=pid))
        session.commit()
        return int(person.id), int(project.id)

    person_id, project_id = server.vault.db.run_task(seed)
    client = TestClient(
        server.api, raise_server_exceptions=False, cookies=owner.cookies
    )
    queries = [
        (param, project)
        for param in ("character_id", "character_ids")
        for project in ("UNASSIGNED", project_id)
    ]
    with _sqlite_variable_ceiling(server):
        answers = {
            (param, project): client.get(
                f"{API_PREFIX}/pictures",
                params={param: person_id, "project_id": project, "fields": "grid"},
            )
            for param, project in queries
        }
    assert {key: r.status_code for key, r in answers.items()} == dict.fromkeys(
        queries, 200
    )
    by_project = {"UNASSIGNED": pool_ids[half:], project_id: pool_ids[:half]}
    assert {
        key: sorted(pic["id"] for pic in r.json()) for key, r in answers.items()
    } == {key: by_project[key[1]] for key in queries}


def test_a_project_list_past_the_ceiling_is_checked_whole(env):
    """A character joined to OVER projects in one PATCH checks they all exist."""
    server, owner, _pool_ids, _set_id, person_id = env

    def seed(session):
        projects = [Project(name=f"idlist-project-{n}") for n in range(OVER)]
        session.add_all(projects)
        session.commit()
        return sorted(int(p.id) for p in projects)

    project_ids = server.vault.db.run_task(seed)
    with _sqlite_variable_ceiling(server):
        r = owner.patch(
            f"{API_PREFIX}/characters/{person_id}", json={"project_ids": project_ids}
        )
    assert r.status_code == 200, r.text
