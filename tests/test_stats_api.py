"""Tests for the GET /pictures/stats endpoint."""

import gc
import itertools
import json
import os
import re
import tempfile
import threading
import time
from collections import Counter

from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlmodel import delete, select

import pixlstash.routes.pictures as pictures_module  # noqa: F401  (kept for backward compat with other tests)
from pixlstash.utils.service import picture_stats as picture_stats_module
from pixlstash.utils.service.picture_stats import (
    STATS_TTL,
    clear_stats_cache,
    get_cached_picture_stats,
)
from pixlstash.db_models import Face, Picture, Tag
from pixlstash.db_models.tag import make_tag_sentinel
from pixlstash.server import Server
from pixlstash.utils.image_processing.image_utils import ImageUtils
from tests.utils import quiesce_background_work, upload_pictures_and_wait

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
    results = result.get("results") or []
    assert results, "No pictures imported"
    return results[0]["picture_id"]


def test_stats_basic_counts():
    """Total, tagged, untagged counts are accurate and response shape is correct."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        pic_id1 = _upload_picture(client, "Bad1.png")
        _upload_picture(client, "Bad2.png")

        # Tag one picture only.
        resp = client.post(f"/pictures/{pic_id1}/tags", json={"tag": "solo_tag"})
        assert resp.status_code == 200

        clear_stats_cache()
        resp = client.get("/pictures/stats")
        assert resp.status_code == 200
        data = resp.json()

        assert data["total"] == 2
        assert data["tagged"] == 1
        assert data["untagged"] == 1
        assert data["total_tags"] == 1
        assert isinstance(data["avg_tags_per_image"], float)
        assert isinstance(data["top_tags"], list)
        assert any(t["tag"] == "solo_tag" for t in data["top_tags"])
        # By default these expensive sections are empty.
        assert data["top_cooccurrences"] == []
        assert data["confidence_histogram"] == []
        assert data["score_distribution"] == []
        assert data["smart_score_distribution"] == []
        assert data["resolution_distribution"] == []
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_tagged_average_and_total_come_from_one_pass_over_the_tags():
    """The three per-picture tag aggregates share one grouped read.

    Each grouped read scans every tag row of the scope, millions on a real
    library, so a second or third one costs seconds per stats read.
    """
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        two_tags = _upload_picture(client, "Bad1.png")
        one_tag = _upload_picture(client, "Bad2.png")
        _upload_picture(client, "Changed1.png")
        for pid, tag in ((two_tags, "a_tag"), (two_tags, "b_tag"), (one_tag, "a_tag")):
            resp = client.post(f"/pictures/{pid}/tags", json={"tag": tag})
            assert resp.status_code == 200, resp.text

        grouped = []

        def watch(_conn, _cursor, statement, _params, _context, _many):
            collapsed = " ".join(statement.split()).lower()
            if (
                "group by tag.picture_id" in collapsed
                or "distinct tag.picture_id" in collapsed
            ):
                grouped.append(collapsed)

        engine = server.vault.db._engine
        clear_stats_cache()
        event.listen(engine, "before_cursor_execute", watch)
        try:
            data = client.get("/pictures/stats").json()
        finally:
            event.remove(engine, "before_cursor_execute", watch)

        assert (data["tagged"], data["avg_tags_per_image"], data["total_tags"]) == (
            2,
            1.5,
            3,
        )
        assert len(grouped) == 1, grouped
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_untagged_breakdown_says_why_and_each_part_filters_the_grid():
    """Details splits the untagged count by why, and the grid lists each part.

    Waiting for the tagger (a sentinel it will act on), couldn't be read
    (suppressed by the unprocessable registry) and no tags apply (neither).
    """
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        tagged = _upload_picture(client, "Bad1.png")
        waiting = _upload_picture(client, "Bad2.png")
        unreadable = _upload_picture(client, "Changed1.png")
        no_tags = _upload_picture(client, "Reference1.png")
        assert (
            client.post(f"/pictures/{tagged}/tags", json={"tag": "a_tag"}).status_code
            == 200
        )
        db = server.vault.db

        def seed(session):
            session.exec(delete(Tag).where(Tag.picture_id.in_([tagged, no_tags])))
            session.add(Tag(picture_id=tagged, tag="a_tag"))
            for pid in (waiting, unreadable):
                if not session.exec(select(Tag).where(Tag.picture_id == pid)).all():
                    session.add(Tag(picture_id=pid, tag=make_tag_sentinel()))
            session.commit()
            return session.get(Picture, unreadable).file_path

        unreadable_path = db.run_task(seed)
        unreadable_file = ImageUtils.resolve_picture_path(
            db.image_root, unreadable_path
        )
        # The registry marks only bytes that do not decode.
        with open(unreadable_file, "wb") as handle:
            handle.write(b"test-not-a-png")
        assert db.unprocessable_images.mark_unprocessable(
            unreadable, unreadable_file, reason="test-corrupt fixture"
        )

        clear_stats_cache()
        data = client.get("/pictures/stats").json()
        assert data["untagged"] == 3
        assert data["untagged_breakdown"] == {
            "pending": 1,
            "unprocessable": 1,
            "none": 1,
        }

        expected = {"pending": waiting, "unprocessable": unreadable, "none": no_tags}
        for state, pid in expected.items():
            resp = client.get("/pictures", params={"tag_state": state})
            assert resp.status_code == 200, resp.text
            assert [row["id"] for row in resp.json()] == [pid], state
            clear_stats_cache()
            data = client.get("/pictures/stats", params={"tag_state": state}).json()
            assert data["total"] == 1, state

        assert client.get("/pictures", params={"tag_state": "x"}).status_code == 422
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_reads_its_scope_without_building_a_picture_per_row():
    """The listing behind the stats scope reads ids, not Picture entities.

    The scope can be the whole library, where one ORM entity per row costs
    seconds. "No character" is listed by its own finder, so it is read too.
    """
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        _upload_picture(client, "Bad1.png")
        _upload_picture(client, "Bad2.png")
        quiesce_background_work(server)
        loaded = []

        def count(target, _context):
            # The writer can still be landing the import's face rows, which
            # load their Picture; the stats read runs on the request thread.
            if threading.current_thread() is not server.vault.db._task_worker:
                loaded.append(target.id)

        event.listen(Picture, "load", count)
        try:
            for params in ({}, {"character_id": "UNASSIGNED"}):
                clear_stats_cache()
                resp = client.get("/pictures/stats", params=params)
                assert resp.status_code == 200, resp.text
                assert resp.json()["total"] == 2, params
        finally:
            event.remove(Picture, "load", count)

        assert loaded == []
        # The listing's leftover query parameters reach the finder as keywords.
        resp = client.get("/pictures", params={"ids_only": "true"})
        assert resp.status_code == 200, resp.text
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_tag_filter_reduces_total():
    """Passing tag= restricts the picture population used for counting."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        pic_id1 = _upload_picture(client, "Bad1.png")
        _upload_picture(client, "Bad2.png")

        client.post(f"/pictures/{pic_id1}/tags", json={"tag": "rare_filter_tag"})

        clear_stats_cache()
        resp = client.get("/pictures/stats?tag=rare_filter_tag")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1

        clear_stats_cache()
        resp = client.get("/pictures/stats?tag=nonexistent_tag_xyz")
        assert resp.status_code == 200
        assert resp.json()["total"] == 0
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_score_filter():
    """min_score/max_score params restrict the picture population."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        pic_id1 = _upload_picture(client, "Bad1.png")
        pic_id2 = _upload_picture(client, "Bad2.png")

        client.patch(f"/pictures/{pic_id1}", json={"score": 5})
        client.patch(f"/pictures/{pic_id2}", json={"score": 2})

        clear_stats_cache()
        resp = client.get("/pictures/stats?min_score=4")
        assert resp.status_code == 200
        assert resp.json()["total"] == 1

        clear_stats_cache()
        resp = client.get("/pictures/stats?max_score=3")
        assert resp.status_code == 200
        assert resp.json()["total"] == 1

        clear_stats_cache()
        resp = client.get("/pictures/stats?min_score=1&max_score=5")
        assert resp.status_code == 200
        assert resp.json()["total"] == 2
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_include_picture():
    """include=picture returns score_distribution, smart_score_distribution, resolution_distribution."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        pic_id = _upload_picture(client, "Bad1.png")
        client.patch(f"/pictures/{pic_id}", json={"score": 3})

        clear_stats_cache()
        resp = client.get("/pictures/stats?include=picture")
        assert resp.status_code == 200
        data = resp.json()

        score_dist = data["score_distribution"]
        assert isinstance(score_dist, list)
        labels = [entry["label"] for entry in score_dist]
        assert "3" in labels
        entry_3 = next(e for e in score_dist if e["label"] == "3")
        assert entry_3["count"] == 1

        assert isinstance(data["smart_score_distribution"], list)
        assert len(data["smart_score_distribution"]) > 0
        assert isinstance(data["resolution_distribution"], list)
        assert len(data["resolution_distribution"]) > 0
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_unscored_histogram_bucket_matches_what_the_unscored_filter_returns():
    """The Unscored bar and ``unscored=1`` must agree, score 0 included.

    Clicking the current star again writes a literal 0 via ``POST
    /pictures/apply-scores``, and nothing normalises it back to NULL. The
    histogram used to read only the NULL group, so a score-0 picture fell into no
    bucket at all: the bars did not sum to the library and the sidebar count
    disagreed with the grid on the very first click.
    """
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        cleared = _upload_picture(client, "Bad1.png")
        never = _upload_picture(client, "Bad2.png")
        rated = _upload_picture(client, "Changed1.png")

        resp = client.post(
            "/pictures/apply-scores",
            json={"scores": {str(cleared): 0, str(rated): 4}, "only_unscored": False},
        )
        assert resp.status_code == 200

        clear_stats_cache()
        data = client.get("/pictures/stats?include=picture").json()
        score_dist = {e["label"]: e["count"] for e in data["score_distribution"]}
        assert score_dist["Unscored"] == 2, "score 0 belongs in Unscored with NULL"
        assert score_dist["4"] == 1
        assert sum(score_dist.values()) == data["total"], (
            "every picture lands in exactly one bar"
        )

        resp = client.get("/pictures?unscored=1&limit=100")
        assert resp.status_code == 200
        returned = {p["id"] for p in resp.json()}
        assert returned == {cleared, never}, "both NULL and 0, and nothing rated"
        assert len(returned) == score_dist["Unscored"]

        # The over-blocking direction: the rated picture is still reachable, and
        # an unfiltered listing is unaffected.
        resp = client.get("/pictures?min_score=1&limit=100")
        assert {p["id"] for p in resp.json()} == {rated}
        resp = client.get("/pictures?limit=100")
        assert {p["id"] for p in resp.json()} == {cleared, never, rated}

        # The param reaches the stats population too, so the sidebar totals track
        # the grid rather than the whole library.
        clear_stats_cache()
        assert client.get("/pictures/stats?unscored=1").json()["total"] == 2
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_include_cooc():
    """include=cooc returns top_cooccurrences when two tags share a picture."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        pic_id = _upload_picture(client, "Bad1.png")
        client.post(f"/pictures/{pic_id}/tags", json={"tag": "cooc_a"})
        client.post(f"/pictures/{pic_id}/tags", json={"tag": "cooc_b"})

        clear_stats_cache()
        resp = client.get("/pictures/stats?include=cooc")
        assert resp.status_code == 200
        data = resp.json()

        cooc = data["top_cooccurrences"]
        assert isinstance(cooc, list)
        assert len(cooc) > 0
        pair = cooc[0]
        assert set(pair["tags"]) == {"cooc_a", "cooc_b"}
        assert pair["count"] == 1
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def _top_pairs_counted_one_by_one(tags_by_picture, keep=lambda a, b: True):
    """The ten most frequent tag pairs, ties by name: the response's order."""
    counts = Counter(
        pair
        for tags in tags_by_picture.values()
        for pair in itertools.combinations(sorted(tags), 2)
        if keep(*pair)
    )
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [{"tags": list(pair), "count": n} for pair, n in ranked[:10]]


def test_top_cooccurrences_match_a_pair_by_pair_count_without_pairing_every_tag():
    """The top pairs equal a pair-by-pair count, and no read pairs every tag row.

    Pairing every tag row of a library's pictures took about 35 s. s00-s15 are
    the most frequent tags, each on its own three of the six pictures, so they
    pair at most twice; a_x and a_y are rarer but their pair ranks first.
    """
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        pictures = [
            _upload_picture(client, name)
            for name in (
                "Bad1.png",
                "Bad2.png",
                "Changed1.png",
                "Reference1.png",
                "TaggerTest.png",
                "TaggerTest2.png",
            )
        ]
        quiesce_background_work(server)
        tags = {pid: set() for pid in pictures}
        trios = itertools.combinations(pictures, 3)
        for n, trio in enumerate(itertools.islice(trios, 16)):
            for pid in trio:
                tags[pid].add(f"s{n:02d}")
        for pid in pictures[:2]:
            tags[pid] |= {"a_x", "a_y"}
        # More tags on one picture than a 64-bit integer has bits.
        tags[pictures[5]] |= {f"m{n:02d}" for n in range(64)}

        def replace(session):
            session.exec(delete(Tag).where(Tag.picture_id.in_(pictures)))
            session.add_all(
                Tag(picture_id=pid, tag=tag) for pid in pictures for tag in tags[pid]
            )
            session.commit()

        server.vault.db.run_task(replace)

        engine = server.vault.db._engine

        def read(query=""):
            """The top pairs of one stats read, and its statements pairing tag rows."""
            paired = []

            def watch(_conn, _cursor, statement, _params, _context, _many):
                if re.search(r"\w+\.tag < \w+\.tag", statement):
                    paired.append(statement)

            clear_stats_cache()
            event.listen(engine, "before_cursor_execute", watch)
            try:
                data = client.get(f"/pictures/stats?include=cooc{query}").json()
            finally:
                event.remove(engine, "before_cursor_execute", watch)
            return data["top_cooccurrences"], paired

        top, paired = read()
        assert top == _top_pairs_counted_one_by_one(tags)
        assert paired == []

        # m00's picture alone: every pair counts once, so every tag can rank.
        top, _ = read("&tag=m00")
        assert top == _top_pairs_counted_one_by_one({pictures[5]: tags[pictures[5]]})

        def penalise(*names):
            resp = client.patch(
                "/users/me/config", json={"smart_score_penalised_tags": list(names)}
            )
            assert resp.status_code == 200, resp.text

        penalise("a_y", "s05")
        for mode, keep in (
            ("1", lambda a, b: {a, b} & {"a_y", "s05"}),
            ("both", lambda a, b: {a, b} <= {"a_y", "s05"}),
        ):
            top, _ = read(f"&only_penalised={mode}")
            assert top == _top_pairs_counted_one_by_one(tags, keep), mode

        # Only a_x's two pictures can hold a pair with a_x; m00-m63 are not on them.
        penalise("a_x")
        top, paired = read("&only_penalised=1")
        assert top == _top_pairs_counted_one_by_one(tags, lambda a, b: "a_x" in (a, b))
        assert paired == []
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_include_conf():
    """include=conf returns non-empty confidence_histogram and regular_tags."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        pic_id = _upload_picture(client, "Bad1.png")
        client.post(f"/pictures/{pic_id}/tags", json={"tag": "conf_tag"})

        clear_stats_cache()
        resp = client.get("/pictures/stats?include=conf")
        assert resp.status_code == 200
        data = resp.json()

        assert isinstance(data["confidence_histogram"], list)
        assert isinstance(data["regular_tags"], list)
        assert "conf_tag" in data["regular_tags"]
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_cache_expires_after_ttl(monkeypatch):
    """After the TTL elapses the result is recomputed from the database."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        _upload_picture(client, "Bad1.png")

        clear_stats_cache()
        resp1 = client.get("/pictures/stats")
        assert resp1.status_code == 200
        assert resp1.json()["total"] == 1

        # Expire the cache entry by back-dating its timestamp.
        expired_ts = time.monotonic() - (STATS_TTL + 1)
        for key in list(picture_stats_module._stats_cache.keys()):
            _, data = picture_stats_module._stats_cache[key]
            picture_stats_module._stats_cache[key] = (expired_ts, data)

        _upload_picture(client, "Bad2.png")

        resp2 = client.get("/pictures/stats")
        assert resp2.status_code == 200
        assert resp2.json()["total"] == 2, (
            "Stats should be recomputed after TTL expires"
        )
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_cache_holds_at_most_its_cap_dropping_the_oldest(monkeypatch):
    """Distinct query params cannot grow the cache past its cap."""
    computed = []

    def compute(vault, params):
        computed.append(params)
        return {"for": params}

    monkeypatch.setattr(picture_stats_module, "compute_picture_stats", compute)
    monkeypatch.setattr(picture_stats_module, "STATS_CACHE_MAX_ENTRIES", 2)
    clear_stats_cache()
    try:
        for key in ("a", "b", "c", "c", "a"):
            assert get_cached_picture_stats(None, key, key) == {"for": key}
        # "c" came from the cache; "a", the oldest of three, had been dropped.
        assert computed == ["a", "b", "c", "a"]
    finally:
        clear_stats_cache()


def _read_stats_at_once(count):
    """``count`` threads asking for one cache key together; returns what each got."""
    got = []

    def read():
        try:
            got.append(get_cached_picture_stats(None, "same", "same"))
        except RuntimeError as exc:
            got.append(exc)

    threads = [threading.Thread(target=read) for _ in range(count)]
    for thread in threads:
        thread.start()
    return threads, got


def test_identical_concurrent_stats_reads_compute_once(monkeypatch):
    """Requests for one key while it is computed wait and share its result."""
    release = threading.Event()
    computed = []

    def compute(vault, params):
        computed.append(params)
        release.wait(10)
        return {"call": len(computed)}

    monkeypatch.setattr(picture_stats_module, "compute_picture_stats", compute)
    clear_stats_cache()
    try:
        threads, got = _read_stats_at_once(4)
        time.sleep(0.3)  # every thread reaches the cache before the first ends
        release.set()
        for thread in threads:
            thread.join(10)
        assert computed == ["same"]
        assert got == [{"call": 1}] * 4
    finally:
        clear_stats_cache()


def test_a_failed_stats_read_reaches_every_waiter_and_is_not_cached(monkeypatch):
    """The computation's exception is raised in each request that shared it."""
    release = threading.Event()
    computed = []

    def compute(vault, params):
        computed.append(params)
        if len(computed) > 1:
            return {"call": len(computed)}
        release.wait(10)
        raise RuntimeError("read failed")

    monkeypatch.setattr(picture_stats_module, "compute_picture_stats", compute)
    clear_stats_cache()
    try:
        threads, got = _read_stats_at_once(4)
        time.sleep(0.3)
        release.set()
        for thread in threads:
            thread.join(10)
        assert len(computed) == 1
        assert len(got) == 4 and all(isinstance(e, RuntimeError) for e in got), got
        # The failure was not kept: the next request computes.
        assert get_cached_picture_stats(None, "same", "same") == {"call": 2}
    finally:
        clear_stats_cache()


def test_a_stats_read_after_a_clear_does_not_share_one_begun_before(monkeypatch):
    """A clear (a tag change, a library switch) ends sharing with older reads."""
    started = threading.Event()
    release = threading.Event()
    computed = []

    def compute(vault, params):
        computed.append(params)
        if len(computed) > 1:
            return {"data": "after"}
        started.set()
        release.wait(10)
        return {"data": "before"}

    monkeypatch.setattr(picture_stats_module, "compute_picture_stats", compute)
    clear_stats_cache()
    try:
        threads, got = _read_stats_at_once(1)
        assert started.wait(10)
        clear_stats_cache()
        assert get_cached_picture_stats(None, "same", "same") == {"data": "after"}
        release.set()
        threads[0].join(10)
        assert got == [{"data": "before"}]
        # The older read finished last but did not replace the newer result.
        assert get_cached_picture_stats(None, "same", "same") == {"data": "after"}
        assert len(computed) == 2
    finally:
        clear_stats_cache()


def test_trivial_reads_answer_while_many_stats_reads_are_in_flight(monkeypatch):
    """Stats reads at once take neither the connections nor the worker threads
    a trivial read needs."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    release = threading.Event()
    holding = []
    count_basics = picture_stats_module._compute_basic_counts

    def held(session, pic_subq, params):
        holding.append(params)
        release.wait(120)
        return count_basics(session, pic_subq, params)

    threads = []
    answers = []
    try:
        _upload_picture(client, "Bad1.png")
        quiesce_background_work(server)
        monkeypatch.setattr(picture_stats_module, "_compute_basic_counts", held)
        # Inside ``with`` every request shares one event loop and its 40 worker
        # threads, as under uvicorn; outside it each request gets a loop of its own.
        with client:
            try:
                for i in range(45):
                    threads.append(
                        threading.Thread(
                            target=client.get, args=(f"/pictures/stats?_r={i}",)
                        )
                    )
                    threads[-1].start()
                deadline = time.monotonic() + 10
                while len(holding) < 2 and time.monotonic() < deadline:
                    time.sleep(0.05)
                # Time for the other reads to queue behind the first two.
                time.sleep(1)

                probe = threading.Thread(
                    target=lambda: answers.append(
                        client.get("/pictures/count").status_code
                    )
                )
                threads.append(probe)
                probe.start()
                probe.join(5)
                assert answers == [200], len(holding)
            finally:
                release.set()
                for thread in threads:
                    thread.join(120)
    finally:
        release.set()
        clear_stats_cache()
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_scrapheap_view_reads_deleted_only():
    """``only_deleted=true`` (what the Scrapheap panel sends) counts the heap."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        live = _upload_picture(client, "Bad1.png")
        gone = _upload_picture(client, "Bad2.png")
        assert (
            client.post(f"/pictures/{live}/tags", json={"tag": "live_tag"}).status_code
            == 200
        )
        assert (
            client.post(f"/pictures/{gone}/tags", json={"tag": "gone_tag"}).status_code
            == 200
        )
        assert client.delete(f"/pictures/{gone}").status_code == 200

        for params in ({"only_deleted": "true"}, {"character_id": "SCRAPHEAP"}):
            clear_stats_cache()
            data = client.get("/pictures/stats", params=params).json()
            assert data["total"] == 1, params
            assert data["tagged"] == 1, params
            assert [t["tag"] for t in data["top_tags"]] == ["gone_tag"], params

        # The live view is untouched: the heap picture is not in it.
        clear_stats_cache()
        data = client.get("/pictures/stats").json()
        assert data["total"] == 1
        assert [t["tag"] for t in data["top_tags"]] == ["live_tag"]
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_empty_scrapheap_is_zero():
    """An empty heap reports zero, not the live library."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        _upload_picture(client, "Bad1.png")

        clear_stats_cache()
        data = client.get("/pictures/stats", params={"only_deleted": "true"}).json()
        assert data["total"] == 0
        assert data["tagged"] == 0
        assert data["untagged"] == 0
        assert data["top_tags"] == []

        clear_stats_cache()
        assert client.get("/pictures/stats").json()["total"] == 1
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()


def test_stats_count_what_the_grid_lists_under_each_filter():
    """Every filter the grid sends narrows the stats as it narrows the grid."""
    temp_dir, client, server = _setup()
    clear_stats_cache()
    try:
        first = _upload_picture(client, "Bad1.png")
        second = _upload_picture(client, "Bad2.png")
        assert (
            client.post(f"/pictures/{first}/tags", json={"tag": "hide_me"}).status_code
            == 200
        )
        assert (
            client.patch(
                "/users/me/config", json={"hidden_tags": ["hide_me"]}
            ).status_code
            == 200
        )
        set_ids = []
        for name, members in (("A", [first]), ("B", [first, second])):
            resp = client.post("/picture_sets", json={"name": name})
            set_id = resp.json()["picture_set"]["id"]
            resp = client.post(
                f"/picture_sets/{set_id}/members", json={"picture_ids": members}
            )
            assert resp.status_code == 200, resp.text
            set_ids.append(set_id)
        set_a, set_b = set_ids
        person = client.post("/characters", json={"name": "Ida"}).json()["character"]

        def add_face(session):
            session.add(Face(picture_id=first, character_id=person["id"]))
            session.commit()

        server.vault.db.run_task(add_face)

        cases = [
            ({}, {"workflow": "no-such-workflow"}),
            ({}, {"comfyui_model": "none.safetensors"}),
            ({}, {"comfyui_lora": "none.safetensors"}),
            ({}, {"reference_folder_id": "999"}),
            ({}, {"shared_only": "true"}),
            ({}, {"apply_tag_filter": "true"}),
            ({}, {"impossible_tag_source": "no_face"}),
            ({"character_id": "UNASSIGNED"}, {"unassigned_by": "character"}),
            (
                {"set_ids": [set_a, set_b], "set_mode": "difference"},
                {"base_set_id": set_b},
            ),
            ({"character_id": person["id"]}, {"face_cluster": 1}),
        ]
        mismatches = []
        for view, narrowed_by in cases:
            params = {**view, **narrowed_by}
            listed = client.get("/pictures", params={**params, "fields": "id"})
            assert listed.status_code == 200, (params, listed.text)
            unnarrowed = client.get("/pictures", params={**view, "fields": "id"})
            assert len(listed.json()) != len(unnarrowed.json()), (
                f"{narrowed_by} does not narrow the grid, so the stats below "
                "would prove nothing"
            )
            clear_stats_cache()
            stats = client.get("/pictures/stats", params=params)
            assert stats.status_code == 200, (params, stats.text)
            if stats.json()["total"] != len(listed.json()):
                mismatches.append(
                    (narrowed_by, stats.json()["total"], len(listed.json()))
                )
        assert not mismatches, f"(filter, stats total, grid count): {mismatches}"

        # No picture event clears the cache when the hidden-tag list changes,
        # and the stats still follow it at once, as the grid does.
        hidden = {"apply_tag_filter": "true"}
        assert client.get("/pictures/stats", params=hidden).json()["total"] == 1
        resp = client.patch("/users/me/config", json={"hidden_tags": []})
        assert resp.status_code == 200
        assert client.get("/pictures/stats", params=hidden).json()["total"] == 2
    finally:
        server.close()
        temp_dir.cleanup()
        gc.collect()
