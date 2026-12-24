import { describe, it, expect, vi, beforeEach } from "vitest";
import { ref } from "vue";
import { setActivePinia, createPinia } from "pinia";

import { useFilterStore } from "../stores/useFilterStore.js";
import { useGridScoring } from "./useGridScoring.js";
import { setPicturesFavourite } from "../api/pictures";
import { setStackMemberPosition } from "../api/stacks";
import { useNoticeStore } from "../stores/useNoticeStore.js";

vi.mock("../api/pictures", () => ({
  applyScores: vi.fn(() => Promise.resolve()),
  getGuestScores: vi.fn(),
  listPicturesByIds: vi.fn(),
  setPicturesFavourite: vi.fn(() => Promise.resolve({ updated_ids: [] })),
  submitGuestScores: vi.fn(),
}));
vi.mock("../api/stacks", () => ({
  setStackMemberPosition: vi.fn(() => Promise.resolve({})),
}));

// The heart is drawn at once, put back if the server refuses, and a picture
// unfavourited under "Favourites only" leaves the loaded list.
function makeHarness() {
  setActivePinia(createPinia());
  const allGridImages = ref([
    { id: 1, favourite: true, idx: 0 },
    { id: 2, favourite: false, idx: 1 },
    { id: 3, favourite: true, idx: 2 },
  ]);
  const removeImagesById = vi.fn((ids) => {
    const drop = new Set(ids.map(String));
    allGridImages.value = allGridImages.value.filter(
      (img) => !drop.has(String(img.id)),
    );
  });
  const debouncedFetchAllGridImages = vi.fn();
  const skipNextWsRefresh = ref(false);
  const scoring = useGridScoring({
    backendUrl: "",
    allGridImages,
    lastFetchedGridImages: ref([]),
    loadedRanges: ref([]),
    visibleStart: ref(0),
    visibleEnd: ref(3),
    renderBuffer: ref(0),
    imagesLoading: ref(false),
    lightboxOpen: ref(false),
    pendingLightboxGridRefresh: ref(false),
    preserveScrollOnNextFetch: ref(false),
    skipNextWsRefresh,
    gridContainer: ref(null),
    guestSessionId: ref(null),
    guestConsentState: ref(null),
    guestScoreMap: ref(new Map()),
    guestConsentBannerVisible: ref(false),
    pendingGuestScoreIntent: ref(null),
    emit: vi.fn(),
    debouncedFetchAllGridImages,
    fetchImageInfo: vi.fn(),
    rebuildGridImagesFromLastFetch: vi.fn(),
    triggerNewImageHighlight: vi.fn(),
    updateVisibleThumbnails: vi.fn(),
    removeImagesById,
  });
  const hearts = () => allGridImages.value.map((img) => img.favourite);
  return {
    scoring,
    allGridImages,
    hearts,
    removeImagesById,
    debouncedFetchAllGridImages,
    skipNextWsRefresh,
  };
}

beforeEach(() => {
  setPicturesFavourite.mockClear();
  setStackMemberPosition.mockClear();
});

describe("favouriting from the grid", () => {
  it("favourites a mixed selection, unfavourites an all-favourite one", async () => {
    const h = makeHarness();
    await h.scoring.toggleFavourite([1, 2]);
    expect(setPicturesFavourite).toHaveBeenLastCalledWith([1, 2], true, {
      batchId: expect.stringMatching(/^cli-/),
    });
    expect(h.hearts()).toEqual([true, true, true]);

    await h.scoring.toggleFavourite([1, 3]);
    expect(setPicturesFavourite).toHaveBeenLastCalledWith([1, 3], false, {
      batchId: expect.stringMatching(/^cli-/),
    });
    expect(h.hearts()).toEqual([false, true, false]);
  });

  it("puts each heart back as it was when the server refuses", async () => {
    const h = makeHarness();
    setPicturesFavourite.mockRejectedValueOnce(new Error("refused"));
    await h.scoring.toggleFavourite([1, 2]);
    expect(h.hearts()).toEqual([true, false, true]);
  });

  // The lightbox holds its own copy of the heart and reverts it on false.
  it("says whether the change was stored", async () => {
    const h = makeHarness();
    expect(await h.scoring.setFavourite([2], true)).toBe(true);
    setPicturesFavourite.mockRejectedValueOnce(new Error("refused"));
    expect(await h.scoring.setFavourite([2], false)).toBe(false);
  });

  it("drops an unfavourited picture only while Favourites only is on", async () => {
    const h = makeHarness();
    await h.scoring.setFavourite([1], false);
    expect(h.removeImagesById).not.toHaveBeenCalled();

    useFilterStore().favouriteOnlyFilter = true;
    await h.scoring.setFavourite([3], false);
    expect(h.removeImagesById).toHaveBeenCalledWith(["3"]);
  });
});

// One request for a whole library would hold up every other write on the server.
describe("hearting a large selection", () => {
  const ids = Array.from({ length: 2500 }, (_, i) => i + 1);

  it("sends requests of at most 1,000 pictures that are one undo", async () => {
    const h = makeHarness();
    expect(await h.scoring.setFavourite(ids, true)).toBe(true);
    const { calls } = setPicturesFavourite.mock;
    expect(calls.map(([chunk]) => chunk.length)).toEqual([1000, 1000, 500]);
    expect(calls.flatMap(([chunk]) => chunk)).toEqual(ids);
    expect(new Set(calls.map((call) => call[2].batchId)).size).toBe(1);
  });

  it("keeps the hearts that were stored when a later request fails", async () => {
    const h = makeHarness();
    h.allGridImages.value = [1, 1500].map((id) => ({ id, favourite: true }));
    useFilterStore().favouriteOnlyFilter = true;
    setPicturesFavourite
      .mockResolvedValueOnce({ updated_ids: ids.slice(0, 1000) })
      .mockRejectedValueOnce({
        response: { data: { detail: "Library is busy" } },
      });
    expect(await h.scoring.setFavourite(ids, false)).toBe(true);
    expect(setPicturesFavourite).toHaveBeenCalledTimes(2);
    expect(h.allGridImages.value).toEqual([{ id: 1500, favourite: true }]);
    expect(
      useNoticeStore().notices.find((n) => n.key === "favourite-set").text,
    ).toBe("Unfavourited only 1,000 of 2,500 pictures. Library is busy");
  });

  it("keeps a heart the user changed while later requests ran", async () => {
    const h = makeHarness();
    h.allGridImages.value = [
      { id: 1, favourite: false },
      { id: 1500, favourite: false },
      { id: 2400, favourite: true },
    ];
    setPicturesFavourite
      .mockResolvedValueOnce({ updated_ids: [1] })
      .mockImplementationOnce(async () => {
        await h.scoring.setFavourite([1, 2400], false);
        throw new Error("refused");
      });
    await h.scoring.setFavourite(ids, true);
    expect(h.hearts()).toEqual([false, false, false]);
  });

  it("empties Favourites only as each request is stored", async () => {
    const h = makeHarness();
    h.allGridImages.value = [1, 1500].map((id) => ({ id, favourite: true }));
    useFilterStore().favouriteOnlyFilter = true;
    const shown = [];
    const look = async () => {
      shown.push(h.allGridImages.value.map((img) => img.id));
      return { updated_ids: [1] };
    };
    setPicturesFavourite
      .mockImplementationOnce(look)
      .mockImplementationOnce(look)
      .mockImplementationOnce(look);
    await h.scoring.setFavourite(ids, false);
    expect(shown).toEqual([[1, 1500], [1500], []]);
  });

  it("skips no later refresh when the last request changed nothing", async () => {
    const h = makeHarness();
    setPicturesFavourite.mockImplementationOnce(async () => {
      // Its echo arrives and uses up the skip. The later ones send none.
      h.skipNextWsRefresh.value = false;
      return { updated_ids: [1] };
    });
    await h.scoring.setFavourite(ids, true);
    expect(h.skipNextWsRefresh.value).toBe(false);
  });

  // The server picks a stack's new cover from the pictures of one request, so
  // a stack cut in two ended with another cover than one request gives.
  it("keeps the members of one stack in one request", async () => {
    const h = makeHarness();
    h.allGridImages.value = ids.map((id) => ({
      id,
      favourite: false,
      stack_id: id === 1 || id === 1001 ? 7 : null,
    }));
    await h.scoring.setFavourite(ids, true);
    const parts = setPicturesFavourite.mock.calls.map(([part]) => part);
    expect(parts.map((part) => part.length)).toEqual([1000, 1000, 500]);
    expect(parts[0]).toEqual(expect.arrayContaining([1, 1001]));
    expect(parts.flat().sort((x, y) => x - y)).toEqual(ids);
  });

  it("sends a stack of more than 1,000 pictures whole", async () => {
    const h = makeHarness();
    h.allGridImages.value = ids.map((id) => ({
      id,
      favourite: false,
      stack_id: id > 500 && id <= 1700 ? 7 : null,
    }));
    await h.scoring.setFavourite(ids, true);
    expect(
      setPicturesFavourite.mock.calls.map(([part]) => part.length),
    ).toEqual([500, 1200, 800]);
  });

  // The server sees no change in the newer request, as the older one has not
  // reached that picture yet. So the older one has to leave it out.
  it.each([true, false])(
    "leaves out a picture the user changed again (hearting: %s)",
    async (on) => {
      const h = makeHarness();
      h.allGridImages.value = ids.map((id) => ({ id, favourite: !on }));
      setPicturesFavourite.mockImplementationOnce(async () => {
        await h.scoring.setFavourite([2400], !on);
        return { updated_ids: [1] };
      });
      await h.scoring.setFavourite(ids, on);
      const { calls } = setPicturesFavourite.mock;
      expect(calls.map(([part]) => part.length)).toEqual([1000, 1, 1000, 499]);
      expect(calls[3][0]).not.toContain(2400);
      expect(h.allGridImages.value.filter((c) => c.favourite !== on)).toEqual([
        { id: 2400, favourite: !on },
      ]);
    },
  );

  it("still sends a picture when the newer change to it is refused", async () => {
    const h = makeHarness();
    h.allGridImages.value = [{ id: 2400, favourite: false }];
    setPicturesFavourite
      .mockImplementationOnce(async () => {
        await h.scoring.setFavourite([2400], false);
        return { updated_ids: [1] };
      })
      .mockRejectedValueOnce(new Error("refused"));
    await h.scoring.setFavourite(ids, true);
    expect(setPicturesFavourite.mock.calls[3][0]).toContain(2400);
    expect(h.hearts()).toEqual([true]);
  });

  it("puts a heart back when it was left out and the newer change is refused", async () => {
    const h = makeHarness();
    h.allGridImages.value = [{ id: 1500, favourite: false }];
    let newer;
    let refuse;
    setPicturesFavourite
      .mockImplementationOnce(async () => {
        newer = h.scoring.setFavourite([1500], false);
        return { updated_ids: [1] };
      })
      .mockImplementationOnce(
        () => new Promise((_, reject) => (refuse = reject)),
      )
      .mockResolvedValueOnce({ updated_ids: [1001] })
      .mockImplementationOnce(async () => {
        refuse(new Error("refused"));
        await newer;
        return { updated_ids: [2001] };
      });
    await h.scoring.setFavourite(ids, true);
    expect(setPicturesFavourite.mock.calls[2][0]).not.toContain(1500);
    expect(h.hearts()).toEqual([false]);
  });

  it("keeps a picture in Favourites only that was hearted again at once", async () => {
    const h = makeHarness();
    h.allGridImages.value = [1, 2].map((id) => ({ id, favourite: true }));
    useFilterStore().favouriteOnlyFilter = true;
    setPicturesFavourite.mockImplementationOnce(async () => {
      await h.scoring.setFavourite([2], true);
      return { updated_ids: [1, 2] };
    });
    await h.scoring.setFavourite([1, 2], false);
    expect(h.allGridImages.value).toEqual([{ id: 2, favourite: true }]);
  });
});

// Hearting a stacked picture makes it the cover (#3318): the grid refetches the
// new leaders and the receipt offers the old cover back.
describe("a heart that moves a stack cover", () => {
  it("refetches, says so, and Keep the old cover puts it back", async () => {
    const h = makeHarness();
    setPicturesFavourite.mockResolvedValueOnce({
      updated_ids: [2],
      covers_changed: [{ stack_id: 7, picture_id: 2, previous_cover_id: 5 }],
    });
    await h.scoring.setFavourite([2], true);

    expect(h.debouncedFetchAllGridImages).toHaveBeenCalledWith({ force: true });
    const notices = useNoticeStore();
    const notice = notices.notices.find((n) => n.key === "favourite-cover");
    expect(notice.text).toBe("Favourited. It is now the cover of this stack.");
    expect(notice.action.label).toBe("Keep the old cover");

    await notice.action.handler();
    expect(setStackMemberPosition).toHaveBeenCalledWith(7, 5, 0, {
      batchId: expect.stringMatching(/^cli-/),
    });
  });

  it("counts the stacks when a bulk heart moves several covers", async () => {
    const h = makeHarness();
    setPicturesFavourite.mockResolvedValueOnce({
      updated_ids: [1, 2],
      covers_changed: [
        { stack_id: 7, picture_id: 2, previous_cover_id: 5 },
        { stack_id: 8, picture_id: 1, previous_cover_id: 6 },
      ],
    });
    await h.scoring.setFavourite([1, 2], true);
    const notice = useNoticeStore().notices.find(
      (n) => n.key === "favourite-cover",
    );
    expect(notice.text).toBe("Favourited. It is now the cover of 2 stacks.");
    await notice.action.handler();
    const batch = setStackMemberPosition.mock.calls[0][3];
    expect(setStackMemberPosition.mock.calls).toEqual([
      [7, 5, 0, batch],
      [8, 6, 0, batch],
    ]);
  });

  it("says nothing when no cover moved", async () => {
    const h = makeHarness();
    setPicturesFavourite.mockResolvedValueOnce({ updated_ids: [2], covers_changed: [] });
    await h.scoring.setFavourite([2], true);
    expect(h.debouncedFetchAllGridImages).not.toHaveBeenCalled();
    expect(
      useNoticeStore().notices.some((n) => n.key === "favourite-cover"),
    ).toBe(false);
  });
});
