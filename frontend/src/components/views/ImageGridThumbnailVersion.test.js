// The grid's thumbnail URL has exactly one author: the server.
//
// `ImageUtils.thumbnail_cache_version` makes the `?v=` token, and it is the only
// thing that moves when a bitmap is regenerated: the upgrade NULL-reset in
// `thumbnail_generation_task.py`, a reference-folder source swap, an in-place
// rotate. So whenever the batch response carries a URL for a card, that URL is
// the card's URL, whatever the card was carrying.
//
// The grid builds no URL of its own while the thumbnails POST is in flight. One
// keyed on anything else (`imported_at`, say) can never equal the server's, so
// the browser would download every tile once under each, and the POST would
// queue behind the first round of downloads.

import { describe, it, expect, beforeEach, vi } from "vitest";
import { mount } from "@vue/test-utils";
import { setActivePinia, createPinia } from "pinia";
import { ref, nextTick } from "vue";
import { useSelectionStore } from "../../stores/useSelectionStore.js";
import { useProjectStore } from "../../stores/useProjectStore.js";
import { useSortStore } from "../../stores/useSortStore.js";
import { useGridStore } from "../../stores/useGridStore.js";

const apiGet = vi.fn();
const apiPost = vi.fn();
const apiPatch = vi.fn();
const apiPut = vi.fn();
const apiDelete = vi.fn();

vi.mock("../../utils/apiClient", async () => {
  const { ref: makeRef, computed: makeComputed } = await import("vue");
  return {
    onSessionReset: () => () => {},
    apiClient: {
      get: (...args) => apiGet(...args),
      post: (...args) => apiPost(...args),
      patch: (...args) => apiPatch(...args),
      put: (...args) => apiPut(...args),
      delete: (...args) => apiDelete(...args),
    },
    activateShareToken: vi.fn(),
    // Not the identity here: a share token has to reach whichever URL the card
    // ends up with, and identity would hide a path that forgot to apply it.
    appendShareToken: (url) => `${url}&st=tok`,
    checkLoginStatus: vi.fn(),
    checkSession: vi.fn(),
    isAuthenticated: makeRef(true),
    isReadOnly: makeComputed(() => false),
    login: vi.fn(),
    logout: vi.fn(),
    sessionContext: makeRef({ scope: "ALL" }),
    setRequestClientId: vi.fn(),
    API_BASE_URL: "/api/v1",
  };
});

vi.mock("vuetify/components", async () => {
  const { vuetifyComponentStubs } = await import("../../testing/vuetifyStubs");
  return vuetifyComponentStubs();
});

vi.mock("vue-router", () => ({
  useRoute: () => ({ query: {}, params: {}, path: "/", name: "grid" }),
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    currentRoute: ref({ query: {} }),
  }),
}));

import ImageGrid from "./ImageGrid.vue";

// The server's cache version for picture 7. Only the endpoint moves it.
let thumbnailVersion = "1600x1200";
// When true the thumbnails POST hangs until the test resolves it, which is how
// "the tile painted before the answer arrived" is observable at all.
let heldThumbnailPost = null;
let holdThumbnailPost = false;
// When true the server reports no thumbnail for the picture (still generating).
let serverHasThumbnail = true;
let thumbnailPostCount = 0;
// The ids each thumbnails POST asked for, in order.
let thumbnailPostIds = [];
// The pictures the server reports as shared.
let sharedIdsAnswer = [];
// How many times the grid itself has re-rendered.
let gridUpdates = 0;

function thumbnailsPayload() {
  if (!serverHasThumbnail) return {};
  return {
    7: {
      thumbnail: `/pictures/thumbnails/7.webp?v=${thumbnailVersion}`,
      thumbnail_width: 1600,
      thumbnail_height: 1200,
    },
  };
}

function mountGrid() {
  const selectionStore = useSelectionStore();
  const projectStore = useProjectStore();
  const sortStore = useSortStore();
  selectionStore.selectedCharacter = "ALL";
  selectionStore.selectedSet = null;
  selectionStore.selectedSetIds = [];
  projectStore.projectViewMode = "global";
  projectStore.selectedProjectId = null;
  sortStore.selectedSort = "DATE";
  sortStore.selectedDescending = true;

  return mount(ImageGrid, {
    shallow: true,
    global: {
      mixins: [
        {
          // By name: the mount renders a copy of the component definition.
          updated() {
            if (this.$.type.__name === "ImageGrid") gridUpdates += 1;
          },
        },
      ],
      config: {
        compilerOptions: { isCustomElement: (tag) => tag.startsWith("v-") },
      },
    },
    props: { backendUrl: "/api/v1" },
  });
}

/** Let the mount's own fetches settle before the batch under test runs. */
async function settle(wrapper) {
  await wrapper.vm.$nextTick();
  await new Promise((r) => setTimeout(r, 0));
  await new Promise((r) => setTimeout(r, 0));
}

/** One card, as the grid holds it before any thumbnail work: no URL yet. */
function seedCard(wrapper, overrides = {}) {
  wrapper.vm.allGridImages = [
    {
      id: 7,
      idx: 0,
      format: "jpg",
      imported_at: "2026-08-01T10:00:00",
      thumbnail: null,
      tags: [],
      ...overrides,
    },
  ];
  thumbnailPostCount = 0;
}

function thumbnailOf(wrapper, id = 7) {
  return wrapper.vm.allGridImages.find((img) => img.id === id)?.thumbnail;
}

beforeEach(() => {
  setActivePinia(createPinia());
  thumbnailVersion = "1600x1200";
  heldThumbnailPost = null;
  holdThumbnailPost = false;
  serverHasThumbnail = true;
  thumbnailPostCount = 0;
  thumbnailPostIds = [];
  sharedIdsAnswer = [];
  gridUpdates = 0;
  apiGet.mockReset();
  apiPost.mockReset();
  apiPatch.mockReset();
  apiPut.mockReset();
  apiDelete.mockReset();
  apiGet.mockResolvedValue({ data: { pictures: [], count: 0, total: 0 } });
  apiPatch.mockResolvedValue({ data: {} });
  apiPost.mockImplementation(async (url, body) => {
    if (String(url ?? "").includes("/pictures/thumbnails")) {
      thumbnailPostCount += 1;
      thumbnailPostIds.push(body?.ids ?? []);
      if (holdThumbnailPost) {
        return new Promise((resolve) => {
          heldThumbnailPost = () => resolve({ data: thumbnailsPayload() });
        });
      }
      return { data: thumbnailsPayload() };
    }
    if (String(url ?? "").includes("/shared-picture-ids/batch")) {
      return { data: { shared_ids: sharedIdsAnswer } };
    }
    return { data: {} };
  });
});

describe("ImageGrid - the server owns the thumbnail URL", () => {
  it("takes the server's URL for a card that has none", async () => {
    const wrapper = mountGrid();
    await settle(wrapper);
    seedCard(wrapper);

    await wrapper.vm.fetchThumbnailsBatch(0, 1);

    expect(thumbnailOf(wrapper)).toBe(
      "/api/v1/pictures/thumbnails/7.webp?v=1600x1200&st=tok",
    );
    wrapper.unmount();
  });

  it("repaints when the server's version moves under a card that already has one", async () => {
    // The regeneration case, which is what the version exists for: a rebuilt
    // bitmap (upgrade NULL-reset, source swap, in-place rotate) keeps the same
    // id and the same URL path, and only `?v=` says the bytes changed.
    const wrapper = mountGrid();
    await settle(wrapper);
    seedCard(wrapper);

    await wrapper.vm.fetchThumbnailsBatch(0, 1);
    const before = thumbnailOf(wrapper);

    thumbnailVersion = "1200x1600o6";
    await wrapper.vm.fetchThumbnailsBatch(0, 1, { force: true });

    expect(thumbnailOf(wrapper)).not.toBe(before);
    expect(thumbnailOf(wrapper)).toBe(
      "/api/v1/pictures/thumbnails/7.webp?v=1200x1600o6&st=tok",
    );
    wrapper.unmount();
  });

  it("gives a tile no URL but the server's, so it is downloaded once", async () => {
    const wrapper = mountGrid();
    await settle(wrapper);
    seedCard(wrapper);

    holdThumbnailPost = true;
    const batch = wrapper.vm.fetchThumbnailsBatch(0, 1);

    // With the request still in flight, the tile has nothing to download yet.
    expect(thumbnailOf(wrapper)).toBeNull();

    heldThumbnailPost();
    await batch;

    expect(thumbnailOf(wrapper)).toBe(
      "/api/v1/pictures/thumbnails/7.webp?v=1600x1200&st=tok",
    );
    wrapper.unmount();
  });

  it("keeps the URL a card has when the server reports none", async () => {
    // A picture still being processed reports no URL. Blanking the tile it
    // already paints would be a regression in the other direction, and the
    // missing-thumbnail retry only fires for cards that never got one at all.
    serverHasThumbnail = false;
    const painted = "/api/v1/pictures/thumbnails/7.webp?v=1600x1200&st=tok";
    const wrapper = mountGrid();
    await settle(wrapper);
    seedCard(wrapper, { thumbnail: painted });

    await wrapper.vm.fetchThumbnailsBatch(0, 1);

    expect(thumbnailOf(wrapper)).toBe(painted);
    wrapper.unmount();
  });

  it("does not re-fetch a range it has already loaded", async () => {
    // Applying the server URL changes `allGridImages`, and the range bookkeeping
    // must not read that as work still outstanding.
    const wrapper = mountGrid();
    await settle(wrapper);
    seedCard(wrapper);

    await wrapper.vm.fetchThumbnailsBatch(0, 1);
    expect(thumbnailPostCount).toBe(1);

    await wrapper.vm.fetchThumbnailsBatch(0, 1);
    await wrapper.vm.fetchThumbnailsBatch(0, 1);
    await new Promise((r) => setTimeout(r, 0));

    expect(thumbnailPostCount).toBe(1);
    wrapper.unmount();
  });

  it("asks a scroll step only for the slots no loaded range covers", async () => {
    // Each scroll step moves the window a row or two, so the window straddles
    // the ranges earlier steps loaded without fitting inside any one of them.
    const wrapper = mountGrid();
    await settle(wrapper);
    const vm = wrapper.vm;
    vm.allGridImages = Array.from({ length: 400 }, (_, i) => ({
      id: i + 1,
      idx: i,
      format: "jpg",
      imported_at: "2026-08-01T10:00:00",
      thumbnail: null,
      tags: [],
    }));
    vm.visibleStart = 150;
    vm.visibleEnd = 200;
    await settle(wrapper);
    const start = vm.renderStart;
    const end = vm.renderEnd;
    const middle = Math.floor((start + end) / 2);
    await vm.fetchThumbnailsBatch(start, middle);
    await vm.fetchThumbnailsBatch(middle, end - 3);
    thumbnailPostIds = [];

    vm.updateVisibleThumbnails();
    await new Promise((r) => setTimeout(r, 150));

    // Picture ids are slot + 1: the three slots left at the end of the window.
    expect(thumbnailPostIds).toEqual([[end - 2, end - 1, end].map(String)]);
    wrapper.unmount();
  });

  it("asks for thumbnails while a scroll is still going", async () => {
    // A scroll moves the window every ~50 ms for as long as it lasts.
    const wrapper = mountGrid();
    await settle(wrapper);
    const vm = wrapper.vm;
    vm.allGridImages = Array.from({ length: 2000 }, (_, i) => ({
      id: i + 1,
      idx: i,
      format: "jpg",
      thumbnail: null,
      tags: [],
    }));
    await settle(wrapper);
    await new Promise((r) => setTimeout(r, 150));
    thumbnailPostIds = [];

    for (let step = 1; step <= 8; step++) {
      vm.visibleStart = step * 50;
      vm.visibleEnd = step * 50 + 50;
      await nextTick();
      vm.updateVisibleThumbnails();
      await new Promise((r) => setTimeout(r, 50));
    }
    expect(thumbnailPostIds.length).toBeGreaterThan(0);

    // Once it stops, the window it stopped on is asked for too. Picture ids
    // are slot + 1, so the window's last slot is id renderEnd.
    await new Promise((r) => setTimeout(r, 150));
    expect(thumbnailPostIds.flat()).toContain(String(vm.renderEnd));
    wrapper.unmount();
  });
});

describe("ImageGrid - the shared badges after a scroll step", () => {
  it("does not repaint the grid when no badge changed", async () => {
    // Every card reads the shared set, so replacing it repaints the window.
    sharedIdsAnswer = [3];
    const wrapper = mountGrid();
    await settle(wrapper);
    const vm = wrapper.vm;
    vm.allGridImages = Array.from({ length: 10 }, (_, i) => ({
      id: i + 1,
      idx: i,
      format: "jpg",
      imported_at: "2026-08-01T10:00:00",
      thumbnail: `/api/v1/pictures/thumbnails/${i + 1}.webp?v=1`,
      tags: [],
    }));
    vm.visibleStart = 0;
    vm.visibleEnd = 10;
    vm.scheduleSharedPictureFetch();
    await new Promise((r) => setTimeout(r, 350));
    await nextTick();
    expect(vm.sharedPictureIds.has(3)).toBe(true);
    const updatesBefore = gridUpdates;

    vm.scheduleSharedPictureFetch();
    await new Promise((r) => setTimeout(r, 350));
    await nextTick();

    expect(gridUpdates).toBe(updatesBefore);
    wrapper.unmount();
  });
});

/**
 * Give the scroll wrapper the geometry jsdom does not lay out. Each value is a
 * getter, so it can follow a row pitch that changes on the way.
 */
function placeViewport(el, { scrollTop, clientHeight }) {
  Object.defineProperty(el, "scrollTop", {
    configurable: true,
    get: scrollTop,
    set: () => {},
  });
  Object.defineProperty(el, "clientHeight", {
    configurable: true,
    get: clientHeight,
  });
}

describe("ImageGrid - a thumbnail resize in the square grid", () => {
  it("leaves the visible range where the virtualizer puts it after a thumbnail resize", async () => {
    const wrapper = mountGrid();
    await nextTick();
    const vm = wrapper.vm;
    const cols = useGridStore().columns;
    const before = vm.rowHeight;
    // Half a pixel past two pitches from the very top: still inside row 1,
    // whose top sits one spacer and one row-gap below `1 * pitch`.
    placeViewport(vm.scrollWrapper, {
      scrollTop: () => 2 * vm.rowHeight + 0.5,
      clientHeight: () => vm.rowHeight,
    });

    useGridStore().thumbnailSize += 32;
    await nextTick();
    await nextTick();
    await nextTick();

    expect(vm.rowHeight).not.toBe(before);
    expect(vm.visibleStart).toBe(cols);
    expect(vm.visibleEnd).toBe(3 * cols);
    wrapper.unmount();
  });
});
