// #2138: in the grid a click selects and a double-click opens, unless the
// user picked "Single click" in Settings > Appearance > Mouse. The first plain
// click in double-click mode explains the change once. Mounts the real grid the
// way ImageGridLightboxCloseReturn.test.js does and drives its handlers.

import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mount } from "@vue/test-utils";
import { setActivePinia, createPinia } from "pinia";
import { ref } from "vue";
import { useUserPrefsStore } from "../../stores/useUserPrefsStore.js";
import { useWhatsChangedStore } from "../../stores/useWhatsChangedStore";
import { useSelectionStore } from "../../stores/useSelectionStore.js";
import { useProjectStore } from "../../stores/useProjectStore.js";
import { useSortStore } from "../../stores/useSortStore.js";
import { useReviewSessionsStore } from "../../stores/useReviewSessionsStore.js";

vi.mock("../../utils/apiClient", async () => {
  const { ref: makeRef, computed: makeComputed } = await import("vue");
  return {
    onSessionReset: () => () => {},
    apiClient: {
      get: vi.fn().mockResolvedValue({ data: [] }),
      post: vi.fn().mockResolvedValue({ data: {} }),
      patch: vi.fn(),
      put: vi.fn(),
      delete: vi.fn(),
    },
    activateShareToken: vi.fn(),
    appendShareToken: (url) => url,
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

// The query the grid reads on close. Written per test, which is the whole point:
// the lightbox was opened from somewhere, and that somewhere is in the URL.
const routeQuery = {};
const replace = vi.fn().mockResolvedValue(undefined);

// The real router's shape for the two answers that matter: a named record for a
// destination it has, an unnamed catch-all match for anything else (verified
// against `createRouter` with this app's table - `matched.length` is 1 either
// way, which is why the name is what decides).
const resolve = (path) =>
  ["/", "/workflows", "/workflows-next", "/models"].includes(path)
    ? { name: path === "/" ? "all-pictures" : path.slice(1), matched: [{}] }
    : { name: undefined, matched: [{}] };

vi.mock("vue-router", () => ({
  useRoute: () => ({ query: routeQuery, params: {}, path: "/", name: "grid" }),
  useRouter: () => ({
    push: vi.fn(),
    replace: (...args) => replace(...args),
    resolve,
    currentRoute: ref({ query: {} }),
  }),
}));

import ImageGrid from "./ImageGrid.vue";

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
      config: {
        compilerOptions: { isCustomElement: (tag) => tag.startsWith("v-") },
        // `isCustomElement` above is a COMPILER option, and this component's
        // template was compiled by Vite long before the test ran, so it cannot
        // take effect: every Vuetify tag in the tree warns "Failed to resolve
        // component" instead, once per mount. That is a statement about the
        // mount being deliberately shallow, not about the code, so it is
        // dropped here - and only it. Every other Vue warning still prints,
        // because those are ones this file would want to see.
        //
        // Dropping it is also what keeps this file off the rpc that carries
        // console output to the main process: a write still in flight when a
        // fast file's worker tears down reds the whole run (see
        // `testing/setup.js`), and this file is fast.
        warnHandler(message, _instance, trace) {
          if (message.startsWith("Failed to resolve component")) return;
          console.warn(`[Vue warn]: ${message}${trace}`);
        },
      },
    },
    props: { backendUrl: "/api/v1" },
  });
}

beforeEach(() => {
  setActivePinia(createPinia());
  window.localStorage.clear();
  vi.spyOn(console, "debug").mockImplementation(() => {});
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

const IMG = { id: 41 };
const click = (init = {}) => ({
  ctrlKey: false,
  metaKey: false,
  shiftKey: false,
  stopPropagation: vi.fn(),
  ...init,
});

describe("grid open gesture", () => {
  it("double-click mode: a click selects without opening, a double-click opens", () => {
    const wrapper = mountGrid();
    wrapper.vm.handleThumbnailClick(IMG, 0, click());
    expect(wrapper.vm.lightboxOpen).toBe(false);
    expect(wrapper.vm.selectedImageIds).toEqual([41]);
    wrapper.vm.handleThumbnailDblClick(IMG, click());
    expect(wrapper.vm.lightboxOpen).toBe(true);
  });

  it("single-click mode: a click opens, and the double-click stays inert", () => {
    useUserPrefsStore().gridOpenGesture = "single";
    const wrapper = mountGrid();
    wrapper.vm.handleThumbnailClick(IMG, 0, click());
    expect(wrapper.vm.lightboxOpen).toBe(true);
    wrapper.vm.closeLightbox();
    wrapper.vm.handleThumbnailDblClick(IMG, click());
    expect(wrapper.vm.lightboxOpen).toBe(false);
  });

  it("a modified or touch-select double-click does not open", () => {
    const wrapper = mountGrid();
    wrapper.vm.handleThumbnailDblClick(IMG, click({ ctrlKey: true }));
    wrapper.vm.handleThumbnailDblClick(IMG, click({ shiftKey: true }));
    wrapper.vm.touchSelectMode = true;
    wrapper.vm.handleThumbnailDblClick(IMG, click());
    expect(wrapper.vm.lightboxOpen).toBe(false);
  });

  // The 2.0 What's changed checklist (#2145) replaced the one-time hint: the
  // grid reports the gesture, the store decides whether a list is up.
  it("a plain click ticks the checklist's click step, in either mode", () => {
    const tick = vi.spyOn(useWhatsChangedStore(), "tick");
    const wrapper = mountGrid();
    wrapper.vm.handleThumbnailClick(IMG, 0, click());
    expect(tick).toHaveBeenCalledWith("click");
    tick.mockClear();
    useUserPrefsStore().gridOpenGesture = "single";
    wrapper.vm.handleThumbnailClick(IMG, 0, click());
    expect(tick).toHaveBeenCalledWith("click");
  });

  it("a modified click is not the gesture and ticks nothing", () => {
    const tick = vi.spyOn(useWhatsChangedStore(), "tick");
    const wrapper = mountGrid();
    wrapper.vm.handleThumbnailClick(IMG, 0, click({ ctrlKey: true }));
    expect(tick).not.toHaveBeenCalled();
  });

  it("right-clicking a picture ticks the menu step", () => {
    const tick = vi.spyOn(useWhatsChangedStore(), "tick");
    const wrapper = mountGrid();
    wrapper.vm.handleImageContextMenu(IMG, { clientX: 5, clientY: 5 });
    expect(tick).toHaveBeenCalledWith("menu");
  });

  it("right-clicking a face box on a picture ticks it too", () => {
    const tick = vi.spyOn(useWhatsChangedStore(), "tick");
    const wrapper = mountGrid();
    wrapper.vm.handleFaceBboxContextMenu(IMG, { face: { id: 3 } }, { clientX: 5, clientY: 5 });
    expect(tick).toHaveBeenCalledWith("menu");
  });

  it("a click on the only selected picture keeps the selection as it is", () => {
    const wrapper = mountGrid();
    wrapper.vm.handleThumbnailClick(IMG, 0, click());
    const selection = wrapper.vm.selectedImageIds;
    wrapper.vm.handleThumbnailClick(IMG, 0, click());
    expect(wrapper.vm.selectedImageIds).toBe(selection);
  });

  it("a double-click while the lightbox is already up does not reopen it", () => {
    const wrapper = mountGrid();
    wrapper.vm.handleThumbnailClick(IMG, 0, click());
    wrapper.vm.openLightbox(IMG);
    wrapper.vm.lightboxInitialExpandedStackIds = ["sentinel"];
    wrapper.vm.handleThumbnailDblClick(IMG, click());
    vi.advanceTimersByTime(600);
    // openLightbox re-captures this; untouched means it did not run again.
    expect(wrapper.vm.lightboxInitialExpandedStackIds).toEqual(["sentinel"]);
  });
});

// What the selection bar and the picture menu read after a click. Each was an
// index over the whole grid, so on a large library every selection change cost
// seconds; the grid's cached id map makes it a lookup per selected picture.
describe("grid selection on a large grid", () => {
  const GRID_SIZE = 300;

  function countingCards(stackedTail = 0) {
    const counter = { reads: 0 };
    const cards = Array.from({ length: GRID_SIZE }, (_, i) => {
      const id = i + 1;
      const stacked = i >= GRID_SIZE - stackedTail;
      const card = stacked ? { stack_id: 9, stack_count: 3 } : {};
      Object.defineProperty(card, "id", {
        enumerable: true,
        get() {
          counter.reads += 1;
          return id;
        },
      });
      return card;
    });
    return { cards, counter };
  }

  function readSelectionInputs(vm) {
    return [
      vm.selectedMediaSupport,
      vm.selectionRotateBlockReason,
      vm.selectionCompareBlockReason,
      vm.partialStackGroupingReason,
      vm.keepCoverOnlyStackCount,
      vm.keepCoverOnlyLockReason,
      vm.stackEdit,
      vm.selectedExpandedCount,
      vm.selectedStackId,
      vm.selectedMultipleStackIds,
    ];
  }

  it("a click reads the selected cards, not every card in the grid", () => {
    const wrapper = mountGrid();
    const { cards, counter } = countingCards();
    wrapper.vm.allGridImages = cards;
    wrapper.vm.handleThumbnailClick(wrapper.vm.allGridImages[0], 0, click());
    readSelectionInputs(wrapper.vm);

    counter.reads = 0;
    wrapper.vm.handleThumbnailClick(wrapper.vm.allGridImages[1], 1, click());
    readSelectionInputs(wrapper.vm);

    expect(counter.reads).toBeLessThan(GRID_SIZE);
  });

  it("a click does not walk the grid to the previous click's card", () => {
    const wrapper = mountGrid();
    const { cards, counter } = countingCards();
    wrapper.vm.allGridImages = cards;
    const last = GRID_SIZE - 1;
    wrapper.vm.handleThumbnailClick(wrapper.vm.allGridImages[last], last, click());
    readSelectionInputs(wrapper.vm);

    counter.reads = 0;
    wrapper.vm.handleThumbnailClick(wrapper.vm.allGridImages[0], 0, click());

    expect(counter.reads).toBeLessThan(GRID_SIZE);
  });

  it("a Shift-click selects the range from the previous click", () => {
    const wrapper = mountGrid();
    const { cards, counter } = countingCards();
    wrapper.vm.allGridImages = cards;
    const last = GRID_SIZE - 1;
    const anchor = last - 3;
    wrapper.vm.handleThumbnailClick(wrapper.vm.allGridImages[anchor], anchor, click());
    readSelectionInputs(wrapper.vm);

    counter.reads = 0;
    wrapper.vm.handleThumbnailClick(
      wrapper.vm.allGridImages[last],
      last,
      click({ shiftKey: true }),
    );

    expect(wrapper.vm.selectedImageIds).toEqual([297, 298, 299, 300]);
    expect(counter.reads).toBeLessThan(GRID_SIZE);
  });

  it("the Edit stack target finds a stacked card without walking the grid", () => {
    const wrapper = mountGrid();
    const { cards, counter } = countingCards(1);
    wrapper.vm.allGridImages = cards;
    wrapper.vm.handleThumbnailClick(wrapper.vm.allGridImages[0], 0, click());
    void wrapper.vm.stackEdit;

    counter.reads = 0;
    const last = GRID_SIZE - 1;
    wrapper.vm.handleThumbnailClick(wrapper.vm.allGridImages[last], last, click());

    expect(wrapper.vm.stackEdit).toEqual({ kind: "collapsed", count: 3 });
    expect(counter.reads).toBeLessThan(GRID_SIZE);
  });

  it("a click in an expanded stack reads that stack's cards, not the grid", () => {
    const wrapper = mountGrid();
    const { cards, counter } = countingCards(3);
    wrapper.vm.allGridImages = cards;
    wrapper.vm.expandedStackIds = new Set(["9"]);
    const last = GRID_SIZE - 1;
    wrapper.vm.handleThumbnailClick(wrapper.vm.allGridImages[last], last, click());
    readSelectionInputs(wrapper.vm);

    counter.reads = 0;
    wrapper.vm.handleThumbnailClick(
      wrapper.vm.allGridImages[last - 1],
      last - 1,
      click(),
    );
    readSelectionInputs(wrapper.vm);

    expect(wrapper.vm.keepCoverOnlyStackCount).toBe(1);
    expect(wrapper.vm.partialStackGroupingReason).not.toBeNull();
    expect(counter.reads).toBeLessThan(GRID_SIZE);
  });
});

// The review board is a separate overlay from the lightbox, and the grid's keys
// and drag go inert under it through the REVIEW store's own flag. The keyboard
// and drag-drop tests inject that flag as a mock ref, so only a real store can
// show the grid still reads it.
describe("grid under the review board", () => {
  it("follows the review store's overlayOpen", () => {
    const wrapper = mountGrid();
    const reviews = useReviewSessionsStore();
    expect(wrapper.vm.reviewOverlayOpen).toBe(false);
    reviews.overlayOpen = true;
    expect(wrapper.vm.reviewOverlayOpen).toBe(true);
  });
});
