// Import photos: a file dropped on the dialog's drop zone is imported into the
// project the dialog names. The window's capture handler (useWindowFileImport)
// sees the drop first; a drop elsewhere still imports there.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { enableAutoUnmount, flushPromises, mount } from "@vue/test-utils";
import { createPinia, setActivePinia } from "pinia";
import { defineComponent, h } from "vue";

vi.mock("../../api/projects.js", () => ({
  listProjects: vi.fn().mockResolvedValue([{ id: 3, name: "Book" }]),
}));

import PhotosImportDialog from "./PhotosImportDialog.vue";
import { useWindowFileImport } from "../../composables/useWindowFileImport";
import { useNoticeStore } from "../../stores/useNoticeStore";
import { resetShareDragForTests, runShareDrag } from "../../utils/shareDrag.js";

enableAutoUnmount(afterEach);

const COPY = "/home/me/share-copies/0123abcd/101.png";
const startLocalImport = vi.fn();
const localImport = vi.fn();

const Host = defineComponent({
  setup() {
    useWindowFileImport({
      sidebarRef: { value: { startLocalImport, currentProjectId: null } },
    });
    return () =>
      h(PhotosImportDialog, {
        open: true,
        defaultProjectId: 3,
        onLocalImport: localImport,
      });
  },
});

function fileDrop(path) {
  const name = path.split("/").pop();
  const file = Object.assign(new File(["x"], name), { path });
  const entry = {
    isFile: true,
    isDirectory: false,
    name,
    fullPath: `/${name}`,
    file: (ok) => ok(file),
  };
  const event = new Event("drop", { bubbles: true, cancelable: true });
  event.dataTransfer = {
    types: ["Files"],
    files: [file],
    items: [{ kind: "file", webkitGetAsEntry: () => entry }],
    getData: () => "",
  };
  return event;
}

async function mountDialog() {
  const wrapper = mount(Host, {
    attachTo: document.body,
    global: {
      stubs: {
        AppDialog: { props: ["open"], template: "<div v-if='open'><slot /></div>" },
        AppButton: { template: '<button type="button"><slot /></button>' },
        ProjectEditor: true,
        "v-select": true,
        "v-tabs": true,
        "v-tab": true,
        "v-window": { template: "<div><slot /></div>" },
        "v-window-item": { template: "<div><slot /></div>" },
      },
    },
  });
  await flushPromises();
  return wrapper;
}

async function dropOnZone(event) {
  const wrapper = await mountDialog();
  wrapper.get(".local-import-dropzone").element.dispatchEvent(event);
  // Both handlers await the DataTransfer walk before importing.
  await new Promise((resolve) => setTimeout(resolve, 0));
  await flushPromises();
}

const unsupportedNotices = () =>
  useNoticeStore()
    .notices.filter((n) => n.key === "import-unsupported-files")
    .map((n) => n.count);

const unsupportedNoticeTexts = () =>
  useNoticeStore()
    .notices.filter((n) => n.key === "import-unsupported-files")
    .map((n) => n.text);

beforeEach(() => {
  setActivePinia(createPinia());
  startLocalImport.mockReset();
  localImport.mockReset();
});

describe("a file dropped on the Import photos drop zone", () => {
  it("is imported once, into the project the dialog names", async () => {
    await dropOnZone(fileDrop("/home/me/Pictures/keep.jpg"));

    expect(startLocalImport).not.toHaveBeenCalled();
    expect(localImport.mock.calls.map(([e]) => [e.files.map((f) => f.name), e.projectId])).toEqual([
      [["keep.jpg"], 3],
    ]);
  });

  it("says once that nothing in it can be imported", async () => {
    await dropOnZone(fileDrop("/home/me/Documents/other.bin"));

    expect(localImport).not.toHaveBeenCalled();
    expect(unsupportedNotices()).toEqual([1]);
  });

  it("says how many files in a dropped folder it left out", async () => {
    const holds = (path) => {
      const name = path.split("/").pop();
      const file = new File(["x"], name);
      return {
        isFile: true,
        isDirectory: false,
        name,
        fullPath: path,
        file: (ok) => ok(file),
      };
    };
    const folder = (path, children) => ({
      isFile: false,
      isDirectory: true,
      name: path.split("/").pop(),
      fullPath: path,
      createReader: () => {
        let listed = false;
        return {
          readEntries: (ok) => {
            const batch = listed ? [] : children;
            listed = true;
            ok(batch);
          },
        };
      },
    });
    const holiday = folder("/holiday", [
      holds("/holiday/a.png"),
      holds("/holiday/notes.docx"),
      folder("/holiday/beach", [holds("/holiday/beach/b.jpg")]),
    ]);
    const event = new Event("drop", { bubbles: true, cancelable: true });
    event.dataTransfer = {
      types: ["Files"],
      // A browser lists a dropped folder here as one file named after it.
      files: [new File([""], "holiday")],
      items: [{ kind: "file", webkitGetAsEntry: () => holiday }],
      getData: () => "",
    };
    await dropOnZone(event);

    expect(localImport.mock.calls.map(([e]) => e.files.map((f) => f.name))).toEqual([
      ["a.png", "b.jpg"],
    ]);
    expect(unsupportedNoticeTexts()).toEqual([
      "1 of those files is not a supported image, video or archive, and was skipped.",
    ]);
  });

  it("says nothing when it carries no files", async () => {
    // How a file manager on X11 hands over a very large selection.
    const event = new Event("drop", { bubbles: true, cancelable: true });
    event.dataTransfer = {
      types: ["text/plain"],
      files: [],
      items: [],
      getData: () => "file:///home/me/Pictures/keep.jpg",
    };
    await dropOnZone(event);

    expect(unsupportedNotices()).toEqual([]);
  });

  it("is not called unsupported when it is a drag-out's copy dropped back", async () => {
    resetShareDragForTests();
    window.pixlstashDesktop = {
      startShareDrag: () => Promise.resolve(),
      getDroppedFilePath: (file) => file.path,
    };
    await runShareDrag([101], [COPY]);
    window.dispatchEvent(new Event("pointerdown"));
    try {
      await dropOnZone(fileDrop(COPY));

      expect(localImport).not.toHaveBeenCalled();
      expect(unsupportedNotices()).toEqual([]);
    } finally {
      resetShareDragForTests();
      delete window.pixlstashDesktop;
    }
  });
});

describe("a folder chosen with Choose folder", () => {
  // What the folder picker hands over: every file under the folder, each
  // naming its path from the folder.
  function pickFolder(wrapper, paths) {
    const files = paths.map((path) =>
      Object.defineProperty(
        new File(["x"], path.split("/").pop()),
        "webkitRelativePath",
        { value: path },
      ),
    );
    const input = wrapper.get("input[webkitdirectory]");
    Object.defineProperty(input.element, "files", { value: files });
    return input.trigger("change");
  }

  it("imports what it and its subfolders hold, into the project the dialog names", async () => {
    const wrapper = await mountDialog();
    const folderInput = wrapper.get("input[webkitdirectory]").element;
    const opened = vi.spyOn(folderInput, "click").mockImplementation(() => {});
    const chooseFolder = wrapper
      .findAll("button")
      .find((b) => b.text() === "Choose folder");
    await chooseFolder.trigger("click");
    expect(opened).toHaveBeenCalledTimes(1);

    await pickFolder(wrapper, [
      "holiday/a.png",
      "holiday/beach/b.jpg",
      "holiday/notes.docx",
      "holiday/beach/map.pdf",
    ]);
    await flushPromises();

    expect(
      localImport.mock.calls.map(([e]) => [
        e.files.map((f) => f.name),
        e.projectId,
      ]),
    ).toEqual([[["a.png", "b.jpg"], 3]]);
    expect(unsupportedNoticeTexts()).toEqual([
      "2 of those files are not a supported image, video or archive, and were skipped.",
    ]);
  });

  it("says once that nothing in it can be imported", async () => {
    const wrapper = await mountDialog();

    await pickFolder(wrapper, ["papers/a.docx", "papers/old/b.pdf"]);
    await flushPromises();

    expect(localImport).not.toHaveBeenCalled();
    expect(unsupportedNotices()).toEqual([1]);
  });
});
