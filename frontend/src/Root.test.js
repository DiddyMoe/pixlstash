// The start screen's reason for showing the login form: a refused credential
// and a server that did not answer are different problems for the reader.

import { afterEach, describe, expect, it, vi } from "vitest";
import { flushPromises, mount } from "@vue/test-utils";
import { createMemoryHistory, createRouter } from "vue-router";

vi.mock("./utils/apiClient", async () => {
  const { ref } = await import("vue");
  return {
    activateShareToken: vi.fn(),
    checkLoginStatus: vi.fn().mockResolvedValue({ needs_registration: false }),
    checkSession: vi.fn(),
    isAuthenticated: ref(false),
    login: vi.fn(),
    sessionContext: ref(null),
  };
});

vi.mock("./api/session", () => ({ getSessionContext: vi.fn() }));

import { checkSession } from "./utils/apiClient";
import { getSessionContext } from "./api/session";
import Root from "./Root.vue";

async function mountRoot() {
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [{ path: "/", component: { template: "<div />" } }],
  });
  await router.push("/");
  const wrapper = mount(Root, {
    global: { plugins: [router], stubs: { "v-icon": true } },
  });
  await flushPromises();
  return wrapper;
}

describe("Root start screen", () => {
  afterEach(() => window.history.replaceState(null, "", "/"));

  it("says the server could not be reached when the session check fails", async () => {
    checkSession.mockResolvedValueOnce({ status: "unreachable" });
    const wrapper = await mountRoot();

    expect(wrapper.text()).toContain("The server could not be reached.");
  });

  it("does not call a share link expired when the server did not answer", async () => {
    window.history.replaceState(null, "", "/?token=share-secret");
    getSessionContext.mockRejectedValueOnce(
      Object.assign(new Error("Network Error"), { code: "ERR_NETWORK" }),
    );
    const wrapper = await mountRoot();

    expect(wrapper.text()).toContain("The server could not be reached.");
  });

  it("calls a share link invalid when the server refuses it", async () => {
    window.history.replaceState(null, "", "/?token=share-secret");
    getSessionContext.mockRejectedValueOnce(
      Object.assign(new Error("Request failed with status code 401"), {
        response: { status: 401, data: { detail: "Not authenticated" } },
      }),
    );
    const wrapper = await mountRoot();

    expect(wrapper.text()).toContain("The share link is invalid or has expired.");
  });
});
