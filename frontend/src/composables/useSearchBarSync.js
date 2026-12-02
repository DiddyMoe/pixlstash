import { watch } from "vue";
import { useSearchStore } from "../stores/useSearchStore";

/**
 * Keep the search bar's input in step with the committed query, and decide
 * when the history dropdown should be showing.
 *
 * The two are separate on purpose: `searchQuery` is what the grid fetched
 * against, `searchInput` is what the user is typing. They only converge when
 * the query changes from somewhere else (a cleared search, a restored route).
 */
export function useSearchBarSync() {
  const searchStore = useSearchStore();

  watch(
    () => searchStore.searchQuery,
    (newVal) => {
      if (searchStore.searchInput !== newVal) {
        searchStore.searchInput = newVal || "";
      }
    },
  );

  watch(
    [() => searchStore.searchInput, () => searchStore.searchHistory],
    () => {
      const needle = (searchStore.searchInput || "").trim();
      if (!needle) {
        searchStore.isSearchHistoryOpen = false;
        return;
      }
      searchStore.isSearchHistoryOpen =
        searchStore.filteredSearchHistory.length > 0;
    },
  );
}
