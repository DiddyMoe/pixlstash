/**
 * The fields of `now` that differ from `opened`: what an editor sends, so a
 * save leaves alone what another window changed since the editor opened.
 *
 * @param {Object} opened - the form's values as it opened.
 * @param {Object} now - the form's values at the save.
 * @returns {Object} the changed fields, with their new values.
 */
export function changedFields(opened, now) {
  return Object.fromEntries(
    Object.entries(now).filter(
      ([key, value]) => JSON.stringify(value) !== JSON.stringify(opened[key]),
    ),
  );
}
