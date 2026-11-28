- Fixed: restoring a picture or a set from a snapshot could rewrite the tags,
  faces and description of a picture a locked set holds, or copy the
  snapshot's name, description and lock state over a locked set. Such a
  restore is now refused until the set is unlocked.
