- Fixed: after rating or hearting pictures, resetting a description,
  removing a tag from many pictures at once, or deleting a project, person or
  set, *Restore from snapshot* could grey out a snapshot as "identical" to the
  selection even though those pictures had changed since it was taken.
- Fixed: the confirmation before restoring a whole snapshot counted pictures
  as "Pictures to revert" when their stored hash had not been computed yet,
  for example in a library upgraded from an older version, even though they
  were unchanged.
