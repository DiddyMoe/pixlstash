- Fixed: restoring pictures or a set from a snapshot could add pictures to a
  locked set or take them out. A picture whose restore would change a locked
  set's members is now left as it is and reported; unlock the set to restore it.
