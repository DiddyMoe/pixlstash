- Fixed: the workflow grid and the model shelf re-read the whole library on
  every open, save and run, and several opens at once each read it again, so on
  a large library every one waited seconds. They now share one read until the
  library next changes.
