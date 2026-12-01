- Fixed: each imported picture waited for its thumbnail to be flushed to disk
  before the next one could start, which slowed large imports. The thumbnail
  is now written like the picture itself, without that wait.
