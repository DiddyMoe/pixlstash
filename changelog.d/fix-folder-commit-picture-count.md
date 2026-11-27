- Fixed: a folder-structure commit handed back a read result with no usable
  picture count failed with a server error, and a count too large to store
  also blocked every later commit until a restart; it is now refused as
  invalid.
