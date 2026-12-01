- Fixed: an import built its new pictures one at a time, so a large drop used
  one CPU core while the others sat idle. Up to eight are now built at once,
  as a library scan already does.
