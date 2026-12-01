- Fixed: a large drop of files into an import folder could add some of them
  twice when the library folder was rescanned while the import was still
  running. A long import now saves what it has added every 20 seconds and picks
  up the rest straight after.
