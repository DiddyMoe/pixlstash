- Fixed: an open PixlStash tab made the server recount the whole library every
  few seconds even while nothing was happening, keeping a CPU core busy on
  large libraries. The counts are now reused until something in the library
  changes.
