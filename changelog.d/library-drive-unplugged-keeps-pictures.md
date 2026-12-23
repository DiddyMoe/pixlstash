- Fixed: a drive, network share or Docker volume inside your library folder can
  now be unplugged without losing its pictures. They used to leave the library,
  and came back without tags, scores, people and sets. PixlStash has to scan the
  library once with the drive connected before it knows about it.
