- Fixed: the API's set listing sorted by likeness with
  `character_id=UNASSIGNED` returned an empty list for every set, since
  UNASSIGNED means pictures in no set. It now answers 400 and says to use ALL
  or a character id.
