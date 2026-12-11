- Fixed: while faces were being read again after a change of face model,
  adding a group picture to a person, or a run loading several people's LoRAs,
  could name a face by comparing it with reference faces the other model had
  read. A face is now compared only with reference faces of its own model.
