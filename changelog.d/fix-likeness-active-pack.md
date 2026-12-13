- Fixed: while faces were being read again after a change of face model, a
  picture made from another one (a generation or a plugin's output) could have
  a face named after a person in the source picture by comparing it with a face
  the other model had read. A face now takes a name only from a source face of
  its own model.
