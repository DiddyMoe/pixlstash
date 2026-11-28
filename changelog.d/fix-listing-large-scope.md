- Fixed: listing or counting the pictures of a set, or of an `id` list, holding
  more pictures than SQLite binds in one statement failed with a server error,
  as did narrowing a person with that many pictures to a project or to the
  pictures in no project.
