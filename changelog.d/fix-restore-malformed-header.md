- Fixed: `pixlstash libraries restore` with an archive carrying a malformed tar
  header printed a traceback instead of refusing it, and could leave a
  temporary copy of that archive's user database in the system temp folder.
