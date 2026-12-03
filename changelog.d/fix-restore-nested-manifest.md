- Fixed: `pixlstash libraries restore` with an archive whose manifest was
  nested too deeply to read printed a traceback instead of refusing it, and
  left a temporary copy of that archive's user database in the system temp
  folder.
