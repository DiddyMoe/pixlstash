- Fixed: exporting a project read each picture of its people and picture sets
  with a separate database query, so a project with thousands of pictures held
  the database's read slot for a long time before the download began. Each
  person or set now takes one query.
