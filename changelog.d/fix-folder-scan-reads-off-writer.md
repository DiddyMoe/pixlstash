- Fixed: a folder scan read its folder's settings, and the tags it writes to
  missing sidecar files, through the database's write queue, so during an
  import or a tagging pass it waited behind every queued write before it even
  walked the folder. Both reads now run beside the writes.
