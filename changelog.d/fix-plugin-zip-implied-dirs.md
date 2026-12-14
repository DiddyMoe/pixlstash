- Fixed: `pixlstash-cli plugins install` could make millions of folders from a
  small zip of deeply nested names before showing what it would install. The
  folders a plugin zip's entry names imply now count toward its 10,000-entry
  cap.
