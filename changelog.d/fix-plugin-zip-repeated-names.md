- Fixed: `pixlstash-cli plugins install` unpacked a zip that holds more than one
  entry with the same name by writing the last of them once per copy, so a small
  zip could write far more than it declares before the install plan was shown.
  Such a zip is now refused before anything is written.
