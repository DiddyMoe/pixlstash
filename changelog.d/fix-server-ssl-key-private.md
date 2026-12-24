- Fixed: on Linux and macOS, a generated self-signed HTTPS key and any folder
  created for it were saved with permissions that let other accounts on the
  machine read them. They are now private to the account that runs PixlStash,
  also when a new key takes the place of an old one.
