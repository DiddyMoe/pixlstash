- Fixed: on a first start the server answered only once its tagging models had
  downloaded, so over a slow connection the desktop app could give up waiting
  for it. The server now answers at once and loads the models in the
  background.
