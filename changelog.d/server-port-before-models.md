- Fixed: on a first start the server answered only once its tagging models had
  downloaded, so over a slow connection the desktop app could give up waiting
  for it. The server now answers at once and loads the models in the
  background. WD14, which is off by default, is no longer downloaded at start;
  it is fetched when it is first used.
