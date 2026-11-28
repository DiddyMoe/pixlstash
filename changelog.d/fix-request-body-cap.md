- Fixed: the server read a request of any size into memory before checking it,
  even at sign-in, so one huge request could exhaust its memory. A request body
  over 96 MB is now refused unread; picture and file uploads keep their own
  limits.
