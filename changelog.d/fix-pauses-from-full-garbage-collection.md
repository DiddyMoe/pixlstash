- Fixed: the server stalled for a fraction of a second every so often while
  idle or describing pictures, as Python's full garbage collection walked
  everything built at start-up; that is now set aside once the server starts,
  so those collections take a few milliseconds.
