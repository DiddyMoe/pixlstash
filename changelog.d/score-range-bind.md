- Fixed: a minimum or maximum score beyond the database's 64-bit integer
  range made the picture list, count, stream, search and their exports fail
  with a server error. Such a bound is now refused with a validation error.
