- Fixed: on a large library, the sidebar's set and project lists and a grid
  filtered by two or more sets were slow to load, because each looked at every
  picture in the library rather than only the members of the listed sets or
  projects. They now read only those members.
