- Fixed: on Windows, a folder written with a `\\?\` prefix, such as
  `\\?\C:\Photos\Lib`, is now seen as inside or around the library, watch or
  reference folder or model folder it overlaps, so it can no longer be added
  inside one of them.
