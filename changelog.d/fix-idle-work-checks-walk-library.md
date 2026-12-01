- Fixed: on a large library with nothing left to do, the server's background
  checks for new work read every picture over and over, keeping part of a CPU
  core busy around the clock and slowing other reads while they ran. Six of
  those checks now look only at the pictures that still need work.
