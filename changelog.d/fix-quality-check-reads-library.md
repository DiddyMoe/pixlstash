- Fixed: on a large library with every picture scored, the background check
  for pictures missing a quality score, and the matching count in the Tasks
  panel, read every picture's full row each time they ran. They now find the
  unscored pictures from the index first and read only those rows.
