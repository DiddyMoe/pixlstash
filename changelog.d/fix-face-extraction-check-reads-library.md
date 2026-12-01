- Fixed: on a large library where every picture has been scanned for faces,
  the background check for pictures still to scan read every picture's full
  row each time it ran. It now finds the unscanned pictures from an index
  first and reads only those rows.
