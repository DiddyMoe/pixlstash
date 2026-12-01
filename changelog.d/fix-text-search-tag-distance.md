- Fixed: a text search compared each picture's tags with the query's words
  twice over; each tag is now compared with each word once, which takes about
  40% off the time spent matching tags.
