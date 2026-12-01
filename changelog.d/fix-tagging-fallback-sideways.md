- Fixed: a picture tagged outside the batch's preload, such as one picked up by
  the tag-prediction backfill or one the preload could not hold, was tagged
  as stored, so a photo stored on its side was tagged lying sideways. It is
  now turned the right way up first, as the preload already did. Pictures
  tagged before this keep their old tags.
