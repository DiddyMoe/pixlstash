- Fixed: restoring a picture from a snapshot could put it among another
  person's reference pictures. This happened when its own person was deleted and
  the other person's reference set had taken over the old number.
- Fixed: restoring a picture from a snapshot could fail when its person or set
  had been deleted, and a project of that person or set as well. They now come
  back without that project.
- Fixed: restoring a reference picture could ask to bring back an old reference
  set that its person has replaced since. The old set then came back empty.
