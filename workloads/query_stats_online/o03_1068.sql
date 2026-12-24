SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2014-09-11 04:50:59'::timestamp AND ph.PostHistoryTypeId=37;
