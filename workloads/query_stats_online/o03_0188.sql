SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2014-06-16 22:47:40'::timestamp AND ph.PostHistoryTypeId=13;
