SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2011-06-19 10:49:56'::timestamp AND ph.PostHistoryTypeId=5;
