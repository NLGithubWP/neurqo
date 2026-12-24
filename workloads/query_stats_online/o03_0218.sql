SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2013-01-06 16:02:34'::timestamp AND ph.PostHistoryTypeId=2;
